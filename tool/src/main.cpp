#define _FILE_OFFSET_BITS 64
#include "inflate.hpp"
#include "fasta_depth.hpp"
#include "whitening.hpp"
#include "knn_graph.hpp"
#include "clustering.hpp"

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <omp.h>

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s <contigs.fna> <depth.tsv> <bams|-> <out.tsv> <threads>\n", argv[0]);
        return 1;
    }

    const std::string fasta_path = argv[1];
    const std::string depth_path = argv[2];
    const std::string bams_arg   = argv[3];
    const std::string out_path   = argv[4];
    int n_threads = std::max(1, std::atoi(argv[5]));
    omp_set_num_threads(n_threads);

    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();

    prismbin::AssemblyData data;
    if (!prismbin::load_fasta_and_features(fasta_path, n_threads, data)) {
        std::fprintf(stderr, "[PrismBin] Error: failed to load contigs from %s\n", fasta_path.c_str());
        return 1;
    }
    auto t_fasta = Clock::now();

    if (!prismbin::load_depth_tsv(depth_path, data)) {
        std::fprintf(stderr, "[PrismBin] Warning: failed to load depth table %s; proceeding with zero depths\n", depth_path.c_str());
    }
    auto t_depth = Clock::now();

    std::vector<std::string> bam_paths = prismbin::parse_bam_manifest(bams_arg);
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> bam_pairs;
    if (!bam_paths.empty()) {
        prismbin::extract_bam_links(
            bam_paths, data.name_to_id, data.lengths,
            data.sample_mean, data.n_samples, n_threads, bam_pairs);
    }
    auto t_bam = Clock::now();

    prismbin::CompositionalModel comp_model;
    prismbin::fit_compositional_model(data, n_threads, comp_model);

    // Free calibration and raw k-mer buffers after projection to reduce peak RAM
    {
        std::vector<float>().swap(data.raw_comp);
        std::vector<float>().swap(data.win5k_diffs);
        for (int s = 0; s < 4; ++s) std::vector<float>().swap(data.calib_pairs[s]);
    }

    prismbin::CoverageEvaluator cov_eval;
    cov_eval.init(data);

    std::vector<std::vector<prismbin::PhysicalAdjItem>> phys_adj;
    prismbin::build_physical_adjacency(data.n_contigs, data.overlap_edges, bam_pairs, phys_adj);
    {
        std::vector<prismbin::OverlapEdge>().swap(data.overlap_edges);
        std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>>().swap(bam_pairs);
    }
    auto t_model = Clock::now();

    std::vector<int32_t> bins = prismbin::run_prism_clustering(
        data, comp_model, cov_eval, phys_adj, n_threads);
    auto t_clust = Clock::now();

    FILE* out_fp = std::fopen(out_path.c_str(), "wb");
    if (!out_fp) {
        std::fprintf(stderr, "[PrismBin] Error: cannot open output file %s\n", out_path.c_str());
        return 1;
    }

    std::string out_buf;
    out_buf.reserve(4 * 1024 * 1024);
    uint32_t n_binned = 0;
    int32_t max_b = -1;
    for (uint32_t i = 0; i < data.n_contigs; ++i) {
        int32_t b = bins[i];
        if (b >= 0) {
            n_binned++;
            if (b > max_b) max_b = b;
            out_buf.append(data.names[i]);
            out_buf.push_back('\t');
            out_buf.append("prism_");
            out_buf.append(std::to_string(b + 1));
            out_buf.push_back('\n');
            if (out_buf.size() >= 4 * 1024 * 1024) {
                std::fwrite(out_buf.data(), 1, out_buf.size(), out_fp);
                out_buf.clear();
            }
        }
    }
    if (!out_buf.empty()) {
        std::fwrite(out_buf.data(), 1, out_buf.size(), out_fp);
    }
    std::fclose(out_fp);

    auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::fprintf(stderr,
        "[PrismBin] contigs=%u (%.2f Mb), samples=%d, bams=%zu -> %d bins (%u contigs) | "
        "fasta=%.1fms depth=%.1fms bam=%.1fms model=%.1fms cluster=%.1fms total=%.1fms\n",
        data.n_contigs, data.total_bp / 1e6, data.n_samples, bam_paths.size(),
        max_b + 1, n_binned,
        ms(t_start, t_fasta), ms(t_fasta, t_depth), ms(t_depth, t_bam),
        ms(t_bam, t_model), ms(t_model, t_clust), ms(t_start, Clock::now()));

    return 0;
}
