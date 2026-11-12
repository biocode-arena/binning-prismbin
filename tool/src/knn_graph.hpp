#pragma once
#include "fasta_depth.hpp"
#include "whitening.hpp"
#include "inflate.hpp"
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <unordered_map>
#include <omp.h>

namespace prismbin {

struct CoverageEvaluator {
    const AssemblyData* data = nullptr;
    int S = 0;
    std::vector<float> sqrt_prof;     // [N * S]
    std::vector<float> prof_var;      // [N]
    std::vector<float> sample_tau2;   // [N * max(1, S)]

    void init(const AssemblyData& d) {
        data = &d;
        S = d.n_samples;
        uint32_t N = d.n_contigs;

        if (S == 0) {
            sample_tau2.resize(N);
            for (uint32_t i = 0; i < N; ++i) {
                double Leff = std::max(100.0, static_cast<double>(d.lengths[i]) - 150.0);
                double m = d.total_depth[i];
                double v = 1.5 * m + 0.05;
                sample_tau2[i] = static_cast<float>(v / (Leff / 150.0) + (0.07 * m) * (0.07 * m) + 0.02);
            }
        } else {
            sample_tau2.resize(static_cast<size_t>(N) * S);
            if (S >= 2) {
                sqrt_prof.resize(static_cast<size_t>(N) * S, 0.0f);
                prof_var.resize(N, 1.0f);
            }
            for (uint32_t i = 0; i < N; ++i) {
                double Leff = std::max(100.0, static_cast<double>(d.lengths[i]) - 150.0);
                for (int s = 0; s < S; ++s) {
                    double m = d.sample_mean[static_cast<size_t>(i) * S + s];
                    double v = std::max<double>(d.sample_var[static_cast<size_t>(i) * S + s], 1.5 * m + 0.05);
                    sample_tau2[static_cast<size_t>(i) * S + s] =
                        static_cast<float>(v / (Leff / 150.0) + (0.07 * m) * (0.07 * m) + 0.02);
                }
                if (S >= 2) {
                    double M = d.total_depth[i];
                    double denom = M + 0.03 * S;
                    for (int s = 0; s < S; ++s) {
                        double ps = (d.sample_mean[static_cast<size_t>(i) * S + s] + 0.03) / denom;
                        sqrt_prof[static_cast<size_t>(i) * S + s] = static_cast<float>(std::sqrt(ps));
                    }
                    // Cross-sample systematic error cancels contig GC/ori bias -> ~1.5% per-sample floor
                    double pvar = 42.0 / std::max(50.0, Leff * std::max(0.2, M)) + 0.00024 * S;
                    prof_var[i] = static_cast<float>(pvar);
                }
            }
        }
    }

    inline double dist2_cov(uint32_t i, uint32_t j, bool& active_cov, double& out_prof_d2) const {
        float Mi = data->total_depth[i];
        float Mj = data->total_depth[j];
        out_prof_d2 = 0.0;
        if (std::max(Mi, Mj) < 0.25f) {
            active_cov = false;
            return 0.0;
        }
        active_cov = true;
        if (S == 0) {
            double diff = static_cast<double>(Mi) - static_cast<double>(Mj);
            return (diff * diff) / (static_cast<double>(sample_tau2[i]) + static_cast<double>(sample_tau2[j]));
        }
        if (S == 1) {
            double mi = data->sample_mean[i];
            double mj = data->sample_mean[j];
            double diff = mi - mj;
            return (diff * diff) / (static_cast<double>(sample_tau2[i]) + static_cast<double>(sample_tau2[j]));
        }

        const float* mi = data->sample_mean.data() + static_cast<size_t>(i) * S;
        const float* mj = data->sample_mean.data() + static_cast<size_t>(j) * S;
        const float* ti = sample_tau2.data() + static_cast<size_t>(i) * S;
        const float* tj = sample_tau2.data() + static_cast<size_t>(j) * S;

        double sum_z2 = 0.0;
        int n_active_s = 0;
        for (int s = 0; s < S; ++s) {
            if (mi[s] >= 0.15f || mj[s] >= 0.15f) {
                double df = static_cast<double>(mi[s]) - static_cast<double>(mj[s]);
                sum_z2 += (df * df) / (static_cast<double>(ti[s]) + static_cast<double>(tj[s]));
                n_active_s++;
            }
        }
        // Multi-sample chi-square scaling: precision grows as sqrt(n_active_s) relative to single-sample noise
        double mean_z2 = (n_active_s > 0) ? (sum_z2 / std::sqrt(static_cast<double>(n_active_s)) * 0.65) : 0.0;

        if (Mi >= 1.0f && Mj >= 1.0f) {
            const float* pi = sqrt_prof.data() + static_cast<size_t>(i) * S;
            const float* pj = sqrt_prof.data() + static_cast<size_t>(j) * S;
            double psum = 0.0;
            for (int s = 0; s < S; ++s) {
                double dp = static_cast<double>(pi[s]) - static_cast<double>(pj[s]);
                psum += dp * dp;
            }
            out_prof_d2 = psum / (static_cast<double>(prof_var[i]) + static_cast<double>(prof_var[j]));
            return 0.45 * mean_z2 + 0.55 * out_prof_d2;
        }
        return mean_z2;
    }
};

struct SymEdge {
    uint32_t u;
    uint32_t v;
    float weight;
};

struct PhysicalAdjItem {
    uint32_t nbr_contig;
    float link_strength;
    bool is_unambig_ov;
};

inline void build_physical_adjacency(
    uint32_t n_contigs,
    const std::vector<OverlapEdge>& ov_edges,
    const std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>>& bam_pairs,
    std::vector<std::vector<PhysicalAdjItem>>& phys_adj)
{
    phys_adj.assign(n_contigs, {});
    std::unordered_map<uint64_t, std::pair<float, bool>> combined;
    combined.reserve(ov_edges.size() + bam_pairs.size());

    for (const auto& e : ov_edges) {
        if (e.max_deg == 0 || e.max_deg > 4) continue;
        uint32_t lo = std::min(e.u, e.v);
        uint32_t hi = std::max(e.u, e.v);
        uint64_t key = (static_cast<uint64_t>(lo) << 32) | hi;
        float w = (e.max_deg == 1) ? 3.5f : (2.2f / static_cast<float>(e.max_deg));
        combined[key] = {w, e.max_deg == 1};
    }

    for (const auto& kv : bam_pairs) {
        uint32_t cnt = kv.second.first;
        uint32_t prop = kv.second.second;
        if (cnt < 2) continue;
        if (prop < 2 && cnt < 4) continue;
        float w_bam = static_cast<float>(0.85 * std::log(1.0 + prop) + 0.45 * std::log(1.0 + cnt));
        auto it = combined.find(kv.first);
        if (it == combined.end()) {
            combined[kv.first] = {w_bam, false};
        } else {
            it->second.first += w_bam;
        }
    }

    for (const auto& kv : combined) {
        uint32_t u = static_cast<uint32_t>(kv.first >> 32);
        uint32_t v = static_cast<uint32_t>(kv.first & 0xFFFFFFFFu);
        float w = kv.second.first;
        bool uov = kv.second.second;
        phys_adj[u].push_back({v, w, uov});
        phys_adj[v].push_back({u, w, uov});
    }
}

inline void build_seed_knn_graph(
    const AssemblyData& data,
    const CompositionalModel& comp_model,
    const CoverageEvaluator& cov_eval,
    const std::vector<std::vector<PhysicalAdjItem>>& phys_adj,
    const std::vector<uint32_t>& seed_ids,
    int n_threads,
    std::vector<SymEdge>& out_edges)
{
    const uint32_t Ns = static_cast<uint32_t>(seed_ids.size());
    out_edges.clear();
    if (Ns <= 1) return;

    std::vector<int32_t> contig_to_seed(data.n_contigs, -1);
    for (uint32_t si = 0; si < Ns; ++si) contig_to_seed[seed_ids[si]] = static_cast<int32_t>(si);

    const int S = data.n_samples;
    const int K_comp = comp_model.dim;
    const int K_nn = std::min<int>(36, static_cast<int>(Ns) - 1);

    const int K_ivf = std::min<int>(14, K_comp);
    const int Dz = K_ivf + ((S == 0) ? 1 : (S == 1 ? 1 : 2 * S));
    double inv_comp_scale = 1.0 / std::sqrt(std::max(1e-6, comp_model.sigma2_for_len(10000)));

    std::vector<float> Z;
    int n_clusters = 1;
    int n_probe = 1;
    std::vector<float> centroids;
    std::vector<std::vector<uint32_t>> ivf_lists;

    const bool use_ivf = (Ns > 4500);
    if (use_ivf) {
        Z.resize(static_cast<size_t>(Ns) * Dz, 0.0f);
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (uint32_t si = 0; si < Ns; ++si) {
            uint32_t cid = seed_ids[si];
            float* dst = Z.data() + static_cast<size_t>(si) * Dz;
            const float* y = comp_model.embedded.data() + static_cast<size_t>(cid) * K_comp;
            for (int k = 0; k < K_ivf; ++k) dst[k] = static_cast<float>(y[k] * inv_comp_scale);
            if (S == 0) {
                dst[K_ivf] = 0.85f * std::log1pf(data.total_depth[cid]);
            } else if (S == 1) {
                dst[K_ivf] = 0.85f * std::log1pf(data.sample_mean[cid]);
            } else {
                for (int s = 0; s < S; ++s) {
                    dst[K_ivf + s] = 0.75f * std::log1pf(data.sample_mean[static_cast<size_t>(cid) * S + s]);
                }
                if (data.total_depth[cid] >= 0.5f) {
                    const float* sp = cov_eval.sqrt_prof.data() + static_cast<size_t>(cid) * S;
                    for (int s = 0; s < S; ++s) dst[K_ivf + S + s] = 2.5f * sp[s];
                }
            }
        }

        n_clusters = std::min<int>(1024, std::max<int>(64, static_cast<int>(1.05 * std::sqrt(static_cast<double>(Ns)))));
        n_probe = std::min<int>(n_clusters, 42);
        centroids.resize(static_cast<size_t>(n_clusters) * Dz, 0.0f);

        std::mt19937 rng(133742);
        std::vector<uint32_t> perm(Ns);
        for (uint32_t i = 0; i < Ns; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int c = 0; c < n_clusters; ++c) {
            uint32_t pick = perm[c % Ns];
            std::memcpy(centroids.data() + static_cast<size_t>(c) * Dz,
                        Z.data() + static_cast<size_t>(pick) * Dz, Dz * sizeof(float));
        }

        // Subsample up to 40,000 points during k-means Lloyd iterations so 500k contigs train IVF in < 20ms!
        uint32_t n_train = std::min<uint32_t>(Ns, 40000);
        std::vector<int> train_assign(n_train, 0);
        for (int iter = 0; iter < 9; ++iter) {
            #pragma omp parallel for num_threads(n_threads) schedule(static)
            for (uint32_t ti = 0; ti < n_train; ++ti) {
                uint32_t si = perm[ti];
                const float* z = Z.data() + static_cast<size_t>(si) * Dz;
                int best_c = 0;
                float best_d = 1e30f;
                for (int c = 0; c < n_clusters; ++c) {
                    const float* ct = centroids.data() + static_cast<size_t>(c) * Dz;
                    float d2 = 0.0f;
                    for (int k = 0; k < Dz; ++k) {
                        float df = z[k] - ct[k];
                        d2 += df * df;
                    }
                    if (d2 < best_d) { best_d = d2; best_c = c; }
                }
                train_assign[ti] = best_c;
            }

            std::vector<double> new_c(static_cast<size_t>(n_clusters) * Dz, 0.0);
            std::vector<uint32_t> cnt_c(n_clusters, 0);
            for (uint32_t ti = 0; ti < n_train; ++ti) {
                int c = train_assign[ti];
                cnt_c[c]++;
                const float* z = Z.data() + static_cast<size_t>(perm[ti]) * Dz;
                double* dst = new_c.data() + static_cast<size_t>(c) * Dz;
                for (int k = 0; k < Dz; ++k) dst[k] += z[k];
            }
            for (int c = 0; c < n_clusters; ++c) {
                if (cnt_c[c] > 0) {
                    double inv = 1.0 / cnt_c[c];
                    for (int k = 0; k < Dz; ++k) {
                        centroids[static_cast<size_t>(c) * Dz + k] =
                            static_cast<float>(new_c[static_cast<size_t>(c) * Dz + k] * inv);
                    }
                }
            }
        }

        // Final full assignment of all Ns seed contigs to IVF buckets
        std::vector<int> full_assign(Ns, 0);
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (uint32_t si = 0; si < Ns; ++si) {
            const float* z = Z.data() + static_cast<size_t>(si) * Dz;
            int best_c = 0;
            float best_d = 1e30f;
            for (int c = 0; c < n_clusters; ++c) {
                const float* ct = centroids.data() + static_cast<size_t>(c) * Dz;
                float d2 = 0.0f;
                for (int k = 0; k < Dz; ++k) {
                    float df = z[k] - ct[k];
                    d2 += df * df;
                }
                if (d2 < best_d) { best_d = d2; best_c = c; }
            }
            full_assign[si] = best_c;
        }

        ivf_lists.assign(n_clusters, {});
        for (uint32_t si = 0; si < Ns; ++si) ivf_lists[full_assign[si]].push_back(si);
    }

    const double w_cov_multi = (S >= 2) ? std::min(3.8, 1.05 * std::sqrt(static_cast<double>(S))) : 0.85;
    std::vector<float> seed_s2(Ns);
    for (uint32_t si = 0; si < Ns; ++si) {
        seed_s2[si] = static_cast<float>(comp_model.sigma2_for_len(data.lengths[seed_ids[si]]));
    }

    struct NbrCand {
        uint32_t v;
        float affinity;
    };
    std::vector<std::vector<NbrCand>> knn_lists(Ns);

    #pragma omp parallel num_threads(n_threads)
    {
        std::vector<std::pair<float, int>> probe_buf(n_clusters);
        std::vector<std::pair<float, uint32_t>> cand_heap;
        cand_heap.reserve(K_nn + 16);

        auto eval_pair_affinity = [&](uint32_t su, uint32_t sv, float min_req_aff) -> float {
            uint32_t cu = seed_ids[su];
            uint32_t cv = seed_ids[sv];

            double d2_comp = static_cast<double>(comp_model.dist2_raw(cu, cv))
                           / std::max(1e-9, static_cast<double>(seed_s2[su] + seed_s2[sv]));
            float Mu = data.total_depth[cu];
            float Mv = data.total_depth[cv];
            if (std::max(Mu, Mv) < 0.25f) {
                if (d2_comp > 3.1) return 0.0f;
                float aff = static_cast<float>(std::exp(-0.58 * d2_comp));
                return (aff > min_req_aff) ? aff : 0.0f;
            }

            if (S >= 2) {
                if (d2_comp > 6.8) return 0.0f;
                bool active_cov = false;
                double d2_prof = 0.0;
                double d2_cov = cov_eval.dist2_cov(cu, cv, active_cov, d2_prof);
                if (d2_cov > 7.2 || d2_prof > 6.0) return 0.0f;
                double d2_comb = (d2_comp + w_cov_multi * d2_cov) / (1.0 + w_cov_multi);
                if (d2_comb > 4.4) return 0.0f;
                float aff = static_cast<float>(std::exp(-0.50 * d2_comb));
                return (aff > min_req_aff) ? aff : 0.0f;
            } else {
                if (d2_comp > 4.2) return 0.0f;
                bool active_cov = false;
                double d2_prof = 0.0;
                double d2_cov = cov_eval.dist2_cov(cu, cv, active_cov, d2_prof);
                if (d2_cov > 6.0) return 0.0f;
                double d2_comb = (d2_comp + 0.85 * d2_cov) / 1.85;
                if (d2_comb > 3.4) return 0.0f;
                float aff = static_cast<float>(std::exp(-0.54 * d2_comb));
                return (aff > min_req_aff) ? aff : 0.0f;
            }
        };

        #pragma omp for schedule(dynamic, 64)
        for (uint32_t su = 0; su < Ns; ++su) {
            cand_heap.clear();
            auto consider = [&](uint32_t sv) {
                if (sv == su) return;
                float thresh = (static_cast<int>(cand_heap.size()) < K_nn) ? 0.02f : cand_heap.front().first;
                float aff = eval_pair_affinity(su, sv, thresh);
                if (aff <= thresh) return;
                if (static_cast<int>(cand_heap.size()) < K_nn) {
                    cand_heap.push_back({aff, sv});
                    std::push_heap(cand_heap.begin(), cand_heap.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
                } else {
                    std::pop_heap(cand_heap.begin(), cand_heap.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
                    cand_heap.back() = {aff, sv};
                    std::push_heap(cand_heap.begin(), cand_heap.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
                }
            };

            if (!use_ivf) {
                for (uint32_t sv = 0; sv < Ns; ++sv) consider(sv);
            } else {
                const float* zu = Z.data() + static_cast<size_t>(su) * Dz;
                for (int c = 0; c < n_clusters; ++c) {
                    const float* ct = centroids.data() + static_cast<size_t>(c) * Dz;
                    float d2 = 0.0f;
                    for (int k = 0; k < Dz; ++k) {
                        float df = zu[k] - ct[k];
                        d2 += df * df;
                    }
                    probe_buf[c] = {d2, c};
                }
                std::partial_sort(probe_buf.begin(), probe_buf.begin() + n_probe, probe_buf.end());
                for (int p = 0; p < n_probe; ++p) {
                    for (uint32_t sv : ivf_lists[probe_buf[p].second]) {
                        consider(sv);
                    }
                }
            }

            auto& dst = knn_lists[su];
            dst.resize(cand_heap.size());
            for (size_t i = 0; i < cand_heap.size(); ++i) {
                dst[i] = {cand_heap[i].second, cand_heap[i].first};
            }
            std::sort(dst.begin(), dst.end(), [](const NbrCand& a, const NbrCand& b) { return a.v < b.v; });
            // Deduplicate just in case
            dst.erase(std::unique(dst.begin(), dst.end(), [](const NbrCand& a, const NbrCand& b) { return a.v == b.v; }), dst.end());
        }
    }

    std::vector<std::vector<SymEdge>> thr_edges(n_threads);
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = omp_get_thread_num();
        auto& loc_e = thr_edges[tid];

        #pragma omp for schedule(dynamic, 128)
        for (uint32_t su = 0; su < Ns; ++su) {
            const auto& lu = knn_lists[su];
            for (const auto& nb : lu) {
                uint32_t sv = nb.v;
                const auto& lv = knn_lists[sv];
                auto it = std::lower_bound(lv.begin(), lv.end(), su,
                    [](const NbrCand& x, uint32_t val) { return x.v < val; });
                bool is_mutual = (it != lv.end() && it->v == su);
                if (is_mutual && su > sv) continue;

                float base_aff = is_mutual ? (0.5f * (nb.affinity + it->affinity)) : nb.affinity;

                uint32_t inter = 0;
                size_t ia = 0, ib = 0;
                while (ia < lu.size() && ib < lv.size()) {
                    if (lu[ia].v == lv[ib].v) { inter++; ia++; ib++; }
                    else if (lu[ia].v < lv[ib].v) ia++;
                    else ib++;
                }
                uint32_t uni = static_cast<uint32_t>(lu.size() + lv.size() - inter);
                float jacc = (uni > 0) ? (static_cast<float>(inter) / static_cast<float>(uni)) : 0.0f;

                if (!is_mutual && jacc < 0.12f && base_aff < 0.55f) continue;

                float factor = (is_mutual ? 1.0f : 0.38f) * (0.45f + 1.15f * jacc);
                float w = base_aff * factor;
                if (w > 0.03f) {
                    uint32_t lo = std::min(su, sv);
                    uint32_t hi = std::max(su, sv);
                    loc_e.push_back({lo, hi, w});
                }
            }
        }
    }

    std::unordered_map<uint64_t, float> edge_map;
    size_t est_sz = 0;
    for (int t = 0; t < n_threads; ++t) est_sz += thr_edges[t].size();
    edge_map.reserve(est_sz + data.overlap_edges.size());

    for (int t = 0; t < n_threads; ++t) {
        for (const auto& e : thr_edges[t]) {
            uint64_t key = (static_cast<uint64_t>(e.u) << 32) | e.v;
            auto it = edge_map.find(key);
            if (it == edge_map.end() || e.weight > it->second) edge_map[key] = e.weight;
        }
    }

    // Inject verified physical assembly-graph & BAM end-links between seed contigs!
    for (uint32_t su = 0; su < Ns; ++su) {
        uint32_t cu = seed_ids[su];
        for (const auto& ph : phys_adj[cu]) {
            int32_t sv_s = contig_to_seed[ph.nbr_contig];
            if (sv_s < 0 || static_cast<uint32_t>(sv_s) <= su) continue;
            uint32_t sv = static_cast<uint32_t>(sv_s);
            uint32_t cv = ph.nbr_contig;

            double d2_comp = comp_model.dist2_calibrated(cu, cv, data.lengths[cu], data.lengths[cv]);
            bool active_cov = false;
            double d2_prof = 0.0;
            double d2_cov = cov_eval.dist2_cov(cu, cv, active_cov, d2_prof);

            if (active_cov) {
                if (S >= 2 && d2_prof > 5.0) continue;
                if (d2_cov > 8.5) continue;
                if (d2_comp > 12.0) continue;
            } else {
                if (d2_comp > 6.5) continue;
            }

            float phys_w = std::min(3.2f, 0.50f * ph.link_strength);
            uint64_t key = (static_cast<uint64_t>(su) << 32) | sv;
            edge_map[key] += phys_w;
        }
    }

    out_edges.reserve(edge_map.size());
    for (const auto& kv : edge_map) {
        out_edges.push_back({
            static_cast<uint32_t>(kv.first >> 32),
            static_cast<uint32_t>(kv.first & 0xFFFFFFFFu),
            kv.second
        });
    }
}

} // namespace prismbin
