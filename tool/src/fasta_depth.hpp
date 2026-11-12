#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <omp.h>

namespace prismbin {

// Feature dimensions:
//   136 canonical 4-mer Hellinger sqrt(p4)
// + 136 canonical 4-mer Hellinger-Markov residuals: sqrt(p4) - sqrt(p3_pre * p3_suf / p2_mid)
// +  10 canonical 2-mer Karlin Hellinger residuals: sqrt(p2) - sqrt(p1 * p1)
// +   1 GC Hellinger sqrt(p_GC)
// = 283 raw features fed into Split-Contig Generalized Eigen-Whitening!
static constexpr int D_K4 = 136;
static constexpr int D_K2 = 10;
static constexpr int D_RAW = D_K4 + D_K4 + D_K2 + 1; // 283
static constexpr int D_PSI = 256 + 16;               // 272 full strand-symmetric cluster Markov signature

struct KmerTables {
    int8_t base_lut[256];
    uint16_t cmap4[256];
    uint8_t mult4[D_K4];
    int canon4_rep[D_K4];     // representative 8-bit 4-mer for each canonical ID
    uint16_t cmap2[16];
    uint8_t mult2[D_K2];
    int canon2_rep[D_K2];

    KmerTables() {
        std::memset(base_lut, -1, sizeof(base_lut));
        base_lut['A'] = base_lut['a'] = 0;
        base_lut['C'] = base_lut['c'] = 1;
        base_lut['G'] = base_lut['g'] = 2;
        base_lut['T'] = base_lut['t'] = 3;

        std::memset(mult4, 0, sizeof(mult4));
        int next4 = 0;
        int seen4[256];
        std::fill(std::begin(seen4), std::end(seen4), -1);
        for (int x = 0; x < 256; ++x) {
            int rc = ((3 - (x & 3)) << 6) |
                     ((3 - ((x >> 2) & 3)) << 4) |
                     ((3 - ((x >> 4) & 3)) << 2) |
                     (3 - ((x >> 6) & 3));
            int m = std::min(x, rc);
            if (seen4[m] < 0) {
                canon4_rep[next4] = m;
                seen4[m] = next4++;
            }
            cmap4[x] = static_cast<uint16_t>(seen4[m]);
            mult4[seen4[m]]++;
        }

        std::memset(mult2, 0, sizeof(mult2));
        int next2 = 0;
        int seen2[16];
        std::fill(std::begin(seen2), std::end(seen2), -1);
        for (int x = 0; x < 16; ++x) {
            int rc = ((3 - (x & 3)) << 2) | (3 - ((x >> 2) & 3));
            int m = std::min(x, rc);
            if (seen2[m] < 0) {
                canon2_rep[next2] = m;
                seen2[m] = next2++;
            }
            cmap2[x] = static_cast<uint16_t>(seen2[m]);
            mult2[seen2[m]]++;
        }
    }
};

inline const KmerTables& kmer_tables() {
    static KmerTables tbl;
    return tbl;
}

// Compute 272-dim strand-symmetrized Hellinger-Markov residual vector psi from canonical 4-mer counts c4_canon[136]
inline void compute_psi_from_canon4(const uint64_t* c4_canon, double* out_psi) {
    const auto& tbl = kmer_tables();
    double sym256[256];
    double sum256 = 0.0;
    for (int x = 0; x < 256; ++x) {
        uint16_t cid = tbl.cmap4[x];
        // Note: c4_canon[cid] counted forward 4-mers hitting cid.
        // In strand-symmetrized sequence (forward + revcomp):
        //   if mult4[cid] == 2, both x and rc(x) each get c4_canon[cid] counts!
        //   if mult4[cid] == 1 (palindrome), x gets 2 * c4_canon[cid] counts!
        double val = (tbl.mult4[cid] == 1)
            ? (2.0 * static_cast<double>(c4_canon[cid]))
            : static_cast<double>(c4_canon[cid]);
        sym256[x] = val + 0.25;
        sum256 += sym256[x];
    }
    double inv_sum = 1.0 / std::max(1.0, sum256);
    double p4[256];
    for (int x = 0; x < 256; ++x) p4[x] = sym256[x] * inv_sum;

    // Marginals: p3_pre[b0,b1,b2] = sum_{b3} p4[b0,b1,b2,b3], p3_suf[b1,b2,b3] = sum_{b0} p4[b0,b1,b2,b3]
    double p3_pre[64] = {0.0};
    double p3_suf[64] = {0.0};
    double p2_mid[16] = {0.0};
    double p2_pre[16] = {0.0};
    for (int x = 0; x < 256; ++x) {
        double v = p4[x];
        p3_pre[x >> 2] += v;
        p3_suf[x & 63] += v;
        p2_mid[(x >> 2) & 15] += v;
        p2_pre[x >> 4] += v;
    }
    double p1[4] = {0.0};
    for (int xy = 0; xy < 16; ++xy) p1[xy >> 2] += p2_pre[xy];

    for (int x = 0; x < 256; ++x) {
        double num = p3_pre[x >> 2] * p3_suf[x & 63];
        double den = std::max(1e-12, p2_mid[(x >> 2) & 15]);
        out_psi[x] = std::sqrt(p4[x]) - std::sqrt(num / den);
    }
    for (int xy = 0; xy < 16; ++xy) {
        double exp2 = p1[xy >> 2] * p1[xy & 3];
        out_psi[256 + xy] = 2.0 * (std::sqrt(p2_pre[xy]) - std::sqrt(exp2));
    }
}

// Extract 283-dim compositional feature vector AND optionally store disjoint left/right half canonical 4-mer counts[136]
inline void extract_raw_comp_feature(
    const char* seq,
    uint32_t len,
    float* out_feat,
    uint32_t* out_c4_left = nullptr,
    uint32_t* out_c4_right = nullptr)
{
    const auto& tbl = kmer_tables();
    uint32_t cnt4[D_K4] = {0};
    uint32_t cnt4_L[D_K4] = {0};
    uint32_t cnt4_R[D_K4] = {0};
    uint32_t gc_cnt = 0;
    uint32_t valid1 = 0, valid4 = 0;
    const uint32_t mid = len / 2;
    const bool keep_halves = (out_c4_left != nullptr && out_c4_right != nullptr);

    uint32_t roll = 0;
    int run = 0;
    for (uint32_t i = 0; i < len; ++i) {
        int8_t b = tbl.base_lut[static_cast<uint8_t>(seq[i])];
        if (b < 0) {
            run = 0;
            roll = 0;
            continue;
        }
        valid1++;
        if (b == 1 || b == 2) gc_cnt++;
        roll = ((roll << 2) | static_cast<uint32_t>(b)) & 0xFFu;
        run++;
        if (run >= 4) {
            uint16_t cid = tbl.cmap4[roll];
            cnt4[cid]++;
            valid4++;
            if (keep_halves) {
                if (i < mid) cnt4_L[cid]++;
                else if (i >= mid + 3) cnt4_R[cid]++;
            }
        }
    }

    if (keep_halves) {
        std::memcpy(out_c4_left, cnt4_L, D_K4 * sizeof(uint32_t));
        std::memcpy(out_c4_right, cnt4_R, D_K4 * sizeof(uint32_t));
    }

    // 1. 136 canonical 4-mer Hellinger sqrt(p4)
    constexpr double ALPHA4 = 0.05;
    double denom4 = static_cast<double>(valid4) + ALPHA4 * 256.0;
    for (int m = 0; m < D_K4; ++m) {
        double p = (static_cast<double>(cnt4[m]) + ALPHA4 * tbl.mult4[m]) / denom4;
        out_feat[m] = static_cast<float>(std::sqrt(p));
    }

    // 2. Strand-symmetrized Hellinger-Markov residuals (smoothed with alpha=0.35 for short-contig stability)
    double sym256[256];
    double sum256 = 0.0;
    for (int x = 0; x < 256; ++x) {
        uint16_t cid = tbl.cmap4[x];
        double val = (tbl.mult4[cid] == 1)
            ? (2.0 * static_cast<double>(cnt4[cid]))
            : static_cast<double>(cnt4[cid]);
        sym256[x] = val + 0.35;
        sum256 += sym256[x];
    }
    double inv_s = 1.0 / std::max(1.0, sum256);
    double p4s[256];
    double p3_pre[64] = {0.0}, p3_suf[64] = {0.0}, p2_mid[16] = {0.0}, p2_pre[16] = {0.0};
    for (int x = 0; x < 256; ++x) {
        double v = sym256[x] * inv_s;
        p4s[x] = v;
        p3_pre[x >> 2] += v;
        p3_suf[x & 63] += v;
        p2_mid[(x >> 2) & 15] += v;
        p2_pre[x >> 4] += v;
    }
    double p1[4] = {0.0};
    for (int xy = 0; xy < 16; ++xy) p1[xy >> 2] += p2_pre[xy];

    for (int m = 0; m < D_K4; ++m) {
        int x = tbl.canon4_rep[m];
        double exp4 = (p3_pre[x >> 2] * p3_suf[x & 63]) / std::max(1e-12, p2_mid[(x >> 2) & 15]);
        double scale = (tbl.mult4[m] == 2) ? 1.41421356237 : 1.0;
        out_feat[D_K4 + m] = static_cast<float>(scale * (std::sqrt(p4s[x]) - std::sqrt(exp4)));
    }

    for (int m = 0; m < D_K2; ++m) {
        int xy = tbl.canon2_rep[m];
        double exp2 = p1[xy >> 2] * p1[xy & 3];
        double scale = (tbl.mult2[m] == 2) ? 1.41421356237 : 1.0;
        out_feat[2 * D_K4 + m] = static_cast<float>(scale * (std::sqrt(p2_pre[xy]) - std::sqrt(exp2)));
    }

    double gc_p = (static_cast<double>(gc_cnt) + 0.5) / (static_cast<double>(valid1) + 1.0);
    out_feat[2 * D_K4 + D_K2] = static_cast<float>(std::sqrt(gc_p));
}

struct OverlapEdge {
    uint32_t u;
    uint32_t v;
    uint16_t overlap_len;
    uint16_t max_deg;
};

struct AssemblyData {
    uint32_t n_contigs = 0;
    uint64_t total_bp = 0;
    std::vector<std::string> names;
    std::unordered_map<std::string, uint32_t> name_to_id;
    std::vector<uint32_t> lengths;

    // Raw 283-dim compositional features (freed after projection)
    std::vector<float> raw_comp;
    // Disjoint left-half and right-half canonical 4-mer integer counts per contig [n_contigs * D_K4]
    // Enables exact pooled cluster Markov-4 AND unbiased within-contig split-half cross-validation!
    std::vector<uint32_t> canon4_left;
    std::vector<uint32_t> canon4_right;

    // Split-window differences for Sigma_W (consecutive 5kb windows)
    std::vector<float> win5k_diffs;
    uint32_t n_win5k_diffs = 0;

    // Split-window pairs at multiple scales (1500, 3000, 6000, 12000) for empirical variance calibration
    std::vector<float> calib_pairs[4];
    static constexpr uint32_t CALIB_LENS[4] = {1500, 3000, 6000, 12000};

    // Assembly graph directed suffix-prefix exact overlaps
    std::vector<OverlapEdge> overlap_edges;

    // Coverage from depth.tsv
    int n_samples = 0;
    std::vector<float> total_depth;  // [n_contigs]
    std::vector<float> sample_mean;  // [n_contigs * n_samples]
    std::vector<float> sample_var;   // [n_contigs * n_samples]
};

inline std::string revcomp_str(const char* s, size_t len) {
    std::string out(len, 'N');
    for (size_t i = 0; i < len; ++i) {
        char c = s[len - 1 - i];
        switch (c) {
            case 'A': case 'a': out[i] = 'T'; break;
            case 'C': case 'c': out[i] = 'G'; break;
            case 'G': case 'g': out[i] = 'C'; break;
            case 'T': case 't': out[i] = 'A'; break;
            default: out[i] = 'N'; break;
        }
    }
    return out;
}

inline bool encode_seed25(const char* s, uint64_t& key_out) {
    const auto& tbl = kmer_tables();
    uint64_t k = 0;
    for (int i = 0; i < 25; ++i) {
        int8_t b = tbl.base_lut[static_cast<uint8_t>(s[i])];
        if (b < 0) return false;
        k = (k << 2) | static_cast<uint64_t>(b);
    }
    key_out = k;
    return true;
}

// Load contigs.fna, extract compositional features, calibration windows, and assembly-graph overlaps
inline bool load_fasta_and_features(const std::string& fasta_path, int n_threads, AssemblyData& data) {
    FILE* fp = std::fopen(fasta_path.c_str(), "rb");
    if (!fp) return false;

    off_t file_sz = 0;
    if (fseeko(fp, 0, SEEK_END) == 0) {
        file_sz = ftello(fp);
        fseeko(fp, 0, SEEK_SET);
        if (file_sz > 0) {
            size_t est_contigs = std::max<size_t>(1024, static_cast<size_t>(file_sz / 4000));
            data.names.reserve(est_contigs);
            data.name_to_id.reserve(est_contigs * 2);
        }
    }

    std::vector<char> arena;
    arena.reserve(file_sz > 0 ? static_cast<size_t>(file_sz) : (64 * 1024 * 1024));
    std::vector<uint64_t> offsets;

    constexpr size_t BUF_SZ = 8 * 1024 * 1024;
    std::vector<char> buf(BUF_SZ);
    bool in_header = false;
    bool header_token_done = false;
    std::string cur_name;

    size_t nread = 0;
    while ((nread = std::fread(buf.data(), 1, BUF_SZ, fp)) > 0) {
        for (size_t i = 0; i < nread; ++i) {
            char c = buf[i];
            if (in_header) {
                if (c == '\n') {
                    in_header = false;
                    data.name_to_id[cur_name] = static_cast<uint32_t>(data.names.size());
                    data.names.push_back(std::move(cur_name));
                    cur_name.clear();
                    offsets.push_back(arena.size());
                } else if (!header_token_done) {
                    if (c == ' ' || c == '\t' || c == '\r') {
                        header_token_done = true;
                    } else {
                        cur_name.push_back(c);
                    }
                }
            } else {
                if (c == '>') {
                    in_header = true;
                    header_token_done = false;
                    cur_name.clear();
                } else if (c > ' ') {
                    arena.push_back(c);
                }
            }
        }
    }
    if (in_header && !cur_name.empty()) {
        data.name_to_id[cur_name] = static_cast<uint32_t>(data.names.size());
        data.names.push_back(std::move(cur_name));
        offsets.push_back(arena.size());
    }
    std::fclose(fp);

    uint32_t N = static_cast<uint32_t>(data.names.size());
    if (N == 0) return false;
    offsets.push_back(arena.size());

    data.n_contigs = N;
    data.lengths.resize(N);
    uint64_t tot_bp = 0;
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t len = static_cast<uint32_t>(offsets[i + 1] - offsets[i]);
        data.lengths[i] = len;
        tot_bp += len;
    }
    data.total_bp = tot_bp;
    data.raw_comp.resize(static_cast<size_t>(N) * D_RAW);
    data.canon4_left.resize(static_cast<size_t>(N) * D_K4);
    data.canon4_right.resize(static_cast<size_t>(N) * D_K4);

    // Parallel raw composition + disjoint split-half canonical 4-mer count extraction
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 128)
    for (uint32_t i = 0; i < N; ++i) {
        extract_raw_comp_feature(
            arena.data() + offsets[i], data.lengths[i],
            data.raw_comp.data() + static_cast<size_t>(i) * D_RAW,
            data.canon4_left.data() + static_cast<size_t>(i) * D_K4,
            data.canon4_right.data() + static_cast<size_t>(i) * D_K4);
    }

    // Collect long contigs (>= 10kb) for Sigma_W and empirical variance curve calibration
    std::vector<uint32_t> long10k;
    for (uint32_t i = 0; i < N; ++i) {
        if (data.lengths[i] >= 10000) long10k.push_back(i);
    }
    std::sort(long10k.begin(), long10k.end(), [&](uint32_t a, uint32_t b) {
        return data.lengths[a] > data.lengths[b];
    });

    size_t step10k = (long10k.size() > 2000) ? (long10k.size() / 2000) : 1;
    std::vector<uint32_t> sampled_long;
    sampled_long.reserve(2000);
    for (size_t idx = 0; idx < long10k.size(); idx += step10k) {
        sampled_long.push_back(long10k[idx]);
        if (sampled_long.size() >= 2000) break;
    }

    std::vector<std::vector<float>> thr_diffs(n_threads);
    std::vector<std::vector<float>> thr_calib[4];
    for (int s = 0; s < 4; ++s) thr_calib[s].resize(n_threads);

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = omp_get_thread_num();
        float f_prev[D_RAW], f_cur[D_RAW];
        constexpr double INV_SQRT2 = 0.7071067811865475244;

        #pragma omp for schedule(dynamic, 16)
        for (size_t si = 0; si < sampled_long.size(); ++si) {
            uint32_t cid = sampled_long[si];
            const char* seq = arena.data() + offsets[cid];
            uint32_t L = data.lengths[cid];

            uint32_t n_w = std::min<uint32_t>(12, L / 5000);
            if (n_w >= 2) {
                extract_raw_comp_feature(seq, 5000, f_prev, nullptr);
                for (uint32_t w = 1; w < n_w; ++w) {
                    extract_raw_comp_feature(seq + w * 5000, 5000, f_cur, nullptr);
                    auto& vec = thr_diffs[tid];
                    size_t old_sz = vec.size();
                    vec.resize(old_sz + D_RAW);
                    for (int d = 0; d < D_RAW; ++d) {
                        vec[old_sz + d] = static_cast<float>((f_cur[d] - f_prev[d]) * INV_SQRT2);
                        f_prev[d] = f_cur[d];
                    }
                }
            }

            for (int sc = 0; sc < 4; ++sc) {
                uint32_t wl = AssemblyData::CALIB_LENS[sc];
                if (L >= 2 * wl + 2000 && thr_calib[sc][tid].size() < static_cast<size_t>(600 * 2 * D_RAW)) {
                    uint32_t off1 = (L - 2 * wl) / 3;
                    uint32_t off2 = L - off1 - wl;
                    auto& cvec = thr_calib[sc][tid];
                    size_t osz = cvec.size();
                    cvec.resize(osz + 2 * D_RAW);
                    extract_raw_comp_feature(seq + off1, wl, cvec.data() + osz, nullptr);
                    extract_raw_comp_feature(seq + off2, wl, cvec.data() + osz + D_RAW, nullptr);
                }
            }
        }
    }

    for (int t = 0; t < n_threads; ++t) {
        data.win5k_diffs.insert(data.win5k_diffs.end(), thr_diffs[t].begin(), thr_diffs[t].end());
        for (int sc = 0; sc < 4; ++sc) {
            data.calib_pairs[sc].insert(data.calib_pairs[sc].end(),
                                         thr_calib[sc][t].begin(), thr_calib[sc][t].end());
        }
    }
    data.n_win5k_diffs = static_cast<uint32_t>(data.win5k_diffs.size() / D_RAW);

    // Build exact directed contig-end suffix-prefix overlap graph (29..180 bp)
    constexpr uint32_t END_MAX = 180;
    constexpr uint32_t OV_MIN = 29;
    struct PrefixSeed {
        uint64_t seed25;
        uint32_t cid;
        uint8_t dir;
    };
    std::vector<std::string> prefixes(static_cast<size_t>(N) * 2);
    std::vector<std::string> suffixes(static_cast<size_t>(N) * 2);
    std::vector<PrefixSeed> pre_seeds;
    pre_seeds.reserve(static_cast<size_t>(N) * 2);

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t L = data.lengths[i];
        if (L < 800) continue;
        uint32_t w = std::min<uint32_t>(L, END_MAX);
        const char* s = arena.data() + offsets[i];
        prefixes[2 * i + 0].assign(s, w);
        suffixes[2 * i + 0].assign(s + L - w, w);
        prefixes[2 * i + 1] = revcomp_str(s + L - w, w);
        suffixes[2 * i + 1] = revcomp_str(s, w);
    }

    {
        std::vector<char>().swap(arena);
        std::vector<uint64_t>().swap(offsets);
    }

    for (uint32_t i = 0; i < N; ++i) {
        if (data.lengths[i] < 800) continue;
        for (uint8_t d = 0; d < 2; ++d) {
            const std::string& pre = prefixes[2 * i + d];
            uint64_t k25 = 0;
            if (pre.size() >= OV_MIN && encode_seed25(pre.data(), k25)) {
                pre_seeds.push_back({k25, i, d});
            }
        }
    }

    std::sort(pre_seeds.begin(), pre_seeds.end(), [](const PrefixSeed& a, const PrefixSeed& b) {
        return a.seed25 < b.seed25;
    });

    struct RawDirOv {
        uint32_t u;
        uint8_t du;
        uint32_t v;
        uint8_t dv;
        uint16_t ov_len;
    };
    std::vector<std::vector<RawDirOv>> thr_ov(n_threads);

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = omp_get_thread_num();
        auto& loc_ov = thr_ov[tid];
        const auto& tbl = kmer_tables();

        #pragma omp for schedule(dynamic, 256)
        for (uint32_t u = 0; u < N; ++u) {
            if (data.lengths[u] < 800) continue;
            for (uint8_t du = 0; du < 2; ++du) {
                const std::string& suf = suffixes[2 * u + du];
                uint32_t slen = static_cast<uint32_t>(suf.size());
                if (slen < OV_MIN) continue;

                uint64_t roll = 0;
                int valid_run = 0;
                uint64_t keys[END_MAX];
                bool key_ok[END_MAX] = {false};
                for (uint32_t i = 0; i < slen; ++i) {
                    int8_t b = tbl.base_lut[static_cast<uint8_t>(suf[i])];
                    if (b < 0) {
                        valid_run = 0;
                        roll = 0;
                    } else {
                        roll = ((roll << 2) | static_cast<uint64_t>(b)) & ((1ull << 50) - 1ull);
                        valid_run++;
                        if (valid_run >= 25) {
                            keys[i - 24] = roll;
                            key_ok[i - 24] = true;
                        }
                    }
                }

                uint32_t max_p = slen - OV_MIN;
                for (uint32_t p = 0; p <= max_p; ++p) {
                    if (!key_ok[p]) continue;
                    uint64_t k25 = keys[p];
                    auto it = std::lower_bound(pre_seeds.begin(), pre_seeds.end(), k25,
                        [](const PrefixSeed& ps, uint64_t val) { return ps.seed25 < val; });
                    if (it == pre_seeds.end() || it->seed25 != k25) continue;

                    uint32_t ov_len = slen - p;
                    bool matched_any = false;
                    for (; it != pre_seeds.end() && it->seed25 == k25; ++it) {
                        if (it->cid == u) continue;
                        const std::string& pre2 = prefixes[2 * it->cid + it->dir];
                        if (pre2.size() >= ov_len &&
                            std::memcmp(suf.data() + p + 25, pre2.data() + 25, ov_len - 25) == 0)
                        {
                            loc_ov.push_back({u, du, it->cid, it->dir, static_cast<uint16_t>(ov_len)});
                            matched_any = true;
                        }
                    }
                    if (matched_any) break;
                }
            }
        }
    }

    std::vector<std::string>().swap(prefixes);
    std::vector<std::string>().swap(suffixes);
    std::vector<PrefixSeed>().swap(pre_seeds);

    std::vector<RawDirOv> all_ov;
    for (int t = 0; t < n_threads; ++t) {
        all_ov.insert(all_ov.end(), thr_ov[t].begin(), thr_ov[t].end());
    }

    std::vector<uint16_t> out_deg(static_cast<size_t>(N) * 2, 0);
    std::vector<uint16_t> in_deg(static_cast<size_t>(N) * 2, 0);
    for (const auto& e : all_ov) {
        if (out_deg[2 * e.u + e.du] < 65000) out_deg[2 * e.u + e.du]++;
        if (in_deg[2 * e.v + e.dv] < 65000) in_deg[2 * e.v + e.dv]++;
    }

    std::unordered_map<uint64_t, std::pair<uint16_t, uint16_t>> pair_ov;
    pair_ov.reserve(all_ov.size());
    for (const auto& e : all_ov) {
        uint32_t lo = std::min(e.u, e.v);
        uint32_t hi = std::max(e.u, e.v);
        uint64_t key = (static_cast<uint64_t>(lo) << 32) | hi;
        uint16_t deg = std::max(out_deg[2 * e.u + e.du], in_deg[2 * e.v + e.dv]);
        auto it = pair_ov.find(key);
        if (it == pair_ov.end()) {
            pair_ov[key] = {e.ov_len, deg};
        } else {
            if (deg < it->second.second || (deg == it->second.second && e.ov_len > it->second.first)) {
                it->second = {e.ov_len, deg};
            }
        }
    }

    data.overlap_edges.reserve(pair_ov.size());
    for (const auto& kv : pair_ov) {
        data.overlap_edges.push_back({
            static_cast<uint32_t>(kv.first >> 32),
            static_cast<uint32_t>(kv.first & 0xFFFFFFFFu),
            kv.second.first,
            kv.second.second
        });
    }
    return true;
}

// Parse MetaBAT2-style depth.tsv
inline bool load_depth_tsv(const std::string& depth_path, AssemblyData& data) {
    FILE* fp = std::fopen(depth_path.c_str(), "rb");
    if (!fp) return false;

    uint32_t N = data.n_contigs;
    data.total_depth.assign(N, 0.0f);

    char* line_buf = nullptr;
    size_t line_cap = 0;
    ssize_t len = getline(&line_buf, &line_cap, fp);
    if (len <= 0) {
        if (line_buf) free(line_buf);
        std::fclose(fp);
        return false;
    }

    std::vector<std::string> cols;
    {
        std::string hdr(line_buf, static_cast<size_t>(len));
        while (!hdr.empty() && (hdr.back() == '\n' || hdr.back() == '\r')) hdr.pop_back();
        size_t start = 0;
        while (start <= hdr.size()) {
            size_t tab = hdr.find('\t', start);
            if (tab == std::string::npos) {
                cols.push_back(hdr.substr(start));
                break;
            }
            cols.push_back(hdr.substr(start, tab - start));
            start = tab + 1;
        }
    }

    std::vector<int> mean_col_idx;
    std::vector<int> var_col_idx;
    auto is_var_col = [](const std::string& cn) {
        return cn.size() >= 4 &&
               (cn.substr(cn.size() - 4) == "-var" || cn.substr(cn.size() - 4) == "_var");
    };
    bool any_var_tag = false;
    for (size_t c = 3; c < cols.size(); ++c) {
        if (is_var_col(cols[c])) any_var_tag = true;
    }
    if (!any_var_tag && cols.size() >= 5 && ((cols.size() - 3) % 2 == 0)) {
        for (size_t c = 3; c + 1 < cols.size(); c += 2) {
            mean_col_idx.push_back(static_cast<int>(c));
            var_col_idx.push_back(static_cast<int>(c + 1));
        }
    } else {
        for (size_t c = 3; c < cols.size(); ++c) {
            if (is_var_col(cols[c])) continue;
            int vcol = -1;
            if (c + 1 < cols.size() && is_var_col(cols[c + 1])) {
                vcol = static_cast<int>(c + 1);
            }
            mean_col_idx.push_back(static_cast<int>(c));
            var_col_idx.push_back(vcol);
        }
    }

    int S = static_cast<int>(mean_col_idx.size());
    data.n_samples = S;
    if (S > 0) {
        data.sample_mean.assign(static_cast<size_t>(N) * S, 0.0f);
        data.sample_var.assign(static_cast<size_t>(N) * S, 0.0f);
    }

    std::vector<const char*> fields;
    fields.reserve(cols.size() + 4);

    while ((len = getline(&line_buf, &line_cap, fp)) > 0) {
        while (len > 0 && (line_buf[len - 1] == '\n' || line_buf[len - 1] == '\r')) {
            line_buf[--len] = '\0';
        }
        if (len == 0) continue;

        fields.clear();
        fields.push_back(line_buf);
        for (ssize_t i = 0; i < len; ++i) {
            if (line_buf[i] == '\t') {
                line_buf[i] = '\0';
                fields.push_back(line_buf + i + 1);
            }
        }
        if (fields.size() < 3) continue;

        std::string cname(fields[0]);
        size_t sp = cname.find_first_of(" \t");
        if (sp != std::string::npos) cname.resize(sp);
        auto it = data.name_to_id.find(cname);
        if (it == data.name_to_id.end()) continue;
        uint32_t cid = it->second;

        float tot_d = std::strtof(fields[2], nullptr);
        if (!std::isfinite(tot_d) || tot_d < 0.0f) tot_d = 0.0f;

        float sum_m = 0.0f;
        for (int s = 0; s < S; ++s) {
            int mc = mean_col_idx[s];
            int vc = var_col_idx[s];
            float m = (mc < static_cast<int>(fields.size())) ? std::strtof(fields[mc], nullptr) : 0.0f;
            float v = (vc >= 0 && vc < static_cast<int>(fields.size())) ? std::strtof(fields[vc], nullptr) : (1.5f * m);
            if (!std::isfinite(m) || m < 0.0f) m = 0.0f;
            if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
            data.sample_mean[static_cast<size_t>(cid) * S + s] = m;
            data.sample_var[static_cast<size_t>(cid) * S + s] = v;
            sum_m += m;
        }
        data.total_depth[cid] = (S > 0) ? sum_m : tot_d;
    }

    if (line_buf) free(line_buf);
    std::fclose(fp);
    return true;
}

inline std::vector<std::string> parse_bam_manifest(const std::string& manifest_arg) {
    std::vector<std::string> out;
    if (manifest_arg.empty() || manifest_arg == "-") return out;

    FILE* fp = std::fopen(manifest_arg.c_str(), "rb");
    if (!fp) return out;

    std::string base_dir = ".";
    size_t slash = manifest_arg.find_last_of('/');
    if (slash != std::string::npos) {
        base_dir = (slash == 0) ? "/" : manifest_arg.substr(0, slash);
    }

    char* line_buf = nullptr;
    size_t cap = 0;
    ssize_t len = 0;
    while ((len = getline(&line_buf, &cap, fp)) > 0) {
        std::string s(line_buf, static_cast<size_t>(len));
        size_t first = s.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        size_t last = s.find_last_not_of(" \t\r\n");
        s = s.substr(first, last - first + 1);
        if (s.empty() || s == "-" || s[0] == '#') continue;
        if (s[0] == '/') {
            out.push_back(s);
        } else {
            out.push_back(base_dir + "/" + s);
        }
    }
    if (line_buf) free(line_buf);
    std::fclose(fp);
    return out;
}

} // namespace prismbin
