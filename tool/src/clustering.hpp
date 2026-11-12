#pragma once
#include "knn_graph.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <unordered_map>

namespace prismbin {

struct CSRGraph {
    uint32_t n = 0;
    std::vector<uint64_t> row_ptr;
    std::vector<uint32_t> col_idx;
    std::vector<float> weights;
    std::vector<double> node_w;
    std::vector<double> self_loop;
    double total_2m = 0.0;
};

inline CSRGraph build_csr_from_edges(uint32_t n, const std::vector<SymEdge>& edges) {
    CSRGraph g;
    g.n = n;
    g.row_ptr.assign(n + 1, 0);
    g.node_w.assign(n, 0.0);
    g.self_loop.assign(n, 0.0);

    for (const auto& e : edges) {
        if (e.u == e.v) {
            g.self_loop[e.u] += 2.0 * e.weight;
            g.node_w[e.u] += 2.0 * e.weight;
            g.total_2m += 2.0 * e.weight;
        } else {
            g.row_ptr[e.u + 1]++;
            g.row_ptr[e.v + 1]++;
            g.node_w[e.u] += e.weight;
            g.node_w[e.v] += e.weight;
            g.total_2m += 2.0 * e.weight;
        }
    }
    for (uint32_t i = 0; i < n; ++i) g.row_ptr[i + 1] += g.row_ptr[i];
    g.col_idx.resize(g.row_ptr[n]);
    g.weights.resize(g.row_ptr[n]);

    std::vector<uint64_t> cur = g.row_ptr;
    for (const auto& e : edges) {
        if (e.u == e.v) continue;
        uint64_t pu = cur[e.u]++;
        g.col_idx[pu] = e.v;
        g.weights[pu] = e.weight;
        uint64_t pv = cur[e.v]++;
        g.col_idx[pv] = e.u;
        g.weights[pv] = e.weight;
    }
    return g;
}

// Multi-level Leiden community detection with singleton-initialized sub-community refinement!
inline std::vector<uint32_t> run_scale_invariant_leiden(const CSRGraph& base_g, double rho) {
    uint32_t N0 = base_g.n;
    std::vector<uint32_t> global_comm(N0);
    std::iota(global_comm.begin(), global_comm.end(), 0);
    if (N0 <= 1 || base_g.total_2m <= 0.0) return global_comm;

    CSRGraph cur_g = base_g;
    std::mt19937 rng(20261111);

    for (int level = 0; level < 12; ++level) {
        uint32_t n = cur_g.n;
        std::vector<uint32_t> comm(n);
        std::iota(comm.begin(), comm.end(), 0);
        std::vector<double> comm_vol = cur_g.node_w;
        std::vector<uint32_t> comm_cnt(n, 1);
        std::vector<uint32_t> empty_comms;
        empty_comms.reserve(n / 2);

        std::vector<uint32_t> order(n);
        std::iota(order.begin(), order.end(), 0);

        std::vector<double> nbr_comm_w(n, 0.0);
        std::vector<uint32_t> touched_comms;
        touched_comms.reserve(128);

        bool any_level_move = false;
        for (int sweep = 0; sweep < 16; ++sweep) {
            std::shuffle(order.begin(), order.end(), rng);
            uint32_t n_moved = 0;

            for (uint32_t u : order) {
                uint32_t c_old = comm[u];
                double ku = cur_g.node_w[u];
                if (ku <= 0.0) continue;

                touched_comms.clear();
                for (uint64_t ei = cur_g.row_ptr[u]; ei < cur_g.row_ptr[u + 1]; ++ei) {
                    uint32_t v = cur_g.col_idx[ei];
                    uint32_t cv = comm[v];
                    if (nbr_comm_w[cv] == 0.0) touched_comms.push_back(cv);
                    nbr_comm_w[cv] += cur_g.weights[ei];
                }

                double w_old = nbr_comm_w[c_old];
                double vol_old_excl = comm_vol[c_old] - ku;
                double base_loss = w_old - rho * ku * vol_old_excl;

                uint32_t best_c = c_old;
                double best_gain = 1e-12;

                if (comm_cnt[c_old] > 1 && -base_loss > best_gain && !empty_comms.empty()) {
                    best_gain = -base_loss;
                    best_c = empty_comms.back();
                }

                for (uint32_t c_cand : touched_comms) {
                    if (c_cand == c_old) continue;
                    double gain = (nbr_comm_w[c_cand] - rho * ku * comm_vol[c_cand]) - base_loss;
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_c = c_cand;
                    }
                }

                for (uint32_t c_cand : touched_comms) nbr_comm_w[c_cand] = 0.0;

                if (best_c != c_old) {
                    if (comm_cnt[best_c] == 0) {
                        // Popped empty_comms.back()
                        empty_comms.pop_back();
                    }
                    comm_vol[c_old] -= ku;
                    comm_cnt[c_old]--;
                    if (comm_cnt[c_old] == 0) {
                        empty_comms.push_back(c_old);
                    }
                    comm_vol[best_c] += ku;
                    comm_cnt[best_c]++;
                    comm[u] = best_c;
                    n_moved++;
                    any_level_move = true;
                }
            }
            if (n_moved == 0) break;
        }

        if (!any_level_move) break;

        // True Traag et al. (2019) Leiden Refinement Step:
        // Within each community S found by local moving, initialize nodes as singletons and merge
        // strictly inside S so weakly-bridged two-strain dumbbells never aggregate into one supernode!
        std::vector<uint32_t> refined_comm(n, UINT32_MAX);
        uint32_t next_ref_id = 0;
        std::vector<std::vector<uint32_t>> members(n);
        for (uint32_t u = 0; u < n; ++u) members[comm[u]].push_back(u);

        std::vector<int32_t> in_S_idx(n, -1);
        double rho_ref = 1.15 * rho;

        for (uint32_t c = 0; c < n; ++c) {
            const auto& S_nodes = members[c];
            if (S_nodes.empty()) continue;
            uint32_t ms = static_cast<uint32_t>(S_nodes.size());
            if (ms == 1) {
                refined_comm[S_nodes[0]] = next_ref_id++;
                continue;
            }
            double vol_S = 0.0;
            for (uint32_t i = 0; i < ms; ++i) {
                in_S_idx[S_nodes[i]] = static_cast<int32_t>(i);
                vol_S += cur_g.node_w[S_nodes[i]];
            }

            // Compute each node's edge weight to S \ {u}
            std::vector<uint32_t> sub_c(ms);
            std::iota(sub_c.begin(), sub_c.end(), 0);
            std::vector<double> sub_vol(ms, 0.0);
            std::vector<double> sub_cut_to_S(ms, 0.0);
            std::vector<uint32_t> sub_sz(ms, 1);

            for (uint32_t i = 0; i < ms; ++i) {
                uint32_t u = S_nodes[i];
                sub_vol[i] = cur_g.node_w[u];
                double w_in_S = 0.0;
                for (uint64_t ei = cur_g.row_ptr[u]; ei < cur_g.row_ptr[u + 1]; ++ei) {
                    if (in_S_idx[cur_g.col_idx[ei]] >= 0) w_in_S += cur_g.weights[ei];
                }
                sub_cut_to_S[i] = w_in_S;
            }

            std::vector<double> sub_nbr_w(ms, 0.0);
            std::vector<uint32_t> sub_touched;
            for (uint32_t i = 0; i < ms; ++i) {
                if (sub_sz[sub_c[i]] != 1) continue; // only move singletons in Leiden refinement!
                uint32_t rc_u = sub_c[i];
                double ku = sub_vol[rc_u];
                if (sub_cut_to_S[rc_u] < rho * ku * (vol_S - ku)) continue; // poorly connected to S

                uint32_t u = S_nodes[i];
                sub_touched.clear();
                for (uint64_t ei = cur_g.row_ptr[u]; ei < cur_g.row_ptr[u + 1]; ++ei) {
                    int32_t j = in_S_idx[cur_g.col_idx[ei]];
                    if (j >= 0) {
                        uint32_t rc_v = sub_c[j];
                        if (rc_v != rc_u) {
                            if (sub_nbr_w[rc_v] == 0.0) sub_touched.push_back(rc_v);
                            sub_nbr_w[rc_v] += cur_g.weights[ei];
                        }
                    }
                }

                uint32_t best_rc = rc_u;
                double best_g = 1e-12;
                for (uint32_t cand_rc : sub_touched) {
                    // Check target subcommunity is well-connected inside S
                    if (sub_cut_to_S[cand_rc] < rho * sub_vol[cand_rc] * (vol_S - sub_vol[cand_rc])) continue;
                    double g = sub_nbr_w[cand_rc] - rho_ref * ku * sub_vol[cand_rc];
                    if (g > best_g) {
                        best_g = g;
                        best_rc = cand_rc;
                    }
                }
                for (uint32_t cand_rc : sub_touched) sub_nbr_w[cand_rc] = 0.0;

                if (best_rc != rc_u) {
                    double w_uv = best_g + rho_ref * ku * sub_vol[best_rc];
                    sub_c[i] = best_rc;
                    sub_sz[rc_u] = 0;
                    sub_sz[best_rc]++;
                    sub_vol[best_rc] += ku;
                    sub_cut_to_S[best_rc] += sub_cut_to_S[rc_u] - 2.0 * w_uv;
                }
            }

            std::unordered_map<uint32_t, uint32_t> local_remap;
            for (uint32_t i = 0; i < ms; ++i) {
                uint32_t rc = sub_c[i];
                auto it = local_remap.find(rc);
                if (it == local_remap.end()) {
                    local_remap[rc] = next_ref_id;
                    refined_comm[S_nodes[i]] = next_ref_id++;
                } else {
                    refined_comm[S_nodes[i]] = it->second;
                }
                in_S_idx[S_nodes[i]] = -1;
            }
        }

        if (next_ref_id == n) break;

        for (uint32_t i = 0; i < N0; ++i) {
            global_comm[i] = refined_comm[global_comm[i]];
        }

        std::unordered_map<uint64_t, float> super_edges;
        super_edges.reserve(std::min<size_t>(cur_g.col_idx.size() / 4 + 16, 262144));
        std::vector<double> super_self(next_ref_id, 0.0);
        for (uint32_t u = 0; u < n; ++u) {
            uint32_t cu = refined_comm[u];
            super_self[cu] += cur_g.self_loop[u];
            for (uint64_t ei = cur_g.row_ptr[u]; ei < cur_g.row_ptr[u + 1]; ++ei) {
                uint32_t v = cur_g.col_idx[ei];
                if (u > v) continue;
                uint32_t cv = refined_comm[v];
                float w = cur_g.weights[ei];
                if (cu == cv) {
                    super_self[cu] += 2.0 * w;
                } else {
                    uint32_t lo = std::min(cu, cv);
                    uint32_t hi = std::max(cu, cv);
                    super_edges[(static_cast<uint64_t>(lo) << 32) | hi] += w;
                }
            }
        }

        std::vector<SymEdge> agg_edges;
        agg_edges.reserve(super_edges.size() + next_ref_id);
        for (uint32_t c = 0; c < next_ref_id; ++c) {
            if (super_self[c] > 0.0) {
                agg_edges.push_back({c, c, static_cast<float>(0.5 * super_self[c])});
            }
        }
        for (const auto& kv : super_edges) {
            agg_edges.push_back({
                static_cast<uint32_t>(kv.first >> 32),
                static_cast<uint32_t>(kv.first & 0xFFFFFFFFu),
                kv.second
            });
        }
        cur_g = build_csr_from_edges(next_ref_id, agg_edges);
    }

    std::unordered_map<uint32_t, uint32_t> remap;
    uint32_t next_k = 0;
    for (uint32_t& c : global_comm) {
        auto it = remap.find(c);
        if (it == remap.end()) {
            remap[c] = next_k;
            c = next_k++;
        } else {
            c = it->second;
        }
    }
    return global_comm;
}

struct ClusterSummary {
    std::vector<uint32_t> members;
    uint64_t total_bp = 0;
    std::vector<double> comp_mean;         // [K_comp], length-weighted
    std::vector<uint64_t> pooled_c4;       // [D_K4], exact integer sum across all contigs in cluster!
    std::vector<double> psi_sig;           // [D_PSI = 272], GC-isochore-invariant Markov residual signature!
    double total_depth_mean = 0.0;
    std::vector<double> sample_mean;       // [S]
    std::vector<double> sqrt_prof;         // [S]
    bool active = true;
};

inline void compute_cluster_summary(
    const AssemblyData& data,
    const CompositionalModel& comp_model,
    ClusterSummary& cs)
{
    int K = comp_model.dim;
    int S = data.n_samples;
    cs.comp_mean.assign(K, 0.0);
    cs.pooled_c4.assign(D_K4, 0);
    cs.psi_sig.assign(D_PSI, 0.0);
    cs.sample_mean.assign(S, 0.0);
    cs.sqrt_prof.assign(S, 0.0);
    cs.total_bp = 0;
    cs.total_depth_mean = 0.0;

    double w_sum = 0.0;
    double w_cov_sum = 0.0;
    for (uint32_t cid : cs.members) {
        uint32_t L = data.lengths[cid];
        cs.total_bp += L;
        double w = static_cast<double>(L);
        const float* y = comp_model.embedded.data() + static_cast<size_t>(cid) * K;
        for (int k = 0; k < K; ++k) cs.comp_mean[k] += w * y[k];
        w_sum += w;

        const uint32_t* c4L = data.canon4_left.data() + static_cast<size_t>(cid) * D_K4;
        const uint32_t* c4R = data.canon4_right.data() + static_cast<size_t>(cid) * D_K4;
        for (int m = 0; m < D_K4; ++m) cs.pooled_c4[m] += static_cast<uint64_t>(c4L[m]) + static_cast<uint64_t>(c4R[m]);

        double wc = (L >= 5000) ? w : (0.25 * w);
        cs.total_depth_mean += wc * data.total_depth[cid];
        for (int s = 0; s < S; ++s) {
            cs.sample_mean[s] += wc * data.sample_mean[static_cast<size_t>(cid) * S + s];
        }
        w_cov_sum += wc;
    }
    if (w_sum > 0.0) {
        for (int k = 0; k < K; ++k) cs.comp_mean[k] /= w_sum;
    }
    compute_psi_from_canon4(cs.pooled_c4.data(), cs.psi_sig.data());

    if (w_cov_sum > 0.0) {
        cs.total_depth_mean /= w_cov_sum;
        for (int s = 0; s < S; ++s) cs.sample_mean[s] /= w_cov_sum;
    }
    if (S >= 2) {
        double denom = cs.total_depth_mean + 0.03 * S;
        for (int s = 0; s < S; ++s) {
            cs.sqrt_prof[s] = std::sqrt((cs.sample_mean[s] + 0.03) / denom);
        }
    }
}

inline void eval_cluster_pair_dist(
    const AssemblyData& data,
    const CompositionalModel& comp_model,
    const ClusterSummary& A,
    const ClusterSummary& B,
    double& d2_comp,
    double& d2_psi,
    double& d2_cov,
    double& d2_prof,
    bool& active_cov)
{
    int K = comp_model.dim;
    int S = data.n_samples;
    double sum_c = 0.0;
    for (int k = 0; k < K; ++k) {
        double d = A.comp_mean[k] - B.comp_mean[k];
        sum_c += d * d;
    }
    uint32_t La = static_cast<uint32_t>(std::min<uint64_t>(A.total_bp, 35000));
    uint32_t Lb = static_cast<uint32_t>(std::min<uint64_t>(B.total_bp, 35000));
    d2_comp = sum_c / std::max(1e-9, comp_model.sigma2_for_len(La) + comp_model.sigma2_for_len(Lb));

    // Pooled Hellinger-Markov residual distance (isochore-invariant!)
    double sum_psi = 0.0;
    for (int j = 0; j < D_PSI; ++j) {
        double dp = A.psi_sig[j] - B.psi_sig[j];
        sum_psi += dp * dp;
    }
    double denom_psi = 28.0 / std::max(3000.0, static_cast<double>(A.total_bp))
                     + 28.0 / std::max(3000.0, static_cast<double>(B.total_bp))
                     + (0.0115 * 0.0115);
    d2_psi = sum_psi / denom_psi;

    d2_prof = 0.0;
    if (std::max(A.total_depth_mean, B.total_depth_mean) < 0.25) {
        active_cov = false;
        d2_cov = 0.0;
        return;
    }
    active_cov = true;
    double Leff_a = std::max(500.0, std::min<double>(static_cast<double>(A.total_bp), 60000.0));
    double Leff_b = std::max(500.0, std::min<double>(static_cast<double>(B.total_bp), 60000.0));

    if (S == 0) {
        double ma = A.total_depth_mean, mb = B.total_depth_mean;
        double ta = (1.5 * ma + 0.05) / (Leff_a / 150.0) + (0.06 * ma) * (0.06 * ma) + 0.015;
        double tb = (1.5 * mb + 0.05) / (Leff_b / 150.0) + (0.06 * mb) * (0.06 * mb) + 0.015;
        d2_cov = ((ma - mb) * (ma - mb)) / (ta + tb);
        return;
    }
    if (S == 1) {
        double ma = A.sample_mean[0], mb = B.sample_mean[0];
        double ta = (1.5 * ma + 0.05) / (Leff_a / 150.0) + (0.06 * ma) * (0.06 * ma) + 0.015;
        double tb = (1.5 * mb + 0.05) / (Leff_b / 150.0) + (0.06 * mb) * (0.06 * mb) + 0.015;
        d2_cov = ((ma - mb) * (ma - mb)) / (ta + tb);
        return;
    }

    double sum_z2 = 0.0;
    int n_act = 0;
    for (int s = 0; s < S; ++s) {
        double ma = A.sample_mean[s], mb = B.sample_mean[s];
        if (ma >= 0.15 || mb >= 0.15) {
            double ta = (1.5 * ma + 0.05) / (Leff_a / 150.0) + (0.06 * ma) * (0.06 * ma) + 0.015;
            double tb = (1.5 * mb + 0.05) / (Leff_b / 150.0) + (0.06 * mb) * (0.06 * mb) + 0.015;
            sum_z2 += ((ma - mb) * (ma - mb)) / (ta + tb);
            n_act++;
        }
    }
    double mean_z2 = (n_act > 0) ? (sum_z2 / std::sqrt(static_cast<double>(n_act)) * 0.65) : 0.0;
    if (A.total_depth_mean >= 1.0 && B.total_depth_mean >= 1.0) {
        double psum = 0.0;
        for (int s = 0; s < S; ++s) {
            double dp = A.sqrt_prof[s] - B.sqrt_prof[s];
            psum += dp * dp;
        }
        double pva = 42.0 / (Leff_a * A.total_depth_mean) + 0.00024 * S;
        double pvb = 42.0 / (Leff_b * B.total_depth_mean) + 0.00024 * S;
        d2_prof = psum / (pva + pvb);
        d2_cov = 0.45 * mean_z2 + 0.55 * d2_prof;
    } else {
        d2_cov = mean_z2;
    }
}

inline std::vector<int32_t> run_prism_clustering(
    const AssemblyData& data,
    const CompositionalModel& comp_model,
    const CoverageEvaluator& cov_eval,
    const std::vector<std::vector<PhysicalAdjItem>>& phys_adj,
    int n_threads)
{
    const uint32_t N = data.n_contigs;
    std::vector<int32_t> contig_bin(N, -1);

    uint64_t bp_ge_2000 = 0, bp_ge_1000 = 0;
    for (uint32_t i = 0; i < N; ++i) {
        if (data.lengths[i] >= 2000) bp_ge_2000 += data.lengths[i];
        if (data.lengths[i] >= 1000) bp_ge_1000 += data.lengths[i];
    }
    uint32_t seed_min_len = 2000;
    if (bp_ge_2000 * 2 < data.total_bp) {
        seed_min_len = (bp_ge_1000 * 2 >= data.total_bp) ? 1000 : 500;
    }

    std::vector<uint32_t> seed_ids;
    seed_ids.reserve(N);
    for (uint32_t i = 0; i < N; ++i) {
        if (data.lengths[i] >= seed_min_len) seed_ids.push_back(i);
    }
    if (seed_ids.empty()) {
        for (uint32_t i = 0; i < N; ++i) seed_ids.push_back(i);
    }

    const uint32_t Ns = static_cast<uint32_t>(seed_ids.size());
    std::vector<SymEdge> sym_edges;
    build_seed_knn_graph(data, comp_model, cov_eval, phys_adj, seed_ids, n_threads, sym_edges);

    CSRGraph seed_g = build_csr_from_edges(Ns, sym_edges);

    // Scale-invariant resolution rho:
    // Keeps fragmented 200-600 contig genomes intact while avoiding 1000-genome Modularity resolution collapse!
    double k_bar = (Ns > 0) ? (seed_g.total_2m / Ns) : 1.0;
    double rho = 1.0 / std::max(1e-9, seed_g.total_2m);
    if (k_bar > 0.0) {
        rho = std::max(rho, 1.0 / (2200.0 * k_bar));
    }

    std::vector<uint32_t> init_comm = run_scale_invariant_leiden(seed_g, rho);
    uint32_t n_init = 0;
    for (uint32_t c : init_comm) if (c + 1 > n_init) n_init = c + 1;

    std::vector<ClusterSummary> clusters(n_init);
    for (uint32_t si = 0; si < Ns; ++si) {
        clusters[init_comm[si]].members.push_back(seed_ids[si]);
    }
    for (uint32_t c = 0; c < n_init; ++c) {
        compute_cluster_summary(data, comp_model, clusters[c]);
    }

    // Step B: Conductance + Pooled Markov-Signature & Coverage Hierarchical Merging
    std::vector<uint32_t> seed_to_cl = init_comm;
    for (int merge_round = 0; merge_round < 10; ++merge_round) {
        std::vector<double> cl_vol(clusters.size(), 0.0);
        for (uint32_t si = 0; si < Ns; ++si) {
            cl_vol[seed_to_cl[si]] += seed_g.node_w[si];
        }

        std::unordered_map<uint64_t, double> cross_w;
        cross_w.reserve(clusters.size() * 8 + 16);
        for (const auto& e : sym_edges) {
            uint32_t ca = seed_to_cl[e.u];
            uint32_t cb = seed_to_cl[e.v];
            if (ca == cb) continue;
            uint32_t lo = std::min(ca, cb);
            uint32_t hi = std::max(ca, cb);
            cross_w[(static_cast<uint64_t>(lo) << 32) | hi] += e.weight;
        }

        std::vector<int32_t> cid_to_cl(N, -1);
        for (uint32_t si = 0; si < Ns; ++si) cid_to_cl[seed_ids[si]] = static_cast<int32_t>(seed_to_cl[si]);
        std::unordered_map<uint64_t, double> cross_phys;
        for (uint32_t si = 0; si < Ns; ++si) {
            uint32_t cu = seed_ids[si];
            uint32_t ca = seed_to_cl[si];
            for (const auto& ph : phys_adj[cu]) {
                int32_t cb_s = cid_to_cl[ph.nbr_contig];
                if (cb_s < 0 || static_cast<uint32_t>(cb_s) <= ca) continue;
                uint64_t key = (static_cast<uint64_t>(ca) << 32) | static_cast<uint32_t>(cb_s);
                cross_phys[key] += ph.link_strength;
            }
        }

        struct MergeCand {
            uint32_t a, b;
            double score;
        };
        std::vector<MergeCand> cands;
        for (const auto& kv : cross_w) {
            uint32_t a = static_cast<uint32_t>(kv.first >> 32);
            uint32_t b = static_cast<uint32_t>(kv.first & 0xFFFFFFFFu);
            if (!clusters[a].active || !clusters[b].active) continue;

            double min_vol = std::max(1.0, std::min(cl_vol[a], cl_vol[b]));
            double cond = kv.second / min_vol;
            double phys = 0.0;
            auto pit = cross_phys.find(kv.first);
            if (pit != cross_phys.end()) phys = pit->second;

            if (cond < 0.018 && phys < 3.5) continue;

            double d2_comp = 0.0, d2_psi = 0.0, d2_cov = 0.0, d2_prof = 0.0;
            bool act_cov = false;
            eval_cluster_pair_dist(data, comp_model, clusters[a], clusters[b],
                                   d2_comp, d2_psi, d2_cov, d2_prof, act_cov);

            bool compatible = false;
            if (!act_cov) {
                // Zero-depth clusters: require BOTH tight whitened composition AND tight pooled Markov psi!
                if (d2_psi < 2.2 && d2_comp < 2.2 && (cond >= 0.085 || phys >= 5.0)) {
                    compatible = true;
                } else if (clusters[a].total_bp >= 45000 && clusters[b].total_bp >= 45000 &&
                           cond >= 0.020 && d2_psi < 1.35 && d2_comp < 1.45) {
                    compatible = true;
                }
            } else if (data.n_samples >= 2) {
                // Multi-sample: note how isochore-drifting eukaryotic halves have d2_psi < 1.8 & d2_cov < 1.5 even if d2_comp ~ 5!
                if (d2_psi < 2.2 && d2_cov < 1.8 && d2_prof < 1.6 && (cond >= 0.040 || phys >= 4.0)) {
                    compatible = true;
                } else if (clusters[a].total_bp >= 45000 && clusters[b].total_bp >= 45000 &&
                           cond >= 0.018 && d2_psi < 1.45 && d2_comp < 1.75 && d2_cov < 1.25 && d2_prof < 1.15) {
                    compatible = true;
                } else if (phys >= 6.0 && cond >= 0.05 && d2_psi < 3.0 && d2_cov < 2.8 && d2_prof < 2.4) {
                    compatible = true;
                } else if (d2_comp < 2.4 && d2_psi < 2.8 && d2_cov < 2.2 && d2_prof < 2.0 && cond >= 0.065) {
                    compatible = true;
                }
            } else {
                // Single-BAM active coverage: rely heavily on pooled Markov psi + single-sample depth + graph conductance!
                if (d2_psi < 2.0 && d2_cov < 1.8 && d2_comp < 3.2 && (cond >= 0.055 || phys >= 4.5)) {
                    compatible = true;
                } else if (clusters[a].total_bp >= 45000 && clusters[b].total_bp >= 45000 &&
                           cond >= 0.020 && d2_psi < 1.35 && d2_cov < 1.20 && d2_comp < 1.65) {
                    compatible = true;
                } else if (phys >= 6.5 && d2_psi < 2.6 && d2_cov < 2.5 && d2_comp < 3.8) {
                    compatible = true;
                }
            }

            if (compatible) {
                double sc = cond + 0.04 * phys - 0.12 * (d2_psi + d2_cov);
                cands.push_back({a, b, sc});
            }
        }

        if (cands.empty()) break;
        std::sort(cands.begin(), cands.end(), [](const MergeCand& x, const MergeCand& y) {
            return x.score > y.score;
        });

        std::vector<uint8_t> locked(clusters.size(), 0);
        int merged_cnt = 0;
        for (const auto& mc : cands) {
            if (locked[mc.a] || locked[mc.b] || !clusters[mc.a].active || !clusters[mc.b].active) continue;
            locked[mc.a] = locked[mc.b] = 1;
            clusters[mc.a].members.insert(clusters[mc.a].members.end(),
                                          clusters[mc.b].members.begin(), clusters[mc.b].members.end());
            clusters[mc.b].members.clear();
            clusters[mc.b].active = false;
            compute_cluster_summary(data, comp_model, clusters[mc.a]);
            merged_cnt++;
        }
        if (merged_cnt == 0) break;

        std::vector<uint32_t> cid_map(N, 0);
        for (uint32_t c = 0; c < clusters.size(); ++c) {
            if (!clusters[c].active) continue;
            for (uint32_t cid : clusters[c].members) cid_map[cid] = c;
        }
        for (uint32_t si = 0; si < Ns; ++si) seed_to_cl[si] = cid_map[seed_ids[si]];
    }

    // Step B2: Mutual-Best Pooled-Signature Consolidation
    // Reunites shattered >= 45 kb fragments of large/zero-depth genomes whose contig-level IVF KNN bridges were sparse,
    // requiring tight <1.15-sigma agreement across ALL active pooled signatures AND reciprocal nearest-neighbor partnership!
    for (int cons_round = 0; cons_round < 5; ++cons_round) {
        std::vector<uint32_t> act_cls;
        for (uint32_t c = 0; c < clusters.size(); ++c) {
            if (clusters[c].active && clusters[c].total_bp >= 45000) act_cls.push_back(c);
        }
        size_t M_act = act_cls.size();
        if (M_act <= 1 || M_act > 8000) break;

        std::vector<int32_t> best_partner(M_act, -1);
        std::vector<double> best_dist(M_act, 1e30);

        #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 16)
        for (size_t ia = 0; ia < M_act; ++ia) {
            uint32_t a = act_cls[ia];
            const auto& A = clusters[a];
            double loc_best_d = 1e30;
            int32_t loc_best_ib = -1;

            for (size_t ib = 0; ib < M_act; ++ib) {
                if (ia == ib) continue;
                uint32_t b = act_cls[ib];
                const auto& B = clusters[b];
                if (A.total_bp + B.total_bp > 12000000) continue;

                // Ultra-fast pooled psi pre-filter before full distance check
                double sum_psi = 0.0;
                for (int j = 0; j < D_PSI; ++j) {
                    double dp = A.psi_sig[j] - B.psi_sig[j];
                    sum_psi += dp * dp;
                }
                double denom_psi = 28.0 / std::max(3000.0, static_cast<double>(A.total_bp))
                                 + 28.0 / std::max(3000.0, static_cast<double>(B.total_bp))
                                 + (0.0115 * 0.0115);
                if (sum_psi > 1.75 * denom_psi) continue;

                double d2_comp = 0.0, d2_psi = 0.0, d2_cov = 0.0, d2_prof = 0.0;
                bool act_cov = false;
                eval_cluster_pair_dist(data, comp_model, A, B, d2_comp, d2_psi, d2_cov, d2_prof, act_cov);

                bool ok = false;
                double d_comb = 1e30;
                if (!act_cov) {
                    if (d2_psi < 1.65 && d2_comp < 1.75) {
                        ok = true;
                        d_comb = d2_psi + d2_comp;
                    }
                } else if (data.n_samples >= 2) {
                    if (d2_psi < 1.65 && d2_comp < 1.95 && d2_cov < 1.10 && d2_prof < 0.95) {
                        ok = true;
                        d_comb = d2_psi + d2_cov + d2_prof;
                    }
                } else {
                    if (d2_psi < 1.45 && d2_comp < 1.65 && d2_cov < 0.95) {
                        ok = true;
                        d_comb = d2_psi + d2_cov + 0.5 * d2_comp;
                    }
                }

                if (ok && d_comb < loc_best_d) {
                    loc_best_d = d_comb;
                    loc_best_ib = static_cast<int32_t>(ib);
                }
            }
            best_partner[ia] = loc_best_ib;
            best_dist[ia] = loc_best_d;
        }

        int n_merged_b2 = 0;
        for (size_t ia = 0; ia < M_act; ++ia) {
            int32_t ib = best_partner[ia];
            if (ib <= static_cast<int32_t>(ia)) continue;
            if (best_partner[ib] != static_cast<int32_t>(ia)) continue; // Strictly mutual best partners!
            uint32_t a = act_cls[ia];
            uint32_t b = act_cls[ib];
            if (!clusters[a].active || !clusters[b].active) continue;
            clusters[a].members.insert(clusters[a].members.end(),
                                       clusters[b].members.begin(), clusters[b].members.end());
            clusters[b].members.clear();
            clusters[b].active = false;
            compute_cluster_summary(data, comp_model, clusters[a]);
            n_merged_b2++;
        }
        if (n_merged_b2 == 0) break;
    }

    // Step C: Multi-Modal Recursive Anti-Chimera Split Check
    // Tests 3 complementary PCA-initialized bipartitions:
    //   1) Joint [whitened_comp, cov, sqrt_prof] PCA + length-weighted 2-means
    //   2) GC-invariant Markov-residual psi PCA + exact pooled-psi 2-means (catches same-GC/same-depth species chimeras)
    //   3) Pure coverage + cross-sample abundance profile PCA + 2-means (catches 99.5%+ ANI covarying strain chimeras)
    std::vector<int32_t> cid_to_seed(N, -1);
    for (uint32_t si = 0; si < Ns; ++si) cid_to_seed[seed_ids[si]] = static_cast<int32_t>(si);

    auto compute_sub_conductance = [&](const ClusterSummary& A, const ClusterSummary& B) -> double {
        std::unordered_map<uint32_t, int> seed_side;
        seed_side.reserve(A.members.size() + B.members.size() + 8);
        double volA = 0.0, volB = 0.0, cutAB = 0.0;
        for (uint32_t cid : A.members) {
            int32_t si = cid_to_seed[cid];
            if (si >= 0) { seed_side[si] = 0; volA += seed_g.node_w[si]; }
        }
        for (uint32_t cid : B.members) {
            int32_t si = cid_to_seed[cid];
            if (si >= 0) { seed_side[si] = 1; volB += seed_g.node_w[si]; }
        }
        for (const auto& kv : seed_side) {
            if (kv.second != 0) continue;
            uint32_t u = kv.first;
            for (uint64_t ei = seed_g.row_ptr[u]; ei < seed_g.row_ptr[u + 1]; ++ei) {
                uint32_t v = seed_g.col_idx[ei];
                auto it = seed_side.find(v);
                if (it != seed_side.end() && it->second == 1) cutAB += seed_g.weights[ei];
            }
        }
        return cutAB / std::max(1.0, std::min(volA, volB));
    };

    auto run_pca_2means = [&](const std::vector<uint32_t>& mem,
                              const std::vector<double>& F,
                              const std::vector<double>& W,
                              int Df,
                              uint64_t min_sub_bp,
                              ClusterSummary& subA,
                              ClusterSummary& subB) -> bool
    {
        size_t M = mem.size();
        double w_sum = 0.0;
        for (size_t i = 0; i < M; ++i) w_sum += W[i];
        if (w_sum <= 0.0) return false;

        std::vector<double> mu(Df, 0.0);
        for (size_t i = 0; i < M; ++i) {
            for (int d = 0; d < Df; ++d) mu[d] += W[i] * F[i * Df + d];
        }
        for (int d = 0; d < Df; ++d) mu[d] /= w_sum;

        // Deterministic power iteration for top weighted principal axis (immune to single-contig outliers!)
        std::vector<double> v(Df, 0.0);
        for (int d = 0; d < Df; ++d) {
            v[d] = ((d % 2 == 0) ? 1.0 : -0.73) / std::sqrt(static_cast<double>(Df));
        }
        size_t n_long = 0;
        for (size_t i = 0; i < M; ++i) if (data.lengths[mem[i]] >= 2500) n_long++;
        uint32_t pca_min_len = (n_long >= 4) ? 2500 : 0;

        for (int it = 0; it < 15; ++it) {
            std::vector<double> nv(Df, 0.0);
            for (size_t i = 0; i < M; ++i) {
                if (data.lengths[mem[i]] < pca_min_len) continue;
                const double* fi = F.data() + i * Df;
                double dot = 0.0;
                for (int d = 0; d < Df; ++d) dot += (fi[d] - mu[d]) * v[d];
                double sc = W[i] * dot;
                for (int d = 0; d < Df; ++d) nv[d] += sc * (fi[d] - mu[d]);
            }
            double nrm = 0.0;
            for (int d = 0; d < Df; ++d) nrm += nv[d] * nv[d];
            if (nrm < 1e-24) return false;
            double inv = 1.0 / std::sqrt(nrm);
            for (int d = 0; d < Df; ++d) v[d] = nv[d] * inv;
        }

        std::vector<int> side(M, 0);
        std::vector<double> c0(Df, 0.0), c1(Df, 0.0);
        double w0 = 0.0, w1 = 0.0;
        for (size_t i = 0; i < M; ++i) {
            const double* fi = F.data() + i * Df;
            double dot = 0.0;
            for (int d = 0; d < Df; ++d) dot += (fi[d] - mu[d]) * v[d];
            side[i] = (dot >= 0.0) ? 0 : 1;
            if (side[i] == 0) { w0 += W[i]; for (int d = 0; d < Df; ++d) c0[d] += W[i] * fi[d]; }
            else              { w1 += W[i]; for (int d = 0; d < Df; ++d) c1[d] += W[i] * fi[d]; }
        }
        if (w0 <= 0.0 || w1 <= 0.0) return false;
        for (int d = 0; d < Df; ++d) { c0[d] /= w0; c1[d] /= w1; }

        for (int it = 0; it < 16; ++it) {
            std::vector<double> nc0(Df, 0.0), nc1(Df, 0.0);
            w0 = 0.0; w1 = 0.0;
            bool changed = false;
            for (size_t i = 0; i < M; ++i) {
                const double* fi = F.data() + i * Df;
                double d0 = 0.0, d1 = 0.0;
                for (int d = 0; d < Df; ++d) {
                    double a = fi[d] - c0[d];
                    double b = fi[d] - c1[d];
                    d0 += a * a; d1 += b * b;
                }
                int ns = (d0 <= d1) ? 0 : 1;
                if (ns != side[i]) { side[i] = ns; changed = true; }
                if (ns == 0) { w0 += W[i]; for (int d = 0; d < Df; ++d) nc0[d] += W[i] * fi[d]; }
                else         { w1 += W[i]; for (int d = 0; d < Df; ++d) nc1[d] += W[i] * fi[d]; }
            }
            if (w0 <= 0.0 || w1 <= 0.0) return false;
            for (int d = 0; d < Df; ++d) { c0[d] = nc0[d] / w0; c1[d] = nc1[d] / w1; }
            if (!changed) break;
        }

        subA = ClusterSummary{};
        subB = ClusterSummary{};
        for (size_t i = 0; i < M; ++i) {
            if (side[i] == 0) subA.members.push_back(mem[i]);
            else              subB.members.push_back(mem[i]);
        }
        if (subA.members.size() < 2 || subB.members.size() < 2) return false;
        compute_cluster_summary(data, comp_model, subA);
        compute_cluster_summary(data, comp_model, subB);
        return (subA.total_bp >= min_sub_bp && subB.total_bp >= min_sub_bp);
    };

    // Within-Contig Split-Half Cross-Validated Markov Test:
    // Evaluates disjoint left-half vs unseen right-half pooled Markov signatures (pa_L - pb_L) and (pa_R - pb_R),
    // completely eliminating 2-means half-normal selection bias on fragmented 500..2000 contig genomes!
    auto eval_split_half_cv_psi = [&](const ClusterSummary& A,
                                      const ClusterSummary& B,
                                      double& cv_d2_psi,
                                      double& right_d2_psi)
    {
        uint64_t caL[D_K4] = {0}, cbL[D_K4] = {0};
        uint64_t caR[D_K4] = {0}, cbR[D_K4] = {0};
        for (uint32_t cid : A.members) {
            const uint32_t* cL = data.canon4_left.data() + static_cast<size_t>(cid) * D_K4;
            const uint32_t* cR = data.canon4_right.data() + static_cast<size_t>(cid) * D_K4;
            for (int m = 0; m < D_K4; ++m) { caL[m] += cL[m]; caR[m] += cR[m]; }
        }
        for (uint32_t cid : B.members) {
            const uint32_t* cL = data.canon4_left.data() + static_cast<size_t>(cid) * D_K4;
            const uint32_t* cR = data.canon4_right.data() + static_cast<size_t>(cid) * D_K4;
            for (int m = 0; m < D_K4; ++m) { cbL[m] += cL[m]; cbR[m] += cR[m]; }
        }
        double paL[D_PSI], pbL[D_PSI], paR[D_PSI], pbR[D_PSI];
        compute_psi_from_canon4(caL, paL);
        compute_psi_from_canon4(cbL, pbL);
        compute_psi_from_canon4(caR, paR);
        compute_psi_from_canon4(cbR, pbR);

        double cross_dot = 0.0, sp_right = 0.0;
        for (int j = 0; j < D_PSI; ++j) {
            double dL = paL[j] - pbL[j];
            double dR = paR[j] - pbR[j];
            cross_dot += dL * dR;
            sp_right += dR * dR;
        }
        double denom = 28.0 / std::max(3000.0, static_cast<double>(A.total_bp))
                     + 28.0 / std::max(3000.0, static_cast<double>(B.total_bp))
                     + (0.0115 * 0.0115);
        cv_d2_psi = std::max(0.0, cross_dot) / denom;
        right_d2_psi = sp_right / denom;
    };

    auto propose_psi_split = [&](const std::vector<uint32_t>& mem,
                                 ClusterSummary& subA,
                                 ClusterSummary& subB) -> bool
    {
        size_t M = mem.size();
        if (M < 6) return false;
        // Fit PCA + pooled-psi 2-means STRICTLY on disjoint left-halves (canon4_left) so right-halves remain 100% unseen!
        std::vector<double> XL(M * D_PSI, 0.0);
        std::vector<double> W(M, 0.0);
        double w_sum = 0.0;
        uint64_t tmp_c4[D_K4];
        for (size_t i = 0; i < M; ++i) {
            uint32_t cid = mem[i];
            W[i] = static_cast<double>(data.lengths[cid]);
            w_sum += W[i];
            const uint32_t* c4L = data.canon4_left.data() + static_cast<size_t>(cid) * D_K4;
            for (int m = 0; m < D_K4; ++m) tmp_c4[m] = c4L[m];
            compute_psi_from_canon4(tmp_c4, XL.data() + i * D_PSI);
        }
        if (w_sum <= 0.0) return false;

        std::vector<double> mu(D_PSI, 0.0);
        for (size_t i = 0; i < M; ++i) {
            for (int d = 0; d < D_PSI; ++d) mu[d] += W[i] * XL[i * D_PSI + d];
        }
        for (int d = 0; d < D_PSI; ++d) mu[d] /= w_sum;

        std::vector<double> v(D_PSI, 0.0);
        for (int d = 0; d < D_PSI; ++d) {
            v[d] = ((d % 2 == 0) ? 1.0 : -0.7) / std::sqrt(static_cast<double>(D_PSI));
        }
        for (int it = 0; it < 15; ++it) {
            std::vector<double> nv(D_PSI, 0.0);
            for (size_t i = 0; i < M; ++i) {
                if (W[i] < 2000.0) continue;
                const double* xi = XL.data() + i * D_PSI;
                double dot = 0.0;
                for (int d = 0; d < D_PSI; ++d) dot += (xi[d] - mu[d]) * v[d];
                double sc = W[i] * dot;
                for (int d = 0; d < D_PSI; ++d) nv[d] += sc * (xi[d] - mu[d]);
            }
            double nrm = 0.0;
            for (int d = 0; d < D_PSI; ++d) nrm += nv[d] * nv[d];
            if (nrm < 1e-24) return false;
            double inv = 1.0 / std::sqrt(nrm);
            for (int d = 0; d < D_PSI; ++d) v[d] = nv[d] * inv;
        }

        std::vector<int> side(M, 0);
        for (size_t i = 0; i < M; ++i) {
            double dot = 0.0;
            for (int d = 0; d < D_PSI; ++d) dot += (XL[i * D_PSI + d] - mu[d]) * v[d];
            side[i] = (dot >= 0.0) ? 0 : 1;
        }

        for (int it = 0; it < 12; ++it) {
            uint64_t ca[D_K4] = {0}, cb[D_K4] = {0};
            size_t na = 0, nb = 0;
            for (size_t i = 0; i < M; ++i) {
                const uint32_t* c4L = data.canon4_left.data() + static_cast<size_t>(mem[i]) * D_K4;
                if (side[i] == 0) { na++; for (int m = 0; m < D_K4; ++m) ca[m] += c4L[m]; }
                else              { nb++; for (int m = 0; m < D_K4; ++m) cb[m] += c4L[m]; }
            }
            if (na < 2 || nb < 2) return false;
            double pa[D_PSI], pb[D_PSI];
            compute_psi_from_canon4(ca, pa);
            compute_psi_from_canon4(cb, pb);
            bool changed = false;
            for (size_t i = 0; i < M; ++i) {
                const double* xi = XL.data() + i * D_PSI;
                double da = 0.0, db = 0.0;
                for (int d = 0; d < D_PSI; ++d) {
                    double a = xi[d] - pa[d];
                    double b = xi[d] - pb[d];
                    da += a * a; db += b * b;
                }
                int ns = (da <= db) ? 0 : 1;
                if (ns != side[i]) { side[i] = ns; changed = true; }
            }
            if (!changed) break;
        }

        subA = ClusterSummary{};
        subB = ClusterSummary{};
        for (size_t i = 0; i < M; ++i) {
            if (side[i] == 0) subA.members.push_back(mem[i]);
            else              subB.members.push_back(mem[i]);
        }
        if (subA.members.size() < 2 || subB.members.size() < 2) return false;
        compute_cluster_summary(data, comp_model, subA);
        compute_cluster_summary(data, comp_model, subB);
        return (subA.total_bp >= 320000 && subB.total_bp >= 320000);
    };

    std::vector<size_t> check_queue;
    for (size_t ci = 0; ci < clusters.size(); ++ci) {
        if (clusters[ci].active && clusters[ci].total_bp >= 750000 && clusters[ci].members.size() >= 6) {
            check_queue.push_back(ci);
        }
    }

    size_t q_head = 0;
    while (q_head < check_queue.size() && check_queue.size() < 20000) {
        size_t ci = check_queue[q_head++];
        if (!clusters[ci].active || clusters[ci].total_bp < 750000 || clusters[ci].members.size() < 6) continue;

        const auto mem = clusters[ci].members;
        size_t M = mem.size();
        int K = comp_model.dim;
        int S = data.n_samples;
        int Df = K + ((S >= 2) ? (2 * S) : 1);
        double inv_cs = 1.0 / std::sqrt(std::max(1e-6, comp_model.sigma2_for_len(10000)));

        std::vector<double> F(M * Df, 0.0);
        std::vector<double> W_len(M, 0.0);
        for (size_t i = 0; i < M; ++i) {
            uint32_t cid = mem[i];
            W_len[i] = static_cast<double>(data.lengths[cid]);
            const float* y = comp_model.embedded.data() + static_cast<size_t>(cid) * K;
            for (int k = 0; k < K; ++k) F[i * Df + k] = y[k] * inv_cs;
            if (S == 0) {
                F[i * Df + K] = 1.3 * std::log1p(data.total_depth[cid]);
            } else if (S == 1) {
                F[i * Df + K] = 1.3 * std::log1p(data.sample_mean[cid]);
            } else {
                for (int s = 0; s < S; ++s) {
                    F[i * Df + K + s] = 1.15 * std::log1p(data.sample_mean[static_cast<size_t>(cid) * S + s]);
                }
                if (data.total_depth[cid] >= 0.5f) {
                    const float* sp = cov_eval.sqrt_prof.data() + static_cast<size_t>(cid) * S;
                    for (int s = 0; s < S; ++s) F[i * Df + K + S + s] = 2.6 * sp[s];
                }
            }
        }

        ClusterSummary chosenA, chosenB;
        bool do_split = false;

        // Mode 1: Joint composition + coverage PCA + 2-means
        {
            ClusterSummary sA, sB;
            if (run_pca_2means(mem, F, W_len, Df, 320000, sA, sB)) {
                double condAB = compute_sub_conductance(sA, sB);
                double d2_comp = 0.0, d2_psi = 0.0, d2_cov = 0.0, d2_prof = 0.0;
                bool act_cov = false;
                eval_cluster_pair_dist(data, comp_model, sA, sB, d2_comp, d2_psi, d2_cov, d2_prof, act_cov);
                double cv_psi = 0.0, r_psi = 0.0;
                eval_split_half_cv_psi(sA, sB, cv_psi, r_psi);
                // Debias d2_psi for 2-means selection on full-contig F
                double debiased_psi = std::min(d2_psi, cv_psi);
                if (condAB < 0.17) {
                    if (debiased_psi > 4.5) do_split = true;
                    if (act_cov && (d2_cov > 4.8 || d2_prof > 4.3)) do_split = true;
                    if (!act_cov && debiased_psi > 3.5 && d2_comp > 2.8) do_split = true;
                }
                if (do_split) {
                    chosenA = std::move(sA);
                    chosenB = std::move(sB);
                }
            }
        }

        // Mode 2: Disjoint Left/Right Split-Half Cross-Validated Markov-residual psi PCA + 2-means
        if (!do_split) {
            ClusterSummary pA, pB;
            if (propose_psi_split(mem, pA, pB)) {
                double p_cond = compute_sub_conductance(pA, pB);
                double cv_psi = 0.0, r_psi = 0.0;
                eval_split_half_cv_psi(pA, pB, cv_psi, r_psi);
                if ((p_cond < 0.20 && cv_psi > 4.5 && r_psi > 4.5) ||
                    (p_cond < 0.42 && cv_psi > 6.5 && r_psi > 6.2))
                {
                    do_split = true;
                    chosenA = std::move(pA);
                    chosenB = std::move(pB);
                }
            }
        }

        // Mode 3: Pure multi-sample coverage + abundance profile PCA + 2-means (catches 99.6% ANI strain chimeras)
        if (!do_split && S >= 2 && clusters[ci].total_depth_mean >= 1.5) {
            int Dc = 2 * S;
            std::vector<double> Fc(M * Dc, 0.0);
            std::vector<double> W_cov(M, 0.0);
            for (size_t i = 0; i < M; ++i) {
                uint32_t cid = mem[i];
                uint32_t L = data.lengths[cid];
                W_cov[i] = (L >= 5000) ? static_cast<double>(L) : (0.25 * static_cast<double>(L));
                for (int s = 0; s < S; ++s) {
                    Fc[i * Dc + s] = 1.15 * std::log1p(data.sample_mean[static_cast<size_t>(cid) * S + s]);
                }
                if (data.total_depth[cid] >= 0.5f) {
                    const float* sp = cov_eval.sqrt_prof.data() + static_cast<size_t>(cid) * S;
                    for (int s = 0; s < S; ++s) Fc[i * Dc + S + s] = 3.0 * sp[s];
                }
            }
            ClusterSummary cA, cB;
            if (run_pca_2means(mem, Fc, W_cov, Dc, 350000, cA, cB)) {
                double c_cond = compute_sub_conductance(cA, cB);
                double d2_comp = 0.0, d2_psi = 0.0, d2_cov = 0.0, d2_prof = 0.0;
                bool act_cov = false;
                eval_cluster_pair_dist(data, comp_model, cA, cB, d2_comp, d2_psi, d2_cov, d2_prof, act_cov);
                if (c_cond < 0.18 && act_cov && d2_prof > 4.8 && d2_cov > 4.8) {
                    do_split = true;
                    chosenA = std::move(cA);
                    chosenB = std::move(cB);
                }
            }
        }

        if (do_split) {
            clusters[ci] = std::move(chosenA);
            size_t new_idx = clusters.size();
            clusters.push_back(std::move(chosenB));
            if (clusters[ci].total_bp >= 750000) check_queue.push_back(ci);
            if (clusters[new_idx].total_bp >= 750000) check_queue.push_back(new_idx);
        }
    }

    // Collect candidate bins (>= 60 kb)
    std::vector<ClusterSummary> bins;
    for (auto& c : clusters) {
        if (c.active && c.total_bp >= 60000) {
            bins.push_back(std::move(c));
        }
    }
    if (bins.empty()) {
        for (auto& c : clusters) {
            if (c.active && !c.members.empty()) bins.push_back(std::move(c));
        }
    }

    int32_t M_bins = static_cast<int32_t>(bins.size());
    for (int32_t b = 0; b < M_bins; ++b) {
        for (uint32_t cid : bins[b].members) contig_bin[cid] = b;
    }
    if (M_bins == 0) return contig_bin;

    // Step D1: Physical Linkage Consensus Recruitment (2 rounds)
    bool any_d1 = false;
    for (int round = 0; round < 2; ++round) {
        std::vector<std::pair<uint32_t, int32_t>> new_assigns;
        for (uint32_t u = 0; u < N; ++u) {
            if (contig_bin[u] >= 0 || data.lengths[u] < 1000) continue;
            if (phys_adj[u].empty()) continue;

            std::unordered_map<int32_t, double> bin_w;
            double tot_w = 0.0;
            for (const auto& ph : phys_adj[u]) {
                int32_t nb = contig_bin[ph.nbr_contig];
                if (nb >= 0) {
                    bin_w[nb] += ph.link_strength;
                    tot_w += ph.link_strength;
                }
            }
            if (tot_w < 1.8) continue;

            int32_t best_b = -1;
            double best_w = 0.0;
            for (const auto& kv : bin_w) {
                if (kv.second > best_w) { best_w = kv.second; best_b = kv.first; }
            }
            if (best_b < 0 || best_w / tot_w < 0.88) continue;

            const auto& B = bins[best_b];
            bool ok = true;
            if (data.n_samples >= 2 && data.total_depth[u] >= 2.0f && B.total_depth_mean >= 1.0) {
                const float* pu = cov_eval.sqrt_prof.data() + static_cast<size_t>(u) * data.n_samples;
                double psum = 0.0;
                for (int s = 0; s < data.n_samples; ++s) {
                    double dp = static_cast<double>(pu[s]) - B.sqrt_prof[s];
                    psum += dp * dp;
                }
                double pvb = 42.0 / (std::max(1000.0, static_cast<double>(B.total_bp)) * B.total_depth_mean) + 0.00024 * data.n_samples;
                double d2_prof = psum / (cov_eval.prof_var[u] + pvb);
                if (d2_prof > 6.5) ok = false;
            } else if (data.n_samples <= 1 && B.total_depth_mean >= 2.0 && data.total_depth[u] < 0.15f * B.total_depth_mean) {
                ok = false;
            }
            if (ok) new_assigns.push_back({u, best_b});
        }
        if (new_assigns.empty()) break;
        any_d1 = true;
        for (const auto& pr : new_assigns) {
            contig_bin[pr.first] = pr.second;
            bins[pr.second].members.push_back(pr.first);
            bins[pr.second].total_bp += data.lengths[pr.first];
        }
    }
    if (any_d1) {
        for (int32_t b = 0; b < M_bins; ++b) compute_cluster_summary(data, comp_model, bins[b]);
    }

    // Step D2: Pre-filtered Bayes-Factor Feature Recruitment for remaining unbinned contigs >= 1000 bp
    const int K_comp = comp_model.dim;
    const int S = data.n_samples;
    const double w_cov_rec = (S >= 2) ? std::min(3.8, 1.05 * std::sqrt(static_cast<double>(S))) : 0.85;

    std::vector<int32_t> elig_bins;
    for (int32_t b = 0; b < M_bins; ++b) {
        if (bins[b].total_bp >= 120000 || data.total_bp <= 1000000) elig_bins.push_back(b);
    }
    if (elig_bins.empty()) {
        for (int32_t b = 0; b < M_bins; ++b) elig_bins.push_back(b);
    }

    std::vector<uint32_t> unbinned;
    for (uint32_t u = 0; u < N; ++u) {
        if (contig_bin[u] < 0 && data.lengths[u] >= 1000) unbinned.push_back(u);
    }

    std::vector<int32_t> rec_target(unbinned.size(), -1);
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 128)
    for (size_t ui = 0; ui < unbinned.size(); ++ui) {
        uint32_t u = unbinned[ui];
        uint32_t Lu = data.lengths[u];
        const float* yu = comp_model.embedded.data() + static_cast<size_t>(u) * K_comp;
        double s2_u = comp_model.sigma2_for_len(Lu);
        float Mu = data.total_depth[u];

        int32_t best_b = -1;
        double d1 = 1e30, d2 = 1e30;
        double best_dcomp = 1e30, best_dcov = 1e30;
        bool best_act_cov = false;

        for (int32_t b : elig_bins) {
            const auto& B = bins[b];

            double sum_c = 0.0;
            for (int k = 0; k < K_comp; ++k) {
                double df = static_cast<double>(yu[k]) - B.comp_mean[k];
                sum_c += df * df;
            }
            double s2_b = comp_model.sigma2_for_len(static_cast<uint32_t>(std::min<uint64_t>(B.total_bp, 35000)));
            double dc = sum_c / std::max(1e-9, s2_u + s2_b);
            if (dc > 5.8) continue;

            bool act_cov = (std::max<double>(Mu, B.total_depth_mean) >= 0.25);
            double dcov = 0.0;
            if (act_cov) {
                double Leff_b = std::max(1000.0, std::min<double>(static_cast<double>(B.total_bp), 60000.0));
                if (S == 0) {
                    double df = static_cast<double>(Mu) - B.total_depth_mean;
                    double tb = (1.5 * B.total_depth_mean + 0.05) / (Leff_b / 150.0) + (0.06 * B.total_depth_mean) * (0.06 * B.total_depth_mean) + 0.015;
                    dcov = (df * df) / (cov_eval.sample_tau2[u] + tb);
                } else if (S == 1) {
                    double mu0 = data.sample_mean[u];
                    double df = mu0 - B.sample_mean[0];
                    double tb = (1.5 * B.sample_mean[0] + 0.05) / (Leff_b / 150.0) + (0.06 * B.sample_mean[0]) * (0.06 * B.sample_mean[0]) + 0.015;
                    dcov = (df * df) / (cov_eval.sample_tau2[u] + tb);
                } else {
                    const float* mu_s = data.sample_mean.data() + static_cast<size_t>(u) * S;
                    const float* tu_s = cov_eval.sample_tau2.data() + static_cast<size_t>(u) * S;
                    double sz2 = 0.0;
                    int na = 0;
                    for (int s = 0; s < S; ++s) {
                        if (mu_s[s] >= 0.15f || B.sample_mean[s] >= 0.15) {
                            double tb = (1.5 * B.sample_mean[s] + 0.05) / (Leff_b / 150.0) + (0.06 * B.sample_mean[s]) * (0.06 * B.sample_mean[s]) + 0.015;
                            double df = static_cast<double>(mu_s[s]) - B.sample_mean[s];
                            sz2 += (df * df) / (tu_s[s] + tb);
                            na++;
                        }
                    }
                    double mz2 = (na > 0) ? (sz2 / std::sqrt(static_cast<double>(na)) * 0.65) : 0.0;
                    if (Mu >= 1.0f && B.total_depth_mean >= 1.0) {
                        const float* pu = cov_eval.sqrt_prof.data() + static_cast<size_t>(u) * S;
                        double psum = 0.0;
                        for (int s = 0; s < S; ++s) {
                            double dp = static_cast<double>(pu[s]) - B.sqrt_prof[s];
                            psum += dp * dp;
                        }
                        double pvb = 42.0 / (Leff_b * B.total_depth_mean) + 0.00024 * S;
                        double dprof = psum / (cov_eval.prof_var[u] + pvb);
                        if (Lu < 4500 && Mu > 1.6 * B.total_depth_mean && dprof < 1.2 && dc < 2.2) {
                            dcov = dprof;
                        } else {
                            dcov = 0.45 * mz2 + 0.55 * dprof;
                        }
                    } else {
                        dcov = mz2;
                    }
                }
            }

            double d_tot = act_cov
                ? ((dc + w_cov_rec * dcov) / (1.0 + w_cov_rec))
                : (dc + 0.55);

            if (d_tot < d1) {
                d2 = d1;
                d1 = d_tot;
                best_b = b;
                best_dcomp = dc;
                best_dcov = dcov;
                best_act_cov = act_cov;
            } else if (d_tot < d2) {
                d2 = d_tot;
            }
        }

        if (best_b >= 0) {
            double max_allow = best_act_cov ? ((S >= 2) ? 3.0 : 2.2) : 2.1;
            double min_margin = (Lu < 2000) ? 1.35 : 0.95;
            if (d1 < max_allow && best_dcomp < 4.5 && (!best_act_cov || best_dcov < 4.8) && (d2 - d1) >= min_margin) {
                rec_target[ui] = best_b;
            }
        }
    }

    for (size_t ui = 0; ui < unbinned.size(); ++ui) {
        if (rec_target[ui] >= 0) {
            uint32_t u = unbinned[ui];
            int32_t b = rec_target[ui];
            contig_bin[u] = b;
            bins[b].members.push_back(u);
            bins[b].total_bp += data.lengths[u];
        }
    }

    // Final bin quality & size filter:
    // Suppress tiny < 220 kb fragment piles and high-dispersion small junk piles (220..420 kb)
    uint64_t min_bin_bp = 220000;
    if (data.total_bp < 800000) {
        min_bin_bp = std::max<uint64_t>(5000, data.total_bp / 25);
    }

    auto check_bin_coherence = [&](int32_t b) -> bool {
        const auto& B = bins[b];
        if (B.total_bp < min_bin_bp) return false;
        if (B.total_bp >= 450000 || B.members.size() <= 3) return true;
        // For small 220..450kb candidate bins (e.g. small CPR vs chimeric leftover dustbin), check internal dispersion!
        std::vector<double> dcs;
        dcs.reserve(B.members.size());
        double s2_b = comp_model.sigma2_for_len(30000);
        for (uint32_t cid : B.members) {
            const float* y = comp_model.embedded.data() + static_cast<size_t>(cid) * K_comp;
            double sc = 0.0;
            for (int k = 0; k < K_comp; ++k) {
                double df = static_cast<double>(y[k]) - B.comp_mean[k];
                sc += df * df;
            }
            dcs.push_back(sc / std::max(1e-9, comp_model.sigma2_for_len(data.lengths[cid]) + s2_b));
        }
        std::nth_element(dcs.begin(), dcs.begin() + dcs.size() / 2, dcs.end());
        return dcs[dcs.size() / 2] < 2.2;
    };

    std::vector<uint8_t> keep_bin(M_bins, 0);
    int32_t valid_bins = 0;
    for (int32_t b = 0; b < M_bins; ++b) {
        if (check_bin_coherence(b)) {
            keep_bin[b] = 1;
            valid_bins++;
        }
    }
    if (valid_bins == 0) {
        int32_t best_b = 0;
        for (int32_t b = 1; b < M_bins; ++b) {
            if (bins[b].total_bp > bins[best_b].total_bp) best_b = b;
        }
        keep_bin[best_b] = 1;
    }

    std::vector<int32_t> final_remap(M_bins, -1);
    int32_t next_out = 0;
    for (int32_t b = 0; b < M_bins; ++b) {
        if (keep_bin[b]) final_remap[b] = next_out++;
    }
    for (uint32_t u = 0; u < N; ++u) {
        if (contig_bin[u] >= 0) {
            contig_bin[u] = final_remap[contig_bin[u]];
        }
    }
    return contig_bin;
}

} // namespace prismbin
