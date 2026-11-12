#pragma once
#include "fasta_depth.hpp"
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>

namespace prismbin {

// Fast cyclic Jacobi symmetric eigensolver with unit-stride row-major eigenvector accumulation
inline void jacobi_eigen_symmetric(int n, std::vector<double>& A, std::vector<double>& evals, std::vector<double>& V) {
    // Store V^T (each row p is eigenvector p) so Givens updates are contiguous AVX2 loops!
    std::vector<double> Vt(static_cast<size_t>(n) * n, 0.0);
    double diag_norm = 0.0;
    for (int i = 0; i < n; ++i) {
        Vt[static_cast<size_t>(i) * n + i] = 1.0;
        diag_norm += std::abs(A[static_cast<size_t>(i) * n + i]);
    }
    double tol = std::max(1e-13, 1e-8 * (diag_norm / std::max(1, n)));

    constexpr int MAX_SWEEPS = 25;
    for (int sweep = 0; sweep < MAX_SWEEPS; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            const double* row_p = A.data() + static_cast<size_t>(p) * n;
            for (int q = p + 1; q < n; ++q) {
                double a_pq = std::abs(row_p[q]);
                if (a_pq > max_off) max_off = a_pq;
            }
        }
        if (max_off < tol) break;

        double thresh = (sweep < 3) ? (0.2 * max_off / (n * n)) : (0.02 * tol);
        for (int p = 0; p < n - 1; ++p) {
            double* row_p = A.data() + static_cast<size_t>(p) * n;
            double* vp = Vt.data() + static_cast<size_t>(p) * n;
            for (int q = p + 1; q < n; ++q) {
                double apq = row_p[q];
                double abs_apq = std::abs(apq);
                if (abs_apq <= thresh) continue;

                double* row_q = A.data() + static_cast<size_t>(q) * n;
                double app = row_p[p];
                double aqq = row_q[q];
                if (abs_apq < 1e-12 * (std::abs(app) + std::abs(aqq))) {
                    row_p[q] = 0.0;
                    row_q[p] = 0.0;
                    continue;
                }

                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                // Contiguous row update on symmetric A
                for (int r = 0; r < n; ++r) {
                    double arp = row_p[r];
                    double arq = row_q[r];
                    row_p[r] = c * arp - s * arq;
                    row_q[r] = s * arp + c * arq;
                }
                // Mirror updated rows to columns p and q, then set exact 2x2 pivot block
                for (int r = 0; r < n; ++r) {
                    A[static_cast<size_t>(r) * n + p] = row_p[r];
                    A[static_cast<size_t>(r) * n + q] = row_q[r];
                }
                row_p[p] = app - t * apq;
                row_q[q] = aqq + t * apq;
                row_p[q] = 0.0;
                row_q[p] = 0.0;

                // Contiguous row update on Vt
                double* vq = Vt.data() + static_cast<size_t>(q) * n;
                for (int r = 0; r < n; ++r) {
                    double vrp = vp[r];
                    double vrq = vq[r];
                    vp[r] = c * vrp - s * vrq;
                    vq[r] = s * vrp + c * vrq;
                }
            }
        }
    }

    evals.resize(n);
    for (int i = 0; i < n; ++i) evals[i] = A[static_cast<size_t>(i) * n + i];

    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return evals[a] > evals[b]; });

    std::vector<double> sorted_evals(n);
    V.assign(static_cast<size_t>(n) * n, 0.0);
    for (int j = 0; j < n; ++j) {
        int src = order[j];
        sorted_evals[j] = evals[src];
        const double* vsrc = Vt.data() + static_cast<size_t>(src) * n;
        for (int r = 0; r < n; ++r) {
            V[static_cast<size_t>(r) * n + j] = vsrc[r];
        }
    }
    evals.swap(sorted_evals);
}

struct CompositionalModel {
    int dim = 0;                         // Embedded dimension (<= 72)
    std::vector<double> mean_vec;        // [D_RAW]
    std::vector<double> proj_mat;        // [D_RAW * dim], row-major: y = (x - mu) * proj_mat
    std::vector<float> embedded;         // [n_contigs * dim]
    double var_a1 = 2500.0;              // Empirical variance curve: sigma^2(L) = var_a1 / min(L, 35000) + var_a0
    double var_a0 = 0.5;

    inline double sigma2_for_len(uint32_t len) const {
        double Lc = std::max(800.0, std::min<double>(static_cast<double>(len), 35000.0));
        return var_a1 / Lc + var_a0;
    }

    inline float dist2_raw(uint32_t i, uint32_t j) const {
        const float* yi = embedded.data() + static_cast<size_t>(i) * dim;
        const float* yj = embedded.data() + static_cast<size_t>(j) * dim;
        float sum2 = 0.0f;
        for (int k = 0; k < dim; ++k) {
            float d = yi[k] - yj[k];
            sum2 += d * d;
        }
        return sum2;
    }

    inline double dist2_calibrated(uint32_t i, uint32_t j, uint32_t Li, uint32_t Lj) const {
        double sum2 = static_cast<double>(dist2_raw(i, j));
        double denom = sigma2_for_len(Li) + sigma2_for_len(Lj);
        return sum2 / std::max(1e-9, denom);
    }
};

inline void fit_compositional_model(const AssemblyData& data, int n_threads, CompositionalModel& model) {
    const uint32_t N = data.n_contigs;
    model.mean_vec.assign(D_RAW, 0.0);

    uint32_t min_len_T = 3000;
    uint32_t cnt_T = 0;
    for (uint32_t i = 0; i < N; ++i) if (data.lengths[i] >= min_len_T) cnt_T++;
    if (cnt_T < 30) {
        min_len_T = 1000;
        cnt_T = 0;
        for (uint32_t i = 0; i < N; ++i) if (data.lengths[i] >= min_len_T) cnt_T++;
    }
    if (cnt_T < 10) min_len_T = 0;

    double w_sum = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        if (data.lengths[i] < min_len_T) continue;
        double w = std::min<double>(static_cast<double>(data.lengths[i]), 50000.0);
        const float* x = data.raw_comp.data() + static_cast<size_t>(i) * D_RAW;
        for (int d = 0; d < D_RAW; ++d) model.mean_vec[d] += w * x[d];
        w_sum += w;
    }
    if (w_sum <= 0.0) w_sum = 1.0;
    for (int d = 0; d < D_RAW; ++d) model.mean_vec[d] /= w_sum;

    std::vector<uint32_t> idx_T;
    idx_T.reserve(N);
    for (uint32_t i = 0; i < N; ++i) if (data.lengths[i] >= min_len_T) idx_T.push_back(i);
    size_t step_T = (idx_T.size() > 25000) ? (idx_T.size() / 25000) : 1;
    std::vector<uint32_t> sub_T;
    sub_T.reserve(25001);
    for (size_t ii = 0; ii < idx_T.size(); ii += step_T) sub_T.push_back(idx_T[ii]);

    std::vector<double> Sigma_T(D_RAW * D_RAW, 0.0);
    double w_cov_sum = 0.0;
    {
        std::vector<std::vector<double>> thr_ST(n_threads, std::vector<double>(D_RAW * D_RAW, 0.0));
        std::vector<double> thr_w(n_threads, 0.0);
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            double* loc_S = thr_ST[tid].data();
            double loc_w = 0.0;
            double xc[D_RAW];
            #pragma omp for schedule(static)
            for (size_t si = 0; si < sub_T.size(); ++si) {
                uint32_t cid = sub_T[si];
                double w = std::min<double>(static_cast<double>(data.lengths[cid]), 50000.0);
                const float* x = data.raw_comp.data() + static_cast<size_t>(cid) * D_RAW;
                for (int d = 0; d < D_RAW; ++d) xc[d] = static_cast<double>(x[d]) - model.mean_vec[d];
                for (int r = 0; r < D_RAW; ++r) {
                    double wr = w * xc[r];
                    double* row = loc_S + r * D_RAW;
                    for (int c = r; c < D_RAW; ++c) row[c] += wr * xc[c];
                }
                loc_w += w;
            }
            thr_w[tid] = loc_w;
        }
        for (int t = 0; t < n_threads; ++t) {
            w_cov_sum += thr_w[t];
            for (int r = 0; r < D_RAW; ++r) {
                for (int c = r; c < D_RAW; ++c) {
                    Sigma_T[r * D_RAW + c] += thr_ST[t][r * D_RAW + c];
                }
            }
        }
    }
    if (w_cov_sum <= 0.0) w_cov_sum = 1.0;
    for (int r = 0; r < D_RAW; ++r) {
        for (int c = r; c < D_RAW; ++c) {
            Sigma_T[r * D_RAW + c] /= w_cov_sum;
            Sigma_T[c * D_RAW + r] = Sigma_T[r * D_RAW + c];
        }
    }

    constexpr int MAX_DIM = 72;
    double sum_w2 = 1.0;
    if (data.n_win5k_diffs >= 25) {
        std::vector<double> Sigma_W(D_RAW * D_RAW, 0.0);
        {
            std::vector<std::vector<double>> thr_SW(n_threads, std::vector<double>(D_RAW * D_RAW, 0.0));
            #pragma omp parallel num_threads(n_threads)
            {
                int tid = omp_get_thread_num();
                double* loc_W = thr_SW[tid].data();
                #pragma omp for schedule(static)
                for (uint32_t k = 0; k < data.n_win5k_diffs; ++k) {
                    const float* df = data.win5k_diffs.data() + static_cast<size_t>(k) * D_RAW;
                    for (int r = 0; r < D_RAW; ++r) {
                        double vr = df[r];
                        double* row = loc_W + r * D_RAW;
                        for (int c = r; c < D_RAW; ++c) row[c] += vr * df[c];
                    }
                }
            }
            for (int t = 0; t < n_threads; ++t) {
                for (int r = 0; r < D_RAW; ++r) {
                    for (int c = r; c < D_RAW; ++c) {
                        Sigma_W[r * D_RAW + c] += thr_SW[t][r * D_RAW + c];
                    }
                }
            }
        }
        double trace_W = 0.0;
        for (int r = 0; r < D_RAW; ++r) {
            for (int c = r; c < D_RAW; ++c) {
                Sigma_W[r * D_RAW + c] /= data.n_win5k_diffs;
                Sigma_W[c * D_RAW + r] = Sigma_W[r * D_RAW + c];
            }
            trace_W += Sigma_W[r * D_RAW + r];
        }
        double reg = std::max(1e-8, 2e-4 * trace_W / D_RAW);
        for (int r = 0; r < D_RAW; ++r) Sigma_W[r * D_RAW + r] += reg;

        std::vector<double> ew, Uw;
        jacobi_eigen_symmetric(D_RAW, Sigma_W, ew, Uw);

        std::vector<double> W_half_inv(D_RAW * D_RAW, 0.0);
        std::vector<double> inv_s_vec(D_RAW);
        for (int k = 0; k < D_RAW; ++k) inv_s_vec[k] = 1.0 / std::sqrt(std::max(ew[k], reg * 0.5));

        #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 8)
        for (int r = 0; r < D_RAW; ++r) {
            const double* ur_row = Uw.data() + r * D_RAW;
            for (int c = r; c < D_RAW; ++c) {
                const double* uc_row = Uw.data() + c * D_RAW;
                double acc = 0.0;
                for (int k = 0; k < D_RAW; ++k) acc += ur_row[k] * inv_s_vec[k] * uc_row[k];
                W_half_inv[r * D_RAW + c] = acc;
                W_half_inv[c * D_RAW + r] = acc;
            }
        }

        std::vector<double> tmp(D_RAW * D_RAW, 0.0);
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int i = 0; i < D_RAW; ++i) {
            double* ti = tmp.data() + i * D_RAW;
            for (int k = 0; k < D_RAW; ++k) {
                double aik = W_half_inv[i * D_RAW + k];
                const double* sk = Sigma_T.data() + k * D_RAW;
                for (int j = 0; j < D_RAW; ++j) ti[j] += aik * sk[j];
            }
        }
        std::vector<double> M_mat(D_RAW * D_RAW, 0.0);
        #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 8)
        for (int i = 0; i < D_RAW; ++i) {
            for (int k = 0; k < D_RAW; ++k) {
                double tik = tmp[i * D_RAW + k];
                const double* wk = W_half_inv.data() + k * D_RAW;
                for (int j = i; j < D_RAW; ++j) {
                    M_mat[i * D_RAW + j] += tik * wk[j];
                }
            }
        }
        for (int i = 0; i < D_RAW; ++i) {
            for (int j = i + 1; j < D_RAW; ++j) M_mat[j * D_RAW + i] = M_mat[i * D_RAW + j];
        }

        std::vector<double> lam, U;
        jacobi_eigen_symmetric(D_RAW, M_mat, lam, U);

        int keep = 0;
        for (int k = 0; k < std::min(MAX_DIM, D_RAW); ++k) {
            if (lam[k] > 1.12 || k < 8) keep++;
            else break;
        }
        keep = std::max(8, std::min(MAX_DIM, keep));
        model.dim = keep;
        model.proj_mat.assign(static_cast<size_t>(D_RAW) * keep, 0.0);

        // Local-Enemy Neyman-Pearson optimal LLR weights (beta = 0.14):
        // Prevents dozens of marginal noise axes from drowning high-SNR axes on 100..1000 genome datasets!
        constexpr double BETA = 0.14;
        sum_w2 = 0.0;
        for (int k = 0; k < keep; ++k) {
            double excess = std::max(0.0, lam[k] - 1.0);
            double snr_weight = (excess > 0.02)
                ? std::sqrt((BETA * excess) / (1.0 + BETA * excess))
                : 0.05;
            sum_w2 += snr_weight * snr_weight;
            for (int r = 0; r < D_RAW; ++r) {
                double acc = 0.0;
                for (int m = 0; m < D_RAW; ++m) {
                    acc += W_half_inv[r * D_RAW + m] * U[m * D_RAW + k];
                }
                model.proj_mat[static_cast<size_t>(r) * keep + k] = acc * snr_weight;
            }
        }
        model.var_a1 = 4200.0 * sum_w2;
        model.var_a0 = 0.08 * sum_w2;
    } else {
        std::vector<double> lam, U;
        std::vector<double> S_copy = Sigma_T;
        jacobi_eigen_symmetric(D_RAW, S_copy, lam, U);
        int keep = 28;
        model.dim = keep;
        model.proj_mat.assign(static_cast<size_t>(D_RAW) * keep, 0.0);
        for (int k = 0; k < keep; ++k) {
            for (int r = 0; r < D_RAW; ++r) {
                model.proj_mat[static_cast<size_t>(r) * keep + k] = U[r * D_RAW + k];
            }
        }
        model.var_a1 = 22.0;
        model.var_a0 = 0.001;
    }

    int K = model.dim;
    model.embedded.resize(static_cast<size_t>(N) * K);
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (uint32_t i = 0; i < N; ++i) {
        const float* x = data.raw_comp.data() + static_cast<size_t>(i) * D_RAW;
        float* y = model.embedded.data() + static_cast<size_t>(i) * K;
        double xc_loc[D_RAW];
        for (int r = 0; r < D_RAW; ++r) xc_loc[r] = static_cast<double>(x[r]) - model.mean_vec[r];
        for (int k = 0; k < K; ++k) {
            double acc = 0.0;
            for (int r = 0; r < D_RAW; ++r) {
                acc += xc_loc[r] * model.proj_mat[static_cast<size_t>(r) * K + k];
            }
            y[k] = static_cast<float>(acc);
        }
    }

    std::vector<double> emp_Ls;
    std::vector<double> emp_s2;
    for (int sc = 0; sc < 4; ++sc) {
        size_t n_pairs = data.calib_pairs[sc].size() / (2 * D_RAW);
        if (n_pairs < 12) continue;
        std::vector<double> d2s(n_pairs);
        for (size_t p = 0; p < n_pairs; ++p) {
            const float* x1 = data.calib_pairs[sc].data() + p * 2 * D_RAW;
            const float* x2 = x1 + D_RAW;
            double dist2 = 0.0;
            for (int k = 0; k < K; ++k) {
                double acc = 0.0;
                for (int r = 0; r < D_RAW; ++r) {
                    acc += (static_cast<double>(x1[r]) - static_cast<double>(x2[r])) *
                           model.proj_mat[static_cast<size_t>(r) * K + k];
                }
                dist2 += acc * acc;
            }
            d2s[p] = 0.5 * dist2;
        }
        std::nth_element(d2s.begin(), d2s.begin() + n_pairs / 2, d2s.end());
        emp_Ls.push_back(static_cast<double>(AssemblyData::CALIB_LENS[sc]));
        emp_s2.push_back(d2s[n_pairs / 2]);
    }

    if (emp_Ls.size() >= 2) {
        int m = static_cast<int>(emp_Ls.size());
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int i = 0; i < m; ++i) {
            double x = 1.0 / emp_Ls[i];
            double y = emp_s2[i];
            sx += x; sy += y; sxx += x * x; sxy += x * y;
        }
        double denom = m * sxx - sx * sx;
        // Minimum biological chromosome-wide floor (~12% of 12kb window variance) so 50kb+ halves don't extrapolate to 0 variance!
        double min_a0 = std::max(0.06 * sum_w2, 0.14 * emp_s2.back());
        if (denom > 1e-18) {
            double a1 = (m * sxy - sx * sy) / denom;
            double a0 = (sy - a1 * sx) / m;
            if (a1 < 0.25 * model.var_a1) {
                a1 = 0.25 * model.var_a1;
                a0 = (sy - a1 * sx) / m;
            }
            if (a0 < min_a0) {
                a0 = min_a0;
                a1 = std::max(0.25 * model.var_a1, (sxy - a0 * sx) / std::max(1e-18, sxx));
            }
            model.var_a1 = a1;
            model.var_a0 = a0;
        }
    } else if (emp_Ls.size() == 1) {
        double scale = emp_s2[0] / std::max(1e-9, model.sigma2_for_len(static_cast<uint32_t>(emp_Ls[0])));
        scale = std::clamp(scale, 0.25, 4.0);
        model.var_a1 *= scale;
        model.var_a0 *= scale;
    }
}

} // namespace prismbin
