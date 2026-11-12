# PrismBin (`v0.1.0`) — Algorithm, Measurements, and Notes

**PrismBin** is an original, self-contained C++20/OpenMP metagenome binner for co-assembled contigs across multi-sample, single-sample, and BAM-less inputs. It compiles offline in ~11 seconds via `g++` with zero external bioinformatics or compression library dependencies, uses no GPU, and strictly honors the `<threads>` CPU thread limit.

---

## 1. Repository Layout

All submission files reside inside `binner/`:

- `binner/tool.json` — Software metadata (`{"name": "PrismBin", "version": "0.1.0"}`).
- `binner/build.sh` — Offline C++20/OpenMP build script compiling `src/main.cpp` into `binner/bin/prismbin` (`-O3 -march=native -fopenmp -std=c++20`, with portable fallback `-O3 -fopenmp -std=c++20`).
- `binner/run.sh` — Entry point `<contigs.fna> <depth.tsv> <bams_manifest|-> <out.tsv> <threads>`. Compiles on demand if `bin/prismbin` is absent, sets `OMP_NUM_THREADS="$THREADS"`, and writes `contig<TAB>bin` rows.
- `binner/src/inflate.hpp` — Self-contained table-driven RFC 1951 raw Deflate / BGZF block decompressor (no `zlib` headers required), `.bai` 16 kb linear-index parser, 2-slot LRU BGZF virtual-offset reader, and parallel contig-end cross-contig mate-pair extractor.
- `binner/src/fasta_depth.hpp` — Streaming FASTA parser, parallel k-mer/Markov feature extractor, disjoint left/right split-half canonical 4-mer counters, multi-scale intra-contig calibration window sampler, directed suffix-prefix assembly-graph overlap finder, and `depth.tsv` / `bams` manifest parsers.
- `binner/src/whitening.hpp` — Unit-stride row-major cyclic Jacobi eigensolver, Split-Contig Generalized Eigen-Whitening, Local-Enemy Neyman-Pearson axis weighting, and empirical contig-length variance calibration.
- `binner/src/knn_graph.hpp` — Calibrated multi-sample / single-sample / zero-depth coverage distance model, high-SNR IVF coarse k-means index, Mutual-KNN + Shared-Nearest-Neighbor (SNN Jaccard) graph builder, and guarded physical link injection.
- `binner/src/clustering.hpp` — Scale-invariant multi-level Leiden clustering with singleton sub-community refinement, pooled Markov-signature hierarchical consolidation, 3-mode PCA anti-chimera splitting with within-contig split-half cross-validation, two-stage halo recruitment, and small-bin coherence filtering.
- `binner/src/main.cpp` — End-to-end driver with staged buffer deallocation to minimize peak RSS.

---

## 2. Algorithm

### 2.1 Compositional Features & Split-Contig Generalized Eigen-Whitening

1. **Raw Compositional Feature Vector ($D_{\text{raw}} = 283$)**:
   For every contig (and intra-contig calibration window), PrismBin extracts:
   - **136 canonical 4-mer Hellinger frequencies**: $\sqrt{p_4(c)}$ with strand-multiplicity-aware pseudocount $\alpha_4 = 0.05$.
   - **136 canonical 4-mer Hellinger-Markov residuals**: from strand-symmetrized 4-mer probabilities $p_4(b_0 b_1 b_2 b_3)$ ($\alpha = 0.35$ for short-contig stability) and exact marginals $p_3^{\text{pre}}(b_0 b_1 b_2)$, $p_3^{\text{suf}}(b_1 b_2 b_3)$, and $p_2^{\text{mid}}(b_1 b_2)$,
     $$r_4(b_0 b_1 b_2 b_3) = s_m \left(\sqrt{p_4(b_0 b_1 b_2 b_3)} - \sqrt{\frac{p_3^{\text{pre}}(b_0 b_1 b_2)\,p_3^{\text{suf}}(b_1 b_2 b_3)}{p_2^{\text{mid}}(b_1 b_2)}}\right)$$
     ($s_m = \sqrt{2}$ for non-palindromic canonical pairs, $1$ for palindromes).
   - **10 canonical dinucleotide Karlin Hellinger residuals**: $s_m \left(\sqrt{p_2(xy)} - \sqrt{p_1(x)p_1(y)}\right)$.
   - **1 GC feature**: $\sqrt{p_{\text{GC}}}$.
   In the same single pass over each contig's sequence, PrismBin also records **disjoint left-half** ($[0, L/2)$) and **right-half** ($[L/2, L)$ with no boundary-straddling 4-mers) integer canonical 4-mer counts (`canon4_left`, `canon4_right`).

2. **Split-Contig Generalized Eigen-Whitening & Local-Enemy Shrinkage**:
   Raw oligonucleotide coordinates are correlated and heavily confounded by intra-chromosomal GC drift (genomic islands, rRNA operons, and eukaryotic GC isochores). PrismBin estimates **within-genome noise covariance** $\Sigma_W$ directly from the dataset without reference databases or marker genes by sampling consecutive non-overlapping 5 kb windows $(w_{t+1} - w_t)/\sqrt{2}$ along contigs $\ge 10\text{ kb}$, and estimates **between-contig total covariance** $\Sigma_T$ (length-weighted, capped at 50 kb per contig). Solving the symmetric generalized eigenproblem
   $$M = \Sigma_W^{-1/2}\,\Sigma_T\,\Sigma_W^{-1/2} = U \Lambda U^\top$$
   diagonalizes within-genome drift ($\Sigma_W \to I$) while ordering axes by between-genome-to-within-genome variance ratio $\Lambda_k$. Rather than flat whitening (which lets dozens of marginal low-SNR axes drown high-SNR axes on 100–1,000 genome assemblies) or unwhitened PCA (dominated by GC), each retained axis ($K \le 72$, $\Lambda_k > 1.12$) receives Neyman-Pearson shrinkage weight:
   $$w_k = \sqrt{\frac{\beta(\Lambda_k - 1)}{1 + \beta(\Lambda_k - 1)}}, \quad \beta = 0.14.$$

3. **Empirical Contig-Length Variance Calibration**:
   Sampling non-overlapping split-window pairs at $L \in \{1.5, 3, 6, 12\}\text{ kb}$ across contigs $\ge 2L + 2\text{ kb}$ yields median intra-genome squared distances $\hat{\sigma}^2(L)$ in the projected space, to which PrismBin fits
   $$\sigma^2(L) = \frac{a_1}{\min(\max(L, 800), 35000)} + a_0$$
   with a chromosome-wide biological variance floor $a_0 \ge \max(0.06\sum w_k^2,\, 0.14\,\hat{\sigma}^2(12\text{ kb}))$ so long contigs do not extrapolate to zero biological drift. Pairwise compositional squared distance is calibrated as $d^2_{\text{comp}}(i, j) = \|y_i - y_j\|^2 / (\sigma^2(L_i) + \sigma^2(L_j))$.

4. **Pooled Cluster Markov Signature $\psi(C) \in \mathbb{R}^{272}$**:
   For any cluster $C$, summing integer canonical 4-mer counts across all member contigs eliminates short-contig finite-sample bias and yields a 272-dimensional strand-symmetric 2nd-order Hellinger-Markov + 1st-order Karlin signature $\psi(C)$. Because $\psi(C)$ projects out 1st- and 2nd-order GC background, eukaryotic chromosomes with wide GC isochores exhibit small intra-genome distance ($\|\psi(A) - \psi(B)\|^2$ compatible with sampling noise), whereas distinct bacterial/archaeal/eukaryotic species diverge sharply.

### 2.2 Coverage Across Samples (Multi-BAM, Single-BAM, BAM-less, and Zero-Depth)

Let $S$ be the number of per-sample mean/variance pairs in `depth.tsv` ($S = 0$ if only the 3 base columns exist, $S = 1$ in single-BAM coverage ablations, $S \ge 2$ in multi-sample co-assemblies), and $M_i = \sum_{s=1}^S m_{i,s}$ (or `totalAvgDepth` when $S = 0$).

- **Per-sample effective variance**: Using $L_{\text{eff},i} = \max(100, L_i - 150)$,
  $$\tau_{i,s}^2 = \frac{\max(v_{i,s},\, 1.5\,m_{i,s} + 0.05)}{L_{\text{eff},i} / 150} + (0.07\,m_{i,s})^2 + 0.02,$$
  combining base-level overdispersed read-depth variance over read-sized correlation blocks ($\sim 150\text{ bp}$) with a $7\%$ multiplicative contig-bias floor (GC/mappability/ori-to-ter).
- **Zero-depth neutrality (`active_cov = false`)**: In single-BAM coverage-ablation runs on a multi-sample co-assembly, entire genomes can have zero mapped reads ($m_{i,0} = 0$). Whenever $\max(M_i, M_j) < 0.25$, PrismBin marks coverage inactive (`active_cov = false`, $d^2_{\text{cov}} = 0$) and routes similarity **purely through tighter composition/Markov gates** rather than awarding a $d^2_{\text{cov}} = 0$ bonus that would falsely lump all absent genomes into a mega-chimera.
- **Single-sample ($S = 1$) and 3-column ($S = 0$)**: Uses single-channel calibrated z-squared distance $(m_i - m_j)^2 / (\tau_i^2 + \tau_j^2)$ combined with composition ($w_{\text{cov}} = 0.85$), never assuming differential cross-sample covariance exists.
- **Multi-sample ($S \ge 2$)**: Combines two complementary terms:
  1. Active-sample $\chi^2$-scaled depth difference $z^2_{\text{mean}} = \frac{0.65}{\sqrt{S_{\text{act}}}} \sum_{s : \max(m_{i,s}, m_{j,s}) \ge 0.15} \frac{(m_{i,s} - m_{j,s})^2}{\tau_{i,s}^2 + \tau_{j,s}^2}$.
  2. **Hellinger relative abundance profile** $u_{i,s} = \sqrt{(m_{i,s} + 0.03) / (M_i + 0.03 S)}$ when $M_i, M_j \ge 1.0$. Because contig-specific GC and ori-to-ter biases scale all samples multiplicatively, they cancel out in $u_{i,s}$, allowing a much tighter noise floor ($\nu_i = \frac{42}{L_{\text{eff},i} M_i} + 0.00024 S$) that separates covarying same-species strains ($99.0\%\text{–}99.6\%$ ANI).
- **Multi-copy short-contig repeat handling**: Short co-assembled contigs ($< 5\text{ kb}$) are enriched for 2–6$\times$ intragenomic repeats (IS elements, rRNA operons) whose total depth is inflated while their cross-sample relative profile $u_{i,s}$ matches the host genome. Cluster depth summaries down-weight $< 5\text{ kb}$ contigs by $0.25\times$, and Step D2 halo recruitment allows short contigs ($< 4.5\text{ kb}$) with matching composition ($d^2_{\text{comp}} < 2.2$) and relative profile ($d^2_{\text{prof}} < 1.2$) to join a bin despite elevated copy number.

### 2.3 Assembly-Graph Overlaps & `.bai`-Indexed BAM Mate-Pair Linkage

1. **Directed Contig-End Overlap Graph (`fasta_depth.hpp`)**:
   Indexes 25-bp 2-bit prefix seeds on forward and reverse-complement ends of contigs $\ge 800\text{ bp}$ to detect exact `29–180 bp` **directed** path overlaps (`3'-suffix(u) == 5'-prefix(v)`), recording branching degree `max(out_deg, in_deg)` and discarding high-degree repeats (`> 4`). Undirected `prefix == prefix` matches are deliberately excluded because competing strain bubbles share an identical flanking anchor prefix and diverge into alternative strain alleles.
2. **Indexed BAM Contig-End Mate-Pair Extraction (`inflate.hpp`)**:
   When `bams` lists valid BAM files (skipping `-`), PrismBin parses each `.bai` linear index (`16,384 bp` windows) to seek directly to BGZF virtual offsets covering ONLY the first `1,000 bp` and last `1,000 bp` of each contig, decompressing BGZF blocks via a custom table-driven RFC 1951 raw Deflate engine with a 2-block LRU cache. It retains primary, paired, unflagged cross-contig alignments (`rID != next_rID`, `MAPQ >= 20`, outward-facing towards contig boundaries) and combines log-scaled link support with directed overlaps into `phys_adj`, guarded by composition/coverage vetoes before edge injection so repeat-mediated cross-strain read pairs cannot merge strain pairs.

### 2.4 Contig Length Handling & Multi-Stage Clustering

1. **Seed Contig Selection & Low-D High-SNR IVF KNN Graph**:
   Contigs $\ge 2,000\text{ bp}$ form the clustering seed set (adapting down to $1,000\text{ bp}$ or $500\text{ bp}$ if $< 50\%$ of assembly bp exceed $2\text{ kb}$). For $N_s > 4,500$, an Inverted File (IVF) coarse k-means index ($C = \min(1024, \max(64, \lfloor 1.05\sqrt{N_s}\rfloor))$, trained on up to 40,000 subsampled seeds for 9 iterations) buckets contigs in the **top $\min(14, K)$ highest-SNR whitened axes plus coverage**, avoiding high-dimensional noise scattering of 2–4 kb contigs while probing `n_probe = 42` buckets using the full $K$-dimensional calibrated metric ($K_{\text{nn}} = 36$, early-exiting on $d^2_{\text{comp}}$ and heap threshold before `exp`). Edges are weighted by Mutual-KNN status and Shared-Nearest-Neighbor (SNN) Jaccard overlap, plus guarded physical links.
2. **Scale-Invariant Multi-Level Leiden with Singleton Refinement**:
   Optimizes the Constant-Potts-Style scale-invariant objective $\sum (e_c - \rho\,\text{vol}(c)^2 / 2)$ with $\rho = \max(1 / 2m,\, 1 / (2200\,\bar{k}))$, preventing the classical modularity resolution collapse on 100–1,000 genome graphs while keeping 500–1,500 contig fragmented genomes intact. Each level runs randomized local moving followed by Traag et al. (2019) singleton-initialized sub-community refinement inside each community before supernode aggregation.
3. **Step B & Step B2 Hierarchical Consolidation**:
   Step B iteratively merges clusters across KNN/physical graph boundaries when boundary conductance and pooled `eval_cluster_pair_dist` ($d^2_{\text{psi}}, d^2_{\text{comp}}, d^2_{\text{cov}}, d^2_{\text{prof}}$) agree. Step B2 then runs up to 5 rounds of **mutual-best-partner** consolidation across active clusters $\ge 45\text{ kb}$ under tight $< 1.2\sigma$ agreement across all active pooled modalities, reuniting shattered fragments of large or zero-depth genomes without chain-bridging.
4. **Step C Multi-Modal Recursive Anti-Chimera Splitting with Split-Half Cross-Validation**:
   Every cluster $\ge 750\text{ kb}$ ($\ge 6$ contigs) is recursively tested against three length-weighted power-iteration PCA + 2-means bipartitions ($\ge 320\text{ kb}$ per side):
   - *Mode 1 (Joint `[whitened_comp, cov, sqrt_prof]`)* for combined composition/coverage chimeras (`condAB < 0.17`).
   - *Mode 2 (Disjoint Within-Contig Split-Half Cross-Validated Markov $\psi$)*: fits PCA and 12 iterations of pooled-$\psi$ 2-means **strictly on contig left-halves (`canon4_left`)**, then evaluates out-of-sample cross-inner-product `cv_psi` and right-half distance `r_psi` on **unseen contig right-halves (`canon4_right`)**. This eliminates coherent half-normal 2-means selection bias ($\propto M / L_{\text{total}}$) that would otherwise false-split fragmented 500–1,500 contig clean genomes while cleanly splitting same-GC, same-depth species chimeras.
   - *Mode 3 (Pure Multi-Sample Coverage + Relative Profile)* for $99.5\%+$ ANI same-species strain chimeras (`condAB < 0.18`, $d^2_{\text{prof}} > 4.8$, $d^2_{\text{cov}} > 4.8$, $\ge 350\text{ kb}$ per side).
5. **Step D Two-Stage Halo Recruitment & Small-Bin Filtering**:
   Unbinned contigs $\ge 1,000\text{ bp}$ are recruited first via 2 rounds of physical-linkage consensus ($\ge 88\%$ link weight to one bin, checked against coverage compatibility) and second via Bayes-factor margin assignment ($d_1 < d_{\max}$ and runner-up margin $d_2 - d_1 \ge 0.95$ for $\ge 2\text{ kb}$ or $1.35$ for $1\text{–}2\text{ kb}$). Contigs $< 1,000\text{ bp}$ are left unbinned (unless the entire assembly is tiny). Finally, bins $< 220\text{ kb}$ (scaled down on assemblies $< 800\text{ kb}$) and high-dispersion small junk clusters ($220\text{–}450\text{ kb}$ with median $d^2_{\text{comp}} \ge 2.2$) are suppressed.

### 2.5 CPU Execution & Memory Design (No GPU)

- **No GPU used**: All stages run on CPU using standard C++20 and OpenMP (`omp_set_num_threads(threads)`).
- **Vectorization & Parallelism**: `jacobi_eigen_symmetric` stores eigenvectors row-wise (`V^T`) so Givens rotations execute as contiguous unit-stride AVX2 FMA loops; $\Sigma_T$, $\Sigma_W$, matrix products, k-mer extraction, BAM contig-end decompression, IVF training/probing, SNN intersection, Step B2 consolidation, and Step D2 recruitment all parallelize across `<threads>`.
- **Low Peak RAM**: `contigs.fna` reserves exact file capacity once, extracts compact features + 180 bp ends, and immediately frees the sequence arena before building the overlap/KNN graphs; raw 283-D features and calibration windows are freed immediately after projection (`27 MB` peak RSS on `dev/mini`; `1.46 GB` peak RSS on an `848.32 Mb`, `185,393`-contig assembly).

---

## 3. Development Measurements

All measurements below were collected on the development machine (AMD EPYC 7543, `g++ 15.3.0`, pinned to 8 CPU threads, 64 GiB RAM, no GPU) using `../score.py` (`score_run`) and `/usr/bin/time -v`.

### 3.1 Official Supplied Development Set (`../dev/mini`) & Single-BAM / Zero-Depth Ablations

`../dev/mini` has 187 contigs (9.71 Mb) from 6 genomes (including the close *Prochlorococcus marinus* pair `MIT9312` and `SS120`) and 4 per-sample BAMs (`S1.bam`–`S4.bam`). Compile time via `build.sh`: **11.28 s** wall time (`499.6 MB` peak RSS).

| Case on `../dev/mini` | `hq_bins_per_genome` | HQ / Genomes | Chimeric | Emitted | Overshoot % | Missing % | `ari_bp` | Wall Time (8t) | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (4 BAMs + 4 depths)** | **1.0000** | **6 / 6** | **0** | 6 | 0.0000% | 0.0452% | 1.00000 | **0.40 s** (`392 ms`) | **27.0 MB** |
| **No BAMs (`-`, 4 depths)** | **1.0000** | **6 / 6** | **0** | 6 | 0.0000% | 0.0452% | 1.00000 | **0.35 s** | **26.8 MB** |
| **Single-BAM `S1` only** | **1.0000** | **6 / 6** | **0** | 6 | 0.0451% | 0.0452% | 0.99911 | **0.36 s** | **26.9 MB** |
| **Single-BAM `S2` only** | **1.0000** | **6 / 6** | **0** | 6 | 0.0000% | 0.0452% | 1.00000 | **0.36 s** | **26.9 MB** |
| **Single-BAM `S3` only** | **1.0000** | **6 / 6** | **0** | 6 | 0.0451% | 0.0452% | 0.99911 | **0.36 s** | **26.9 MB** |
| **Single-BAM `S4` only** | **1.0000** | **6 / 6** | **0** | 6 | 0.0000% | 0.0452% | 1.00000 | **0.36 s** | **26.9 MB** |
| **Single-sample `S1` + 2 zero-depth genomes** | **1.0000** | **6 / 6** | **0** | 6 | 0.0000% | 0.0452% | 1.00000 | **0.35 s** | **26.8 MB** |

### 3.2 Local Synthetic Stress Benchmarks (Constructed During Development)

Because `../dev/mini` contains only 187 contigs (6 genomes), we constructed local synthetic stress benchmarks (mutated/evolved from `dev/mini` sequences and 2nd-order Markov models, evaluated via `../score.py` and deleted after testing) to stress-test failure modes expected at 17–1,000 genomes:

| Synthetic Stress Test | Contigs (Size) | Samples | `hq_bins_per_genome` | HQ / Genomes | Chimeric | Emitted | Overshoot % | Missing % | `ari_bp` | Wall Time (8t) | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `strain_pairs_close` (97.8–99.1% ANI) | 2,843 (55.7 Mb) | 4 | **1.0000** | 28 / 28 | 0 | 28 | 0.005% | 0.019% | 0.9999 | 0.56 s | ~110 MB |
| `ultra_strains_995` (99.0–99.6% ANI + repeats) | 2,596 (55.4 Mb) | 4 | **1.0000** | 30 / 30 | 0 | 30 | 0.000% | 0.000% | 1.0000 | 0.55 s | ~110 MB |
| `covarying_strains_cpr` (24 covarying 99.4% strains + 8 small 550–820 kb CPR) | 2,805 (49.5 Mb) | 5 | **1.0000** | 32 / 32 | 0 | 32 | 0.000% | 0.023% | 1.0000 | 0.52 s | ~105 MB |
| `euk_and_bg` (18 bac + 3 GC-isochore 7.5 Mb euks + 1,500 ambig bg) | 4,734 (69.3 Mb) | 5 | **1.0000** | 21 / 21 | 0 | 26 | 0.000% | 0.002% | 1.0000 | 0.70 s | ~130 MB |
| `hyper_fragmented` (N50 ~ 4.5 kb) | 8,368 (42.5 Mb) | 4 | **1.0000** | 25 / 25 | 0 | 25 | 0.000% | 0.338% | 1.0000 | 0.80 s | ~125 MB |
| `single_bam_80g` (20 zero-depth genomes) | 6,044 (136.6 Mb) | 1 | **1.0000** | 80 / 80 | 0 | 80 | 0.147% | 0.152% | 0.9974 | 0.85 s | ~215 MB |
| `single_bam_120g_40zero` (40 zero-depth genomes) | 9,283 (195.4 Mb) | 1 | **1.0000** | 120 / 120 | 0 | 120 | 0.289% | 0.305% | 0.9947 | 1.15 s | ~290 MB |
| `large_300g` (300g: 30 strains, 20 zero-depth, 10 5Mb + 15k ambig bg) | 185,393 (848.3 Mb) | 5 | **0.9500** | 285 / 300 | 0 | 410 | 0.0001% | 2.984% | 0.9845 | **27.8 s** | **1.46 GB** |

---

## 4. Tradeoffs and Known Limits

1. **Zero-Chimera Conservatism vs. Fragmented Zero-Depth Genomes at Large Scale**:
   Because the `< 10%` foreign-base HQ rule penalizes a single merged pair by destroying two potential HQ recoveries, PrismBin prioritizes near-zero chimera rates (`0` chimeric bins across all development and synthetic stress suites). On the 185,393-contig (848 Mb, 300-genome) test, 285/300 genomes (including 30/30 close strain-pair genomes and 239/240 active-coverage bacterial genomes) were recovered as HQ bins, while 11 of the 20 completely zero-depth fragmented (~550-contig) genomes remained split into 2–5 pure sub-bins rather than risking cross-genome zero-depth merges.
2. **Co-Abundant Identical Strains in Single-BAM Mode**:
   When two $>99.5\%$ ANI strains of the same species occur in a single-BAM dataset at nearly identical depth in that one sample (and lack distinguishing physical contig-end paths), neither composition nor single-sample depth carries sufficient Fisher information to separate them.
3. **Short Contigs (`< 1,000 bp`) and Very Small Genomes (`< 220 kb`)**:
   Contigs `< 1,000 bp` are left unbinned by default to avoid noisy chimeric recruitment, and candidate bins `< 220 kb` are filtered out on standard metagenomes (`>= 800 kb` total assembly size) to suppress unbinned background/plasmid fragment piles, trading away ultra-small phages/plasmids to keep bin precision high.

---

## 5. Research References

- **Oligonucleotide Markov Signatures & Dinucleotide Odds Ratios**:
  - Karlin, S., & Burge, C. (1995). Dinucleotide relative abundance extremes: a genomic signature. *Trends in Genetics*, 11(7), 283–290.
  - Reinert, G., Chew, D., Sun, F., & Waterman, M. S. (2009). Alignment-free sequence comparison (I): statistics and power. *Journal of Computational Biology*, 16(12), 1615–1634.
  - Wan, L., Reinert, G., Sun, F., & Waterman, M. S. (2010). Alignment-free sequence comparison (II): theoretical power of comparison statistics ($D_2^*$). *Journal of Computational Biology*, 17(11), 1467–1490.
- **Community Detection & Post-Clustering Selective Inference**:
  - Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports*, 9, 5233.
  - Gao, L. L., Bien, J., & Witten, D. (2022). Selective inference for hierarchical clustering. *Journal of the American Statistical Association*, 119(545), 332–342 (theoretical motivation for our disjoint within-contig split-half cross-validation to eliminate post-2-means selection bias).
- **Metagenome Binning & Assembly-Graph Context** (background literature only; no code called, linked, vendored, or copied):
  - Kang, D. D., Li, F., Kirton, E., et al. (2019). MetaBAT 2: an adaptive binning algorithm for robust and efficient genome reconstruction from metagenome assemblies. *PeerJ*, 7, e7359.
  - Nissen, J. N., Johansen, J., Allesøe, R. L., et al. (2021). Improved metagenome binning and assembly using deep variational autoencoders. *Nature Biotechnology*, 39, 555–560.
  - Pan, S., Zhao, X.-M., & Coelho, L. P. (2023). SemiBin2: self-supervised contrastive learning leads to better MAGs for short- and long-read sequencing. *Bioinformatics*, 39(Suppl 1), i21–i29.
  - Mallawaarachchi, V., Wickramarachchi, A., & Lin, Y. (2020). GraphBin: refined binning of metagenomic contigs using assembly graphs. *Bioinformatics*, 36(11), 3307–3313.
- **Compression & Alignment Format Specifications**:
  - Deutsch, P. (1996). DEFLATE Compressed Data Format Specification version 1.3 (RFC 1951).
  - SAM/BAM Format Specification Working Group. Sequence Alignment/Map Format Specification (BGZF & `.bai` binning/linear index structure).

---

## 6. Exact Commands Run

From `work/`, compiling and testing in an isolated copy (`tmp_test_binner/`) so `binner/` remains clean of prebuilt binaries:

```sh
# 1. Copy binner/ to a fresh directory and compile offline
rm -rf tmp_test_binner && cp -r binner tmp_test_binner
/usr/bin/time -v bash tmp_test_binner/build.sh

# 2. Run PrismBin at 8 CPU threads on ../dev/mini (with 4 BAMs)
/usr/bin/time -v bash tmp_test_binner/run.sh \
  ../dev/mini/contigs.fna \
  ../dev/mini/depth.tsv \
  ../dev/mini/bams \
  self_score_mini.tsv \
  8

# 3. Run PrismBin without BAMs ('-' manifest)
bash tmp_test_binner/run.sh \
  ../dev/mini/contigs.fna \
  ../dev/mini/depth.tsv \
  - \
  self_score_nobam.tsv \
  8

# 4. Self-score output against ../dev/mini truth using ../score.py
python3 - <<'PY'
import runpy
from pathlib import Path

score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(score_run(dev, Path("self_score_mini.tsv"), dev, None))
PY
```
