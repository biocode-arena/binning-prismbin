# Design card: prismbin (binning-v2)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| MetaBAT2 | 0.240 | 0.181 |
| VAMB | 0.180 | 0.119 |
| SemiBin2 | 0.244 | 0.181 |
| QuickBin | 0.330 | 0.263 |
| CONCOCT | 0.237 | 0.144 |

QuickBin explains the largest share of this tool's components alone (0.263).

## Outside the library

RUS is 0.469: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 2 unmapped items as explained gives RUS 0.442; counting them as unexplained gives 0.508.

The reference tools score 0.429 to 0.714 against each other; this tool is within that range. Leave-one-out RUS of each reference, scored against the other references: MetaBAT2 0.429, VAMB 0.625, SemiBin2 0.438, QuickBin 0.714, CONCOCT 0.500. Each reference is scored against the other 4 references and this tool against all 5, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.125, related_in_field 0.062, textbook 0.256, none_recorded 0.025. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Components that no reference tool explains:

| Slot | Concept | Prior-art tier | Basis | Evidence |
|---|---|---|---|---|
| composition_features | `composition_features/linear_transform/discriminant_projection/within_contig_whitened` | textbook | Linear discriminant analysis (Fisher 1936); the between-class and within-class eigenproblem for several classes is credited to Rao (1948). | src/fasta_depth.hpp:413-423; src/whitening.hpp:250-258; src/whitening.hpp:272-305; src/whitening.hpp:311-342 |
| noise_model | `noise_model/composition_uncertainty/within_contig_covariance/unlisted` | none_recorded | - | src/fasta_depth.hpp:413-423; src/whitening.hpp:250-258; src/fasta_depth.hpp:380-437 |
| noise_model | `noise_model/composition_uncertainty/length_dependent_variance/input_calibrated` | textbook | Multinomial sampling variance of k-mer frequencies falls with sequence length (standard statistics). | src/whitening.hpp:115-117; src/whitening.hpp:327-342; src/whitening.hpp:364-416 |
| noise_model | `noise_model/composition_uncertainty/length_dependent_variance/fixed_constants` | textbook | Multinomial sampling variance of k-mer frequencies falls with sequence length (standard statistics). | src/clustering.hpp:399-425; src/clustering.hpp:384-450 |
| noise_model | `noise_model/depth_uncertainty/sampling_error_of_mean/overdispersed_counts` | textbook | Standard error of a mean and the delta method (standard statistics). | src/knn_graph.hpp:26-57; src/knn_graph.hpp:48-57; src/clustering.hpp:399-450; src/clustering.hpp:429-450 |
| distance | `distance/noise_normalised_statistic/variance_weighted_sum/additive_chi_square` | textbook | Chi-square type distance, squared differences divided by their variances (standard statistics). | src/whitening.hpp:120-134; src/knn_graph.hpp:63-111; src/knn_graph.hpp:303-354; src/clustering.hpp:384-450; src/clustering.hpp:1214-1290 |
| clustering_core | `clustering_core/graph_community_detection/modularity_optimisation/leiden` | published_in_field | COMEBin (Wang et al. 2024) clusters contig embeddings with Leiden (Traag et al. 2019); Louvain (Blondel et al. 2008) is the textbook method. | src/clustering.hpp:60-87; src/clustering.hpp:103-143; src/clustering.hpp:157-230; src/clustering.hpp:248-289; src/clustering.hpp:190-230 |
| refinement | `refinement/split/graph_bipartition/recursive_conductance` | textbook | Graph partitioning by conductance, spectral bisection (standard graph algorithms). | src/clustering.hpp:766-831; src/clustering.hpp:781-810; src/clustering.hpp:854-883; src/clustering.hpp:897-938; src/clustering.hpp:729-750; src/clustering.hpp:1027-1039; src/clustering.hpp:1049-1058; src/clustering.hpp:1066-1101 |
| auxiliary_evidence | `auxiliary_evidence/sequence_overlap/end_overlap_links/exact_suffix_prefix` | related_in_field | No binner of this file computes suffix-prefix overlaps of contig ends from the sequences. GraphBin (Mallawaarachchi et al. 2020) uses adjacency of contigs in the assembly graph to refine bins; it takes the links from the assembler and does not compute overlaps, so version 2 maps it to assembly_graph/graph_label_propagation and keeps it here only as the closest related use. | src/fasta_depth.hpp:452-559; src/fasta_depth.hpp:574-605; src/knn_graph.hpp:137-166; src/knn_graph.hpp:475-490; src/clustering.hpp:530-560; src/clustering.hpp:1126-1165 |

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| auxiliary_evidence | Read-pair links also add feature-gated edges to the seed similarity graph and contribute to direct consensus recruitment of unassigned contigs, without first constructing linked groups that become the clustering units; recruitment is separately covered by refinement/recruitment/neighbour_vote/link_neighbours. | no family/method fits: soft_link_evidence only modulates a similarity decision and cannot independently join contigs, whereas hard_link_grouping requires groups subsequently clustered as units; neither describes these additional graph-edge and post-clustering assignment roles. |
| refinement | The final coherence decision rejects whole candidate bins using median variance-normalized member deviation from a pre-recruitment centroid, with a largest-candidate fallback if none survives; only this coherence and fallback logic is considered, not the excluded bin-size cutoffs. | no family/method fits: outlier_removal removes or moves individual members, while quality_score_selection requires marker- or learned-estimator completeness/contamination scores; a whole-bin composition-coherence filter with a largest-bin fallback matches neither method. |

No absent slots.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6-astra, prompt version extraction_v1, 190 anchors checked against the source.
- Mapper: gpt-6-astra, prompt version mapping_v1.
- Ontology: ontology_v2.yaml, version 2, sha256 5a37c13c698f.
- Reference library: binning_sota_v2 (MetaBAT2, VAMB, SemiBin2, QuickBin, CONCOCT).
- Prior-art file: prior_art_v2.yaml, version 2, status draft.
