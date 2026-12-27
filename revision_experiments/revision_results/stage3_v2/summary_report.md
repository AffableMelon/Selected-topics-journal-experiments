# Revision Experiments Statistical Summary

Total verified per-seed records: **630**

## Win / Tie / Loss (SG-PBIL-LS vs Baselines, p < 0.05)
| Baseline | Cells | W/T/L (Raw) | W/T/L (Holm) |
|---|---:|---|---|
| Random Layer Pruning | 6 | 6/0/0 | 6/0/0 |
| FPGM | 6 | 5/1/0 | 5/1/0 |
| Taylor / DepGraph | 6 | 2/0/4 | 2/0/4 |
| LAMP | 6 | 6/0/0 | 6/0/0 |

## Experiment B: 4-Row Component Ablation
| Cell | Variant | Top-1 (%) | Feas. Rate (%) | Unconstr. Viol. (%) | Holm p |
|---|---|---:|---:|---:|---:|
| deit_small_50 | (a) Standard PBIL (Two-Sided Soft Penalty) | 81.36 ± 0.87 | 24.9 | 100.0 | 0.0002441 |
| deit_small_50 | (b) PBIL + Hard Knapsack Repair | 81.22 ± 0.62 | 100.0 | 0.0 | 0.0001831 |
| deit_small_50 | (c) Fisher-Saliency PBIL (Two-Sided Soft) | 82.29 ± 0.62 | 19.6 | 100.0 | 0.008545 |
| deit_small_50 | (d) Full Fisher-SG-PBIL + Knapsack | 82.93 ± 0.53 | 100.0 | 0.0 | -- |
| resnet50_50 | (a) Standard PBIL (Two-Sided Soft Penalty) | 78.74 ± 0.41 | 43.9 | 66.7 | 0.0001831 |
| resnet50_50 | (b) PBIL + Hard Knapsack Repair | 76.93 ± 0.59 | 100.0 | 0.0 | 0.0001831 |
| resnet50_50 | (c) Fisher-Saliency PBIL (Two-Sided Soft) | 79.82 ± 0.29 | 47.0 | 53.3 | 0.05713 |
| resnet50_50 | (d) Full Fisher-SG-PBIL + Knapsack | 80.07 ± 0.31 | 100.0 | 0.0 | -- |

## Experiment C: Hybridization Ablation (>=70% FLOPs Reduction)
| Cell | Variant | Top-1 (%) | Top-5 (%) | Latency (ms) | Holm p vs SG |
|---|---|---:|---:|---:|---:|
| deit_small_70 | SG-PBIL-LS | 70.32 ± 0.92 | 92.46 ± 0.46 | 37.96 ± 1.73 | -- |
| deit_small_70 | PBIL + DE/rand/1/bin | 70.81 ± 1.75 | 92.60 ± 0.77 | 37.01 ± 1.64 | 0.5663 |
| deit_small_70 | PBIL + SA | 69.99 ± 1.14 | 92.20 ± 0.53 | 37.07 ± 1.62 | 0.5995 |
| resnet50_70 | SG-PBIL-LS | 73.60 ± 0.54 | 93.60 ± 0.26 | 59.45 ± 4.82 | -- |
| resnet50_70 | PBIL + DE/rand/1/bin | 73.45 ± 0.46 | 93.63 ± 0.18 | 59.96 ± 5.65 | 0.9257 |
| resnet50_70 | PBIL + SA | 73.61 ± 0.58 | 93.58 ± 0.25 | 59.55 ± 5.29 | 0.9453 |
