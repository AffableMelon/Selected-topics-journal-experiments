# Assignment 2 group roster and contribution matrix

The roster follows the author line in the paper *Saliency-Guided Population-Based Incremental Learning for Structural Pruning Under a Hard FLOPs Budget*. Each member should record their actual work on this assignment and add a link to their own commit, manuscript revision, or experiment record. Confirm the entries before including the matrix on page one.

| Group member | Confirmed Assignment 2 contribution | Commit or artifact link |
|---|---|---|
| Binyam Abrha | Kaggle notebook, ImageNet-1k data loader, benchmark configuration, Colab/Kaggle runner, and reproduction entry point | [Kaggle notebook](notebooks/Kaggle.ipynb), [ImageNet loader](experiments/imagenet_data.py), [benchmark settings](experiments/configs/imagenet_benchmark.json), [Kaggle benchmark runner](experiments/run_colab_benchmark.py), [reproduction entry point](publication/reproduce.py) |
| Kibreab Chanyalew | Custom PBIL, UMDA, guided hybrid variants, fixed-generation swap local search, and benchmark method setup | [EDA loop](src/eda/base_eda.py), [PBIL](src/eda/pbil.py), [UMDA](src/eda/umda.py), [guided variants](src/eda/hybrids.py), [local search](src/eda/local_search.py), [benchmark method setup](experiments/run_final_benchmark.py) |
| Natnael Yohanes | Coupled ResNet-50/DeiT-Small structural layouts, physical pruning, masked fitness evaluation, FLOPs repair/swaps, and pruning tests | [Model layouts and pruning](src/problems/pruning.py), [masked fitness](src/problems/pruning_search.py), [pruning repair](src/problems/pruning_repair.py), [budget projection](src/eda/binary_budget.py), [pruning tests](tests/test_pruning.py) |
| Saron Yitbareck | Archive merge/collection, provenance validation, report generation, paired statistical tests, result tables, and SVG plots | [Archive collection](publication/collect.py), [merge script](publication/merge.py), [report generator](publication/report.py), [benchmark analysis](experiments/analyze_final_benchmark.py), [statistical routines](src/utils/stats.py), [results tables](results/tables/), [plots](results/plots/) |
| Sisay Tadewos | L1-Pruning baseline, ImageNet short-recovery protocol, Stage 2 extended 10-epoch recovery pipeline, and extended results | [L1 pruning](src/baselines/l1_pruner.py), [short-recovery protocol](experiments/final_pruning_protocol.py), [extended recovery runner](experiments/run_recovery_v2.py), [extended recovery configuration](experiments/configs/recovery_v2.json), [recovery records](results/extended/) |

## Recording the team’s work

Each teammate can commit a contribution they actually made under their own GitHub account. This can be implementation, reproducibility documentation, notebook verification, results analysis, or a contribution note with evidence of their manuscript work. The repository packaging commits document the packaging work.

## Assigned file ownership

These are the approved ownership assignments for the Assignment 2 release. Ownership identifies who maintains and verifies each area. Each author can record completed contributions and their supporting evidence in the roster above.

| Owner | Assignment 2 area | Files and artifacts | Evidence to record |
|---|---|---|---|
| Binyam Abrha | Kaggle and dataset reproducibility | [Kaggle notebook](notebooks/Kaggle.ipynb), [ImageNet loader](experiments/imagenet_data.py), [benchmark settings](experiments/configs/imagenet_benchmark.json), [Kaggle benchmark runner](experiments/run_colab_benchmark.py), [reproduction entry point](publication/reproduce.py) | Kaggle version, dataset split, and an audit or smoke-run result. |
| Kibreab Chanyalew | PBIL, UMDA, and local search | [EDA loop](src/eda/base_eda.py), [PBIL](src/eda/pbil.py), [UMDA](src/eda/umda.py), [guided variants](src/eda/hybrids.py), [local search](src/eda/local_search.py), [benchmark method setup](experiments/run_final_benchmark.py) | Elite update, mutation, swap fallback, and evaluation-budget checks. |
| Natnael Yohanes | Structural masks and FLOPs repair | [Model layouts and pruning](src/problems/pruning.py), [masked fitness](src/problems/pruning_search.py), [pruning repair](src/problems/pruning_repair.py), [budget projection](src/eda/binary_budget.py), [pruning tests](tests/test_pruning.py) | ResNet-50 channel and DeiT-Small head/FFN dependency checks, physical pruning, and FLOPs feasibility. |
| Saron Yitbareck | Results, ablations, and statistics | [Archive collection](publication/collect.py), [merge script](publication/merge.py), [report generator](publication/report.py), [benchmark analysis](experiments/analyze_final_benchmark.py), [statistical routines](src/utils/stats.py), [results tables](results/tables/), [plots](results/plots/) | Merged counts, ablation cohorts, paired tests, and figures checked against Section 4. |
| Sisay Tadewos | L1 baseline and accuracy recovery | [L1 pruning](src/baselines/l1_pruner.py), [short-recovery protocol](experiments/final_pruning_protocol.py), [extended recovery runner](experiments/run_recovery_v2.py), [extended recovery configuration](experiments/configs/recovery_v2.json), [recovery records](results/extended/) | Deterministic L1 masks, matched one-epoch results, and extended PBIL recovery evidence. |

Each member should make their own change or commit a verification note through their GitHub account. In their own clone, they can check which identity Git will use:

```bash
git var GIT_AUTHOR_IDENT
```

Use a GitHub-verified email or the account's GitHub-provided noreply address for the author identity. The public contribution matrix needs a commit or artifact link rather than an email.
