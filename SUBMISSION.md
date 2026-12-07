# Assignment 2 rubric and repository evidence

This repository accompanies the Top-Journal Quality Paper Submission on Nature-Inspired Algorithms, Topic 12.

| Requirement | Evidence |
|---|---|
| Custom implementation and modular code | `src/eda/` implements PBIL, UMDA, and local swaps. `src/problems/` contains the structural masks, FLOPs model, and budget repair. `src/baselines/` contains L1-Pruning. |
| Dataset loader and reproducible execution | `experiments/imagenet_data.py`, the pinned data/checkpoint hashes in `results/manifests/`, and the [Kaggle notebook](notebooks/Kaggle.ipynb). |
| ImageNet-1k, ResNet-50, ViT, and L1 Top-1 benchmark | The [result coverage table](results/tables/coverage.csv) records two architectures, 30 search seeds per proposed method and comparator, 30 L1 recovery seeds, and three matched recovery seeds. |
| Convergence, boxplots, and paired analysis | [Plots](results/plots/), [main benchmark](results/tables/main_benchmark.csv) and [matched L1](results/tables/l1_matched.csv). |
| Optimality-gap reporting | [Empirical relative fitness gap](results/tables/observed_fitness_gaps.csv). The reference for each architecture is the best observed proxy fitness under the same cap. The gap is `100 * (reference - value) / reference`, reported for the mean and best score. This is an empirical reference gap. The true global optimum is unknown, and the cited studies use different objectives or recovery protocols. |
| Component ablations | [Ablation comparison](results/tables/ablations.csv) covers three variants over the original ten search seeds and three matched recovery seeds. |
| Group roster and contribution matrix | [CONTRIBUTIONS.md](CONTRIBUTIONS.md) lists the paper roster, Assignment 2 contributions, and supporting artifact links. |

The paper PDF, slide deck, and editable Overleaf link are separate submission items. Publish this repository to the group's assigned GitHub Classroom destination. Cite the actual release or commit in the paper's artifact availability section after publishing.
