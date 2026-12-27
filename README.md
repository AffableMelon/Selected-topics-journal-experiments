# Saliency-Guided Population-Based Incremental Learning for Structural Pruning Under a Hard FLOPs Budget

Research code, reproducibility scripts, and experimental logs for *Saliency-Guided Population-Based Incremental Learning for Structural Pruning Under a Hard FLOPs Budget*. See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for author contributions and artifact links.

The repository contains the custom binary PBIL and UMDA implementations, Second-Order Fisher/Taylor saliency initialization, Fractional 0--1 Knapsack FLOPs projection with a hard layer-collapse barrier, ResNet-50 and DeiT-Small structural operators, dataset loaders, Kaggle notebooks, and archived per-seed experimental logs and statistical tables for Study~1 (ImageNet-1k) and Study~2 (CIFAR-100).

## Results and run counts

| Cohort | Per architecture | Evaluated outcome |
|---|---:|---|
| Guided PBIL-LS and guided UMDA-LS | 30 independent search seeds **per method**, 300 candidate evaluations per run | Proxy fitness and structural cost. Seeds 01–03 also have one-epoch recovered Top-1. |
| Three operator ablations | 10 paired search seeds **per variant** | Proxy fitness and structural cost. Seeds 01–03 also have one-epoch recovered Top-1. |
| L1-Pruning | One deterministic mask, 30 training seeds | Recovered Top-1. Compare methods on the three shared recovery seeds. |
| Selected PBIL headline masks | One mask per architecture, selected from the original seeds 01–10 | Two- and ten-epoch recovery of the same masks. |

All **54,000** stochastic candidate evaluations respected the FLOPs cap. The merged [coverage table](results/tables/coverage.csv) states the exact cohort sizes. The [per-run CSV](results/tables/all_runs.csv) combines the search, ablation, and L1 records in one file. Empty Top-1 fields identify search-only runs. The [raw records](results/logs/) keep each run's recorded identity so the reported numbers can be traced to its original configuration.

- [Main benchmark](results/tables/main_benchmark.csv) and [30-seed convergence SVG](results/plots/convergence_30seeds.svg)
- [Matched L1 Top-1](results/tables/l1_matched.csv), [30-seed L1 summary](results/tables/l1_summary.csv), and [recovery boxplots](results/plots/boxplots_top1_3_recovered_seeds.svg)
- [Ablation table](results/tables/ablations.csv) and [ablation SVG](results/plots/ablation_comparison.svg)
- [Two-epoch headline](results/tables/headline.csv), [ten-epoch recovery](results/tables/extended_recovery.csv), and [P4 frontier](results/plots/p4_frontier.svg)

The archive consolidates completed runs from multiple sessions while retaining original seeds, settings, stages, and runtime records. The archived implementation digests identify the source used for those runs. New runs record the digest of the current repository state. [Archive provenance](results/source_archives.json) lists the source ZIP checksums. Dataset and checkpoint hashes are in [the original manifest](results/manifests/stage1.json). ImageNet-1k and pretrained weights are obtained separately.

## Run in Kaggle

1. Upload [the Kaggle notebook](notebooks/Kaggle.ipynb) as a new notebook. Attach a ZIP of this repository as a Kaggle Dataset input. If the repository is publicly accessible and Internet is enabled, set `REPO_URL` to its GitHub clone URL instead.
2. Use the default `MODE = "audit"` to verify the included logs and download `paper_results.zip` with the raw logs and rebuilt tables and plots. This mode uses the recorded benchmark outputs and needs neither ImageNet nor a GPU.
3. To execute the models, attach the [ImageNet Object Localization Challenge](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data) data and choose a Tesla T4 or compatible CUDA runtime with at least 14 GiB per GPU. Enable Internet to fetch the original checkpoints, or attach `resnet50-0676ba61.pth` and `deit_small.safetensors` as a Kaggle Dataset input. The notebook checks SHA-256 before running. ImageNet competition access and terms apply.
4. Use `MODE = "smoke"` for a small GPU pipeline test. Use `MODE = "core"` for the main, ablation, and L1 experiments. The modes `main`, `ablation`, and `l1` allow individual cohorts to run in separate sessions. Set `ARCHITECTURES` to one model to split GPU work. All phases save under `runs/` and export completed run logs to `reproduced_results.zip`.
5. For a later session, attach your saved output and set `RESUME_FROM` to its `runs` directory or the parent containing it. Resume with the same absolute data and checkpoint paths. The original runner validates manifests and skips completed seeds. For recovery checkpoints, attach the saved `runs/` folder, which retains epoch state.
6. `MODE = "headline"` selects the best PBIL mask among search seeds 01–10 after those seed records are available in the current run and applies the two-epoch recipe. `MODE = "extended"` uses the archived paper masks, requires two GPUs, and recovers them using the ten-epoch recipe. The CLI can also use the newly reproduced headline masks.

## Local commands

Install the requirements in an isolated environment with a PyTorch build appropriate for your CUDA system. The paper used Kaggle Tesla T4 GPUs and PyTorch 2.11.0+cu130. The notebooks are configured for the recorded 45% FLOPs target and data split seed 1202.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m publication.report --output runs/paper-audit
```

GPU reproduction uses the same source modules as the archived benchmark:

```bash
python -m publication.reproduce core \
  --data-root /path/to/imagenet \
  --resnet-checkpoint /path/to/resnet50-0676ba61.pth \
  --deit-checkpoint /path/to/deit_small.safetensors \
  --output runs --max-minutes 600
```

Repeat the command using the same output directory to resume. Use `headline` and then `extended` in place of `core` to reproduce the longer recovery from freshly run Stage 1 outputs. Add `--archived-masks` to the `extended` command to start from the saved paper masks instead. GPU sessions can end before all cohorts finish.

```bash
python -m publication.collect --runs runs --output runs/merged
python -m publication.report --input runs/merged --output runs/merged
```

The report checks for the complete paper schedule. During an interrupted run, inspect the saved per-seed records and resume the missing cohorts before running the complete report. To assemble the original archives again, see `python -m publication.merge --help`.

## Source layout

| Location | Purpose |
|---|---|
| `src/eda/` | Custom optimizers and search operators |
| `src/problems/` | Model layouts, structural slicing, FLOPs accounting, budget repair, and masked fitness |
| `src/baselines/` | L1-Pruning baseline |
| `experiments/` | ImageNet loader, benchmark runner, external Torch-Pruning baseline notebooks (`experiments/notebooks/`), recovery, and configs |
| `publication/` | Unified entry point for reproducing, collecting, and auditing the ImageNet-1k experiments |
| `revision_experiments/` | Study 2 CIFAR-100 benchmark pipeline (Fisher/Taylor saliency, Knapsack projection, SOTA baselines, equal-budget ablations, DE/SA hybrids, $\times 8$ alignment latency, Wilcoxon/Holm stats) |
| `results/` | Merged ImageNet-1k logs, external Torch-Pruning (`GroupTaylor+DepGraph`) baseline logs (`results/external_imagenet/`), provenance, tables, and plots (`results/plots/`) |

## Study 2: Multi-Target Benchmark, Ablations, and Channel Alignment (`revision_experiments/`)

See [the Kaggle T4 runbook](revision_experiments/KAGGLE_RUNBOOK.md) for the multi-session CIFAR-100 experimental workflow:

- **Second-Order Taylor / Fisher Saliency & Hard Knapsack Projection:** [second_order_saliency.py](revision_experiments/second_order_saliency.py) computes coupled-bank $|g_j| + \frac{1}{2}\mathbb{E}[g_j^2]$ saliency; [binary_budget.py](src/eda/binary_budget.py) and [pruning_repair.py](src/problems/pruning_repair.py) apply fractional 0–1 Knapsack FLOPs projection with a hard layer-collapse barrier (`min_bank_counts`).
- **Experiment A (SOTA Baselines, 15 seeds):** Compares `sg_pbil_ls` against `random_pruning`, `fpgm`, `taylor_depgraph`, and `lamp` at 30%, 50%, and 70% FLOPs reduction on `resnet50` and `deit_small`.
- **Experiment B (Equal-Budget 4-Row Component Ablation, 15 seeds):** Evaluates uniform vs. Fisher-saliency init and two-sided soft FLOPs penalty vs. hard Knapsack repair under matched FLOPs caps at 50% reduction (raw logs archived in `revision_experiments/revision_results/stage2_exp_b/`).
- **Experiment C (Hybridization Ablation, 15 seeds):** Compares `PBIL_DE` (`DE/rand/1/bin`) and `PBIL_SA` (`SA`) in [hybrids.py](src/eda/hybrids.py) against `sg_pbil_ls` at 70% FLOPs reduction.
- **Hardware-Aligned Widths ($\times 8$) T4 Latency:** [channel_alignment_latency.py](revision_experiments/channel_alignment_latency.py) snaps surviving ResNet-50 channel counts to multiples of 8 under each FLOPs cap and benchmarks T4 inference latency against unaligned and dense models (`revision_experiments/revision_results/channel_alignment/`).
- **External ImageNet-1k Baseline (45% FLOPs):** Torch-Pruning 1.6.1 (`GroupTaylor+DepGraph`) notebooks for ResNet-50 and DeiT-Small under the matched 10-epoch recovery recipe are in `experiments/notebooks/`, with JSON/CSV evaluation records in `results/external_imagenet/`.
- **Statistical Reporting & Plots:** [stage3_aggregate_and_stats.py](revision_experiments/stage3_aggregate_and_stats.py) verifies SHA-256 manifests and exports Mean ± SD, paired Wilcoxon + Holm-Bonferroni $p$-values, and Win/Tie/Loss summaries (`revision_experiments/revision_results/stage3_v2/`), alongside the Study 2 frontier plot in [study2_frontier.png](results/plots/study2_frontier.png).

The optimizer is custom Python/NumPy code. PyTorch and timm provide the models and execution. SciPy is used for statistical reporting.

## Reproducibility and Archival Availability

All search operators, pruning problems, dataset loaders, Kaggle notebooks, SHA-256 manifests, and per-seed evaluation logs required to audit or reproduce the reported experiments are included in this repository (large `.pt`/`.pth`/`.safetensors` weights and raw dataset archives are omitted and referenced by SHA-256 digest). Cite this repository using its release tag and archival DOI once minted.
