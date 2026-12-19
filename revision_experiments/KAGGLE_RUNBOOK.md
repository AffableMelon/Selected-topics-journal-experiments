# Multi-Session Kaggle T4 Runbook (`revision_experiments`)

This runbook documents how to run the complete CIFAR-100 revision benchmark (**Experiment A**: 5 methods × 3 FLOPs targets × 2 architectures × 15 seeds; **Experiment B**: 4-row soft-penalty vs. hard-knapsack ablation × 2 architectures × 15 seeds using Second-Order Taylor/Fisher saliency, fractional 0–1 Knapsack FLOPs projection, and a hard layer-collapse barrier; **Experiment C**: PBIL + Binary DE `DE/rand/1/bin` and PBIL + Simulated Annealing `SA` at 70% FLOPs reduction × 2 architectures × 15 seeds) on **Kaggle NVIDIA T4 GPUs** using chained, SHA-256-verified Kaggle Datasets.

All commands run from the repository root and store outputs in isolated directories (`outputs/revision/`) without modifying any existing ImageNet-1k scripts or results.

---

## Quick Smoke Test (CPU or Single T4 GPU, ~1–2 minutes)

Verify the entire Stage 0 → Stage 1 → Stage 2 → Stage 3 pipeline end-to-end on 1 seed and 2 generations (`40` evaluations = `2 × 20`) before launching full runs:

```bash
# Stage 0: Dense baselines (synthetic data dry run; omit --synthetic-data on Kaggle with Internet/CIFAR-100)
python -m revision_experiments.stage0_prepare_dense \
  --output-dir outputs/revision/smoke_stage0 \
  --archs resnet50 \
  --device cpu \
  --smoke-test \
  --synthetic-data

# Stage 1: Search & mask generation (all Exp A + Exp B methods, 1 seed, 2 generations)
python -m revision_experiments.stage1_search_and_masks \
  --input-dir outputs/revision/smoke_stage0 \
  --output-dir outputs/revision/smoke_stage1 \
  --arch resnet50 \
  --target 0.50 \
  --method all \
  --seeds 1 \
  --device cpu \
  --smoke-test \
  --synthetic-data

# Stage 2: Physical pruning, KD recovery, and evaluation
python -m revision_experiments.stage2_recover_and_eval \
  --stage0-dir outputs/revision/smoke_stage0 \
  --stage1-dir outputs/revision/smoke_stage1 \
  --output-dir outputs/revision/smoke_stage2 \
  --arch resnet50 \
  --target 0.50 \
  --method all \
  --seeds 1 \
  --device cpu \
  --smoke-test \
  --synthetic-data

# Stage 3: Verify SHA-256 manifests, run Wilcoxon + Holm tests, export CSV/LaTeX
python -m revision_experiments.stage3_aggregate_and_stats \
  --stage0-dir outputs/revision/smoke_stage0 \
  --stage1-dirs outputs/revision/smoke_stage1 \
  --stage2-dirs outputs/revision/smoke_stage2 \
  --output-dir outputs/revision/smoke_stage3
```

---

## Multi-Session Kaggle T4 Workflow

### Session 1 — Stage 0: Prepare CIFAR-100 Splits & Dense Teachers (~1 hour on 1× T4)
Enable **GPU T4** and **Internet** (to download CIFAR-100 and ImageNet-1k pretrained weights; or mount local weights via `--resnet-checkpoint` / `--deit-checkpoint`):

```bash
python -m revision_experiments.stage0_prepare_dense \
  --data-root /kaggle/working/cifar100_data \
  --output-dir /kaggle/working/stage0 \
  --archs resnet50 deit_small \
  --device cuda
```

Verify `stage0_manifest.sha256` was written, then save `/kaggle/working/stage0` as Kaggle Dataset **`revision-stage0`** (e.g., via Kaggle Output → New Dataset).

---

### Session 2 — Stage 1: Mask Search & Baselines (~1.5–2 hours on 1× T4)
Attach Kaggle Dataset **`revision-stage0`** (mounted e.g. at `/kaggle/input/revision-stage0`).

You can run all of Stage 1 in a single T4 session, or split across parallel notebooks by `--arch` / `--seeds`:

```bash
# Full Stage 1 (ResNet-50 + DeiT-Small, Exp A at 30/50/70% + Exp B at 50%, seeds 1..15)
python -m revision_experiments.stage1_search_and_masks \
  --input-dir /kaggle/input/revision-stage0 \
  --data-root /kaggle/working/cifar100_data \
  --output-dir /kaggle/working/stage1 \
  --arch all \
  --target all \
  --method all \
  --seeds 1-15 \
  --device cuda \
  --max-minutes 480
```

**Optional parallel split (example):**
- Notebook 1A: `--arch resnet50 --seeds 1-15 --output-dir /kaggle/working/stage1_resnet50`
- Notebook 1B: `--arch deit_small --seeds 1-15 --output-dir /kaggle/working/stage1_deit`

If a session stops early at `--max-minutes`, re-run with the previous output copied into `/kaggle/working/stage1`: completed seeds whose JSON matches `stage1_manifest.sha256` are automatically skipped.

Save `/kaggle/working/stage1` as Kaggle Dataset **`revision-stage1`** (or `revision-stage1-resnet50` + `revision-stage1-deit`).

---

### Sessions 3..N — Stage 2: Physical Pruning, KD Recovery & T4 Evaluation
Attach **`revision-stage0`** and **`revision-stage1`** (one or multiple Stage 1 datasets!).

Each Stage 2 run takes ~3–4 minutes per seed on T4 (`540` total runs across Exp A + Exp B). Split comfortably across 4–6 Kaggle T4 sessions (or parallel notebooks) by `--arch` and `--seeds`:

```bash
# Example Session 3A: ResNet-50, Experiment A + B, seeds 1-5
python -m revision_experiments.stage2_recover_and_eval \
  --stage0-dir /kaggle/input/revision-stage0 \
  --stage1-dir /kaggle/input/revision-stage1 \
  --data-root /kaggle/working/cifar100_data \
  --output-dir /kaggle/working/stage2_r50_s1_5 \
  --arch resnet50 \
  --target all \
  --method all \
  --seeds 1-5 \
  --device cuda \
  --max-minutes 480

# Example Session 3B: ResNet-50, seeds 6-10
python -m revision_experiments.stage2_recover_and_eval \
  --stage0-dir /kaggle/input/revision-stage0 \
  --stage1-dir /kaggle/input/revision-stage1 \
  --data-root /kaggle/working/cifar100_data \
  --output-dir /kaggle/working/stage2_r50_s6_10 \
  --arch resnet50 \
  --target all \
  --method all \
  --seeds 6-10 \
  --device cuda \
  --max-minutes 480

# Example Session 3C: ResNet-50, seeds 11-15
python -m revision_experiments.stage2_recover_and_eval \
  --stage0-dir /kaggle/input/revision-stage0 \
  --stage1-dir /kaggle/input/revision-stage1 \
  --data-root /kaggle/working/cifar100_data \
  --output-dir /kaggle/working/stage2_r50_s11_15 \
  --arch resnet50 \
  --target all \
  --method all \
  --seeds 11-15 \
  --device cuda \
  --max-minutes 480
```

Repeat the same 3 seed shards (`1-5`, `6-10`, `11-15`) for `--arch deit_small`.
Each shard saves its own verified `stage2_manifest.sha256` and per-seed JSONs (`results/<cell>/<method>/seed_XX.json`). Save each shard output as a Kaggle Dataset (`revision-stage2-r50-s1-5`, etc.).

---

### Final Session — Stage 3: Verify All Manifests & Generate Statistical / LaTeX Tables (~10 seconds, CPU)
Attach `revision-stage0`, all `revision-stage1*` datasets, and all `revision-stage2*` datasets:

```bash
python -m revision_experiments.stage3_aggregate_and_stats \
  --stage0-dir /kaggle/input/revision-stage0 \
  --stage1-dirs /kaggle/input/revision-stage1 \
  --stage2-dirs \
    /kaggle/input/revision-stage2-r50-s1-5 \
    /kaggle/input/revision-stage2-r50-s6-10 \
    /kaggle/input/revision-stage2-r50-s11-15 \
    /kaggle/input/revision-stage2-deit-s1-5 \
    /kaggle/input/revision-stage2-deit-s6-10 \
    /kaggle/input/revision-stage2-deit-s11-15 \
  --expected-seeds 15 \
  --output-dir /kaggle/working/stage3_tables
```

### Generated Stage 3 Artifacts
- `per_seed_all.csv` — complete raw per-seed metrics (450 Exp A + 120 Exp B = 570 rows)
- `summary_exp_a.csv` & `summary_exp_a.tex` — Mean ± SD across 15 seeds + Holm-Bonferroni Wilcoxon $p$-values
- `summary_exp_b.csv` & `summary_exp_b.tex` — 4-row component ablation table including Budget Feasibility Rate (%) and Unconstrained Violation Rate (%)
- `summary_exp_c_hybrid.csv` & `summary_exp_c_hybrid.tex` — Hybridization ablation (`SG-PBIL-LS` vs. `PBIL + DE/rand/1/bin` vs. `PBIL + SA`) at $\ge 70\%$ FLOPs reduction with Wilcoxon + Holm $p$-values
- `win_tie_loss.csv` & `win_tie_loss.tex` — Win / Tie / Loss (`+/=/−`) summary across all `(Architecture × FLOPs Target)` cells
- `stats_report.json`, `summary_report.md`, and `stage3_manifest.sha256`
