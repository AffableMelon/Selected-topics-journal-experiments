# Verified Stage 1 Masks (`630 / 630` Complete)

This directory contains all verified, conflict-free Stage 1 mask-search outputs for the CIFAR-100 structural pruning revision benchmark (**Experiment A**, **Experiment B**, and **Experiment C**). Every `part*` folder preserves its original Kaggle `stage1_manifest.sha256` and `stage1_meta.json` untouched for cryptographic provenance.

## Archive & Folder Mapping

| Folder | Original Kaggle Archive | Architecture | Experiment Scope & Cells | Seed Range | Masks | Manifest Entries |
|---|---|---|---|---|---:|---:|
| `part1_r50/` | `stage1-r50-part1.zip` | `resnet50` | `resnet50_30` (Exp A: all 5 methods), `resnet50_50` (Exp A: all 5 methods; Exp B: `ablation_a_standard_pbil`, `ablation_b_pbil_hard_repair`, and `ablation_c_saliency_pbil_soft` seeds 1–4) | `1..15` (`ablation_c`: `1..4`) | **184** | 369 |
| `part2_r50/` | `s1-r50-part2.zip` | `resnet50` | `resnet50_50` (Exp B: `ablation_c_saliency_pbil_soft` seeds 5–15, `ablation_d_full_sg_pbil_ls`), `resnet50_70` (Exp A: all 5 methods; Exp C: `pbil_de`, `pbil_sa`) | `1..15` (`ablation_c`: `5..15`) | **131** | 263 |
| `part3_deit_ac/` | `dietsmall-taylor-and-remaining.zip` | `deit_small` | `deit_small_30` (Exp A: all 5 methods), `deit_small_50` (Exp A: all 5 methods), `deit_small_70` (Exp A: all 5 methods; Exp C: `pbil_de`, `pbil_sa`) | `1..15` | **255** | 511 |
| `part4_deit_b/` | `s1-search-mask.zip` | `deit_small` | `deit_small_50` (Exp B: all 4 ablation variants `ablation_a`–`ablation_d`) | `1..15` | **60** | 121 |
| **Total** | — | `resnet50` + `deit_small` | **Exp A (`450`) + Exp B (`120`) + Exp C (`60`)** | `1..15` | **630** | **1,264** |

> **Note:** `dietsmall-before-taylor-error.zip` (45 partial `deit_small_30` masks without a manifest) was removed because all 45 masks are already included identically inside `part3_deit_ac/`.

## Verification & Usage in Stage 2 / Stage 3

- All **4** `stage1_manifest.sha256` files (`1,264` entries) pass SHA-256 verification with **`0` mismatches**.
- Merging across all 4 folders yields **`630 / 630`** unique `(cell, method, seed)` masks with **`0` conflicts**.
- Pass all 4 subdirectories directly to `--stage1-dir` in `revision_experiments.stage2_recover_and_eval` and `--stage1-dirs` in `revision_experiments.stage3_aggregate_and_stats`:

```bash
--stage1-dir \
  /kaggle/input/revision-stage1-all/part1_r50 \
  /kaggle/input/revision-stage1-all/part2_r50 \
  /kaggle/input/revision-stage1-all/part3_deit_ac \
  /kaggle/input/revision-stage1-all/part4_deit_b
```
