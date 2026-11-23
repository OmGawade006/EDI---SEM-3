# Data validation & cross-checking report — BEN-GE-8K retrieval

Date: 2026-11-22. All numbers below come from scripts run on the full local copy of the dataset
(`D:\edi-retrieval\data\ben-ge-8k`); detailed outputs are in `backend/artifacts/reports/`.

## 1. File-level validation (all 8,000 patches)
- Meta CSV: 8,000 unique S2 ids and 8,000 unique S1 ids, 0 null cells; original splits 6,400/800/800, every id present.
- All 8,000 patches inspected at file level (band shapes, dtypes, value ranges, label JSONs, footprint vs meta coordinates).
  **1 patch with an issue**: `S2A_MSIL2A_20170613T101031_12_84` (missing B03, known; S1-only).
- Footprint (label JSON / GeoTIFF) vs meta lat/lon: median 0.36 m, max 0.70 m → coordinates are trustworthy.
- S1 and S2 of each pair have identical footprints and identical labels.
- Report: `artifacts/reports/dataset_validation.{json,md}`.

## 2. Duplicates & hidden leakage (`artifacts/reports/duplicates.*`)
- Exact duplicate images: **0** (whole image and per band, S1 and S2). No NaN/constant/all-zero images.
- Constant single bands: S2 B09 in 114 patches, B01 in 49 (60 m bands upsampled from 20×20), S1 VV in 4 — minor.
- Repeated locations (same tile + row/col, different dates): 305 groups / 631 patches — **all inside one grouped_v1 split**
  (116 groups crossed splits in the original split).
- CROMA near-duplicates across splits (cosine ≥ 0.98) are almost all open-sea patches far apart (min 1.69 km, median
  49–430 km), pixel correlation ≈ 0 → look-alike water, not the same ground.
- **Conclusion: no hidden leakage in grouped_v1.** Residual: ~350 test patches lie 1.4–3 km from a train patch
  (spatial autocorrelation by design).
- Inspected: test patch `S2B_MSIL2A_20180522T093029_76_6` (labels: coniferous + mixed forest + transitional
  woodland; 61.2°N 30.6°E, near Lake Ladoga) is **open water in both sensors** — S2 NIR (B08) mean 45 vs train
  mean ~2,400, NDVI −0.18, NDWI +0.33 on 100 % of pixels; S1 VV −24.1 dB / VH −31.5 dB (calm water). The imagery is
  valid; the **labels are wrong** (source label noise). Kept unchanged in the dataset and documented here; it counts
  as a "semantic failure" in evaluation even when retrieval returns other water patches correctly.

## 3. Label mapping (BigEarthNet 43 → 19)
- Checked against TorchGeo's `label_converter` (which cites the official TU Berlin `label_indices.json`) and the
  ben-docs label page (10 kept, 22 merged into 9, 11 dropped).
- **One error found and fixed**: "Intertidal flats" was merged into "Coastal wetlands"; the official scheme drops it.
  17 patches changed (Coastal wetlands 131 → 114); all other classes unchanged; frontend class list was already correct.
- Catalog rebuilt, heads retrained (3 seeds), evaluation and index rebuilt (`croma_base_heads_v4`).
- **Confirmed against the official file** (TU Berlin `label_indices.json`, read in a browser on 2026-11-22):
  all 43 original classes, the 19 class names and their order, and the 11 dropped classes match `labels.py` exactly.

## 4. Split balance (`artifacts/reports/split_balance_and_sources.*`)
- grouped_v1 vs train, total-variation distance vs a random-reassignment null: labels 0.019 (p 0.97), climate zone
  0.047 (n.s.), season 0.031 (n.s.), region 0.048 (n.s.); S1–S2 time gap 0.042 (perm p 0.047, marginal, likely noise).
- No class differs significantly after Bonferroni. Small test classes (< 20): Coastal wetlands, Beaches/dunes/sands,
  Natural grassland → their per-class metrics are noisy.

## 5. WorldCover (all 8,000) and ERA5
- WorldCover vs S2: centre offset median **1,473 m** (min 1,412, max 1,767); **100 % in the NW quadrant**, an exact
  45° diagonal shift (≈ 106 WorldCover pixels west and north), mean overlap only 1.5 % of the patch.
  Systematic geotransform error, not correctable to 10 m → **quarantine confirmed**.
- ERA5: complete, plausible units (K, m/s, %), but values are at the pressure level of the scene (800–1000 hPa), not
  surface; 119 rows have RH > 100 %; S1 and S2 values are taken at different times (median |ΔT| ≈ 3 K).
  Coarse regional descriptor only (2,040 distinct temperatures for 8,000 patches) → stays "unvalidated / informational".

## 6. Retrieval results — per class, significance, failures (`artifacts/reports/results_analysis.*`)
- Paired bootstrap (1,000 resamples): alignment heads vs frozen CROMA, cross-modal pair R@10 +0.94 (p < 0.002).
  Semantic verification adds +0.07–0.09 strict mAP@10 (p < 0.002) and leaves pair R@10 unchanged.
- **Honest negative**: for same-modal retrieval, heads alone are slightly *worse* than frozen CROMA
  (strict mAP@10 −0.02, p < 0.002); only with verification do they beat it (+0.06).
- Best classes (strict P@10): Marine waters, coniferous/mixed forest. Worst: Permanent crops, Agro-forestry,
  Industrial, Urban fabric.
- Failures: 47–53 % of the worst cross-modal queries are open-sea patches (2.4–2.6× enriched): the true pair is lost
  among look-alike water, while the top result is still sea (label-correct). Season and S1–S2 time gap do not drive
  failures. Previews of the 15 worst cases: `artifacts/reports/failures/`.

## 7. Fine-tuning run (Kaggle, BigEarthNet v2 / reBEN)
- 130,000 pairs (120k train / 10k val) streamed from Zenodo; 23,312 reBEN patches excluded (BEN-GE-8K ids + all
  patches within 1.3 km of BEN-GE-8K val/test). 8 epochs, 2 h 47 min of training, ~100 samples/s.
- **Bug found**: the script chose its "best" epoch by raw-encoder cross-modal recall, which is chance-level (≈ 0.001–0.002)
  because raw CROMA embeddings are not aligned across sensors; it exported epoch 1. The heads' recall rose
  0.079 → 0.325 (10k gallery) by epoch 8. Fixed for future runs (selection by head recall); the epoch-8 weights were
  exported locally from `ckpt_last.pt` (`models/croma_reben_ft/croma_base_reben_ft_ep8.pt`).
- **Frozen vs fine-tuned on the BEN-GE-8K test split** (800 pairs, alignment heads retrained per encoder, 3 seeds,
  config C, 95 % bootstrap CIs):

  | metric | frozen | fine-tuned | frozen + fine-tuned (concatenated) |
  |---|---|---|---|
  | S1→S2 exact-pair R@10 | **0.956** [0.941, 0.970] | 0.850 [0.828, 0.874] | 0.950 [0.935, 0.965] |
  | S1→S2 exact-pair R@1 | **0.724** | 0.419 | 0.659 |
  | S1→S2 strict P@10 | 0.525 | 0.589 | **0.588** |
  | S2→S1 strict P@10 | 0.542 | 0.599 | **0.607** |
  | S1→S2 strict mAP@10 | 0.450 | 0.517 | **0.522** |
  | S1→S1 strict P@10 | 0.461 | 0.525 | **0.526** |

  Fine-tuning on reBEN (with the multi-label objective) significantly improves land-cover (semantic) retrieval but
  significantly hurts exact-location matching. Concatenating both encoders' embeddings keeps the frozen model's
  exact-pair R@10 and the fine-tuned model's semantic precision → adopted as the live model (index `croma_concat_v1`,
  eval `croma_concat_frozen_ft_v1`). Exact-pair R@1 is the one metric where frozen alone is still best.

## 8. Second benchmark: BigEarthNet v2 (reBEN) official test split
Report: `backend/artifacts/eval/reben_test_croma_concat_frozen_ft_heads_s0_20261122T045054/report.{md,json}`;
embeddings from Kaggle kernel `edi-reben-test-embed` (`data/reben_test/run_info.json`).

- **Set-up**: 20,000 patches (seed 42) from the 119,825-patch reBEN test split after removing 20,565 patches
  matched by the BEN-GE leakage guard (85,131 ids, sha `2961ece0…`); 10 countries (Finland 7,352, Serbia 3,178,
  Portugal 2,976, …). Gallery = all 20,000 (25× the BEN-GE test gallery). 0 bad files, 0 non-finite embeddings;
  fine-tuned weights on Kaggle verified identical to the local epoch-8 model (parameter checksum `5d388b1d…`).
- **Nothing tuned on reBEN**: alignment heads (seed 0 per model) and verification weights (frozen 1.0, fine-tuned
  0.75, combined 1.5) all come from BEN-GE-8K train/val.
- **Results, config C** (95 % bootstrap CIs; strict = label Jaccard ≥ 0.5, chance 0.109):

  | metric | frozen | fine-tuned | combined (live) |
  |---|---|---|---|
  | S1→S2 exact-pair R@10 | **0.602** [0.595, 0.608] | 0.304 [0.298, 0.311] | 0.535 [0.529, 0.543] |
  | S1→S2 exact-pair R@1 | **0.307** | 0.078 | 0.244 |
  | S2→S1 exact-pair R@10 | **0.604** | 0.312 | 0.558 |
  | S1→S2 strict P@10 | 0.659 | **0.718** | 0.713 |
  | S2→S1 strict P@10 | 0.676 | **0.749** | 0.746 |
  | S1→S2 strict mAP@10 | 0.584 | **0.657** | 0.653 |
  | S1→S1 strict P@10 | 0.638 | **0.707** | 0.699 |
  | S2→S2 strict P@10 | 0.674 | **0.757** | 0.743 |

- **Heads only (B) vs heads + verification (C)**, S1→S2, 20k gallery (chance pair R@10 0.05 %):

  | S1→S2 | frozen B | frozen C | fine-tuned B | fine-tuned C | combined B | combined C |
  |---|---|---|---|---|---|---|
  | exact-pair R@1 | **0.388** | 0.307 | 0.107 | 0.078 | 0.385 | 0.244 |
  | exact-pair R@10 | 0.671 | 0.602 | 0.379 | 0.304 | **0.691** | 0.535 |
  | strict P@10 | 0.603 | 0.659 | 0.630 | **0.718** | 0.638 | 0.713 |
  | strict mAP@10 | 0.506 | 0.584 | 0.523 | **0.657** | 0.541 | 0.653 |

- **What transfers**: same ranking as on BEN-GE-8K. Fine-tuning helps land-cover retrieval (+0.06–0.08 strict P@10,
  CIs disjoint) and hurts exact-location matching (pair R@10 halves). Heads remain essential: without them
  cross-modal pair R@10 is ≈ 0.001 for every encoder. All models are 6–7× above the strict chance level.
- **What does not transfer — correction to §7**: on the 800-patch BEN-GE gallery the combined model "kept" frozen's
  exact-pair R@10 (0.950 vs 0.956). On a 20,000-patch gallery the gap is real: 0.535 vs 0.602 (CIs disjoint). The
  combined model keeps ≈ 99 % of the fine-tuned semantic precision, but not all of frozen's pair recall.
- **Verification trades pair recall for semantics on large galleries**: B → C changes S1→S2 pair R@10 from 0.671 to
  0.602 (frozen), 0.379 to 0.304 (fine-tuned) and 0.691 to 0.535 (combined), while strict P@10 rises by
  0.06–0.09. Without verification (config B) the combined model has the best pair R@10 of all (0.691
  [0.685, 0.698]). On BEN-GE the verification weight cost no pair recall; it was tuned on an 800-patch val gallery,
  and weight 1.5 is too strong at this scale.
- **Caveats**: the fine-tuned encoder was trained on reBEN *train* (same archive, different patches), so its
  semantic gain is partly in-domain; heads are a single seed; config C uses candidate ground-truth labels
  (optimistic, as on BEN-GE); "any shared label" precision is near ceiling (0.97–0.99 vs chance 0.55) and is not
  informative here; recall@10 is tiny by construction (thousands of relevant items per query). The cloud/shadow
  and seasonal-snow slices are **empty**: the reBEN test split contains no flagged patches. Rare classes are noisy
  (Beaches n = 7, Coastal wetlands n = 15).
- **Multi-seed check** (`eval/reben_test_ms3_{frozen,ft,concat}`, 3 head seeds, same weights): the single-seed numbers
  hold. S1→S2 pair R@10, B / C: frozen 0.674 ± 0.003 / 0.620 ± 0.018, fine-tuned 0.376 ± 0.014 / 0.301 ± 0.007,
  combined 0.690 ± 0.005 / 0.549 ± 0.015. Pair R@1, B / C: frozen 0.385 / 0.318, combined 0.382 / 0.251.

## 9. Follow-up experiments (2026-11-22)
All on BEN-GE-8K grouped_v1 unless stated. Nothing below was tuned on a test split.

### 9.1 Verification weight re-tuned on a larger gallery
`eval/verifier_gallery_<run>/` (`scripts/tune_verifier_gallery.py`). Queries: 800 VAL patches; gallery: 7,200 VAL+TRAIN
patches (9× the old 800-patch gallery; TEST excluded). Balanced objective (½ strict mAP@10 + ½ cross-modal pair R@10).

| model | old weight (800 gallery) | new weight (7,200 gallery) |
|---|---|---|
| frozen | 1.0 | **0.5** |
| fine-tuned | 0.75 | **0.5** |
| combined (live) | 1.5 | **0.75** |

Combined model on the 7,200 gallery: weight 1.5 → pair R@10 0.732, strict mAP@10 0.524; weight 0.75 → pair R@10
0.799, strict mAP@10 0.492. A gallery-size-aware weight recovers most of the lost pair recall for a small semantic
cost, which confirms the §8 diagnosis. Confidence models were refit on the same gallery (`confidence.json`).

**Confirmed on the 20k reBEN gallery** (`eval/reben_test_retuned_w`, seed-0 heads, config C, weights from BEN-GE only):

| S1→S2, reBEN 20k | frozen 1.0 → 0.5 | fine-tuned 0.75 → 0.5 | combined 1.5 → 0.75 |
|---|---|---|---|
| exact-pair R@1 | 0.307 → 0.356 | 0.078 → 0.087 | 0.244 → **0.315** |
| exact-pair R@10 | 0.602 → 0.651 | 0.304 → 0.331 | 0.535 → **0.624** |
| strict P@10 | 0.659 → 0.645 | 0.718 → 0.712 | 0.713 → 0.702 |
| strict mAP@10 | 0.584 → 0.564 | 0.657 → 0.645 | 0.653 → 0.633 |

For the combined model, the new weight recovers 0.09 pair R@10 and 0.07 R@1 for a loss of 0.011 strict P@10, and the
gap to frozen narrows (0.624 vs 0.651).
**Applied to the live index on 2026-11-23**: index `croma_concat_v2` (same heads and embeddings as `croma_concat_v1`,
weight 0.75, confidence model refit on the 7,200 gallery), built with
`build_index.py --run-id croma_concat_frozen_ft_heads_s0_20261122T045054 --version croma_concat_v2 --eval-id verifier_gallery_croma_concat_frozen_ft_heads_s0_20261122T045054`.
`croma_concat_v1` is kept; to roll back, set `artifacts/index/active.json` to `{"version": "croma_concat_v1"}`.

### 9.2 Verification with predicted labels (config C′)
`scripts/evaluate.py --verify-labels predicted`; evals `*_predlabels_v1`, 3 seeds. Config C uses each candidate's
catalogue (ground-truth) labels, which is optimistic for an image uploaded without labels. C′ uses the label head's
predictions for the candidate instead. Combined model, S1→S2:

| | B (no verification) | C (catalogue labels) | C′ (predicted labels) |
|---|---|---|---|
| strict mAP@10 | 0.415 | 0.509 | 0.434 |
| exact-pair R@10 | 0.971 | 0.948 | 0.968 |

About three quarters of the verification gain disappears when candidate labels are predicted. The headline C numbers
are therefore an upper bound for unlabeled galleries; C′ is the realistic figure for uploaded imagery.

### 9.3 Score fusion of frozen and fine-tuned heads
`eval/fusion_frozen_ft_heads_v1` (`scripts/tune_fusion.py`): similarity = α·cos(frozen heads) + (1−α)·cos(fine-tuned
heads). α and the weight were tuned jointly on VAL (objective ½ strict mAP@10 + ¼ pair R@1 + ¼ pair R@10).
Selected α = 0.5, weight 0.75. TEST, config C, 3 seeds, seed-0 CIs:

| S1→S2 | frozen | combined (live, w 1.5) | combined re-tuned for R@1 (w 1.0) | **fusion α 0.5** |
|---|---|---|---|---|
| exact-pair R@1 | 0.724 | 0.659 | 0.713 | **0.731** [0.700, 0.760] |
| exact-pair R@10 | 0.956 | 0.950 | 0.965 | 0.960 |
| strict P@10 | 0.525 | 0.588 | 0.572 | 0.583 |
| strict mAP@10 | 0.450 | 0.522 | 0.503 | 0.514 |

Fusion matches frozen exact-pair recall (R@1 and R@10) while keeping ≈ 99 % of the combined model's semantic
precision: the best overall trade-off on BEN-GE. It has not yet been tested on the 20k reBEN gallery.

### 9.4 Per-class analysis v4 (`reports/results_analysis_v4/`)
Recomputed metrics match the stored reports exactly. Fine-tuned and combined beat frozen on strict metrics in every
mode (paired bootstrap p = 0.002); combined vs fine-tuned is mostly not significant. On pair R@10 fine-tuned loses
0.106 to frozen and combined ties frozen. Largest fine-tuning gains: Agro-forestry (+0.13 strict P@10 S1→S2), Permanent
crops (+0.10), Broad-leaved forest and Pastures (+0.07–0.08). Coastal wetlands stays near zero (n = 10).
Fine-tuning hurts pair recall most for Marine waters (S1→S2 pair R@10 0.836 → 0.618), Agro-forestry (1.000 → 0.833)
and Moors/heathland (0.947 → 0.787); the combined model restores all three (0.882, 0.979, 0.960).

### 9.5 Latency (`reports/latency_v1.md`; i3 laptop, 4 logical cores, CPU only, n = 30)
| stage | median (4 threads) | P90 |
|---|---|---|
| encode S1 upload (both encoders + heads) | 617 ms | 896 ms |
| encode S2 upload | 989 ms | 1,203 ms |
| search, 8k gallery | 2.4 ms | 2.9 ms |
| dataset-patch query (cached embedding) | 3.6 ms | 4.0 ms |

Model load is 10.9 s once. Two threads are as fast as four for S1 (582 ms). The encoder is > 99 % of upload latency.

### 9.6 Upload path (`upload_eval/upload_eval_n200_s0/`, 200 TEST patches written as GeoTIFFs)
- Uploaded embeddings equal the index embeddings (cosine 1.0000): the upload pipeline is consistent with indexing.
- Exact counterpart against the full 8k gallery (raw cosine): S1 R@1 0.535, R@10 0.860; S2 R@1 0.565, R@10 0.845.
- Robustness (n = 50): a 4-pixel shift, 0.5 dB S1 noise or a 10 % S2 gain drop R@10 by 0.04–0.14 (CIs overlap). Any
  perturbation correctly defeats the exact-duplicate detector.
- With verification on (weight 1.5), R@10 falls by 0.02–0.08, consistent with 9.1.

### 9.7 Provenance and citation checks
- **Clip fix in the epoch-8 run** (`kaggle/PROVENANCE_ep8.md`): the pulled kernel source contains the S1 clipping fix,
  so the epoch-8 weights very likely used it. Not proven by a hash of the run's code.
- **Citations** (`docs/CITATIONS_CHECK.md`):
  - reBEN is IGARSS **2025**, not 2024.
  - BEN-GE-8K: Zenodo 10.5281/zenodo.8121208, CC-BY-4.0.
  - Copernicus attribution is required: "Contains modified Copernicus Sentinel data [year]".
- **Inconsistency**: SPEC says Integrated Gradients is the default explanation method, while README and the
  ExplainPanel use Grad×Input. Resolved by 9.9: Grad×Input is a defensible fast default; SPEC should be aligned.

### 9.8 LoRA fine-tune (Kaggle run v2)
Kernel `edi-croma-reben-finetune-v2`: LoRA rank 16 (alpha 32) on all attention/FFN linears, otherwise the same data
(120k/10k reBEN, same 23,312-id leakage guard) and objective as §7. Best epoch 8 was chosen by head recall (fixed rule).
reBEN val head R@10 was 0.616 (10k gallery). Weights `models/croma_reben_lora_v2/` (sha256 `d110a111…`, matches the
sidecar), features extracted with the reBEN stats, heads trained for 3 seeds (BEN-GE val R@10 0.945–0.952).
Eval `croma_reben_lora_v2_heads_v1`, TEST, config C, seed-0 CIs:

| S1→S2 | frozen | full fine-tune | **LoRA r16** | combined (live) | fusion |
|---|---|---|---|---|---|
| exact-pair R@1 | **0.724** | 0.419 | 0.585 [0.552, 0.618] | 0.659 | **0.731** |
| exact-pair R@10 | 0.956 | 0.850 | 0.930 [0.911, 0.948] | 0.950 | 0.960 |
| strict P@10 | 0.525 | **0.589** | 0.554 [0.532, 0.575] | **0.588** | 0.583 |
| strict mAP@10 | 0.450 | 0.517 | 0.477 | **0.522** | 0.514 |

LoRA protects exact-location matching much better than full fine-tuning (R@10 +0.08, R@1 +0.17), but it also gains
only about half the semantic improvement (strict P@10 +0.03 over frozen instead of +0.06). It is a middle point on the same
trade-off curve and is dominated by score fusion of frozen and fully fine-tuned heads. Its large-gallery weight is 0.25.
Not adopted.

### 9.9 Explanation faithfulness, larger sample (`eval/explanations_v2/`)
90 pairs from 60 TEST queries, candidate side, live model, 1,000 cluster-bootstrap resamples. Method minus random:

| method | deletion (lower better) | insertion (higher better) |
|---|---|---|
| Grad×Input | +0.023 [+0.004, +0.044] (worse) | **+0.078** [+0.058, +0.100] |
| Integrated Gradients | **−0.103** [−0.121, −0.082] | +0.010 [−0.007, +0.026] (n.s.) |
| Occlusion, 10 px | +0.023 [−0.017, +0.063] (n.s.) | **+0.091** [+0.056, +0.131] |

No method beats random on both curves. The v1 finding that IG wins both (33 pairs) did not replicate. The console label
"Most faithful (tested)" for IG should become "Best on deletion".
