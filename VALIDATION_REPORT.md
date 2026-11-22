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
