# Cross-Modal Satellite Image Retrieval between Sentinel-1 SAR and Sentinel-2 Optical Imagery with Verified, Calibrated and Explained Results

EDI Sem 3, SY_D9, Group 09, VIT Pune. Guide: Prof. Rahul Rathod.

Provenance rule for this document: every number is copied from a file in this repository and the file is cited inline
(paths relative to `D:\edi-retrieval`). `backend/artifacts/eval/<id>/report.md` files are the only source of retrieval metrics
(SPEC section 7.2); the exceptions are the explanation faithfulness report (`backend/artifacts/eval/explanations_v1/report.md`), the NL-query report (`backend/artifacts/reports/nlq_eval.md`) and the reBEN benchmark report, each cited where used. Nothing here is estimated except where a sentence says "estimate" (the LLM cost per query in section 6.10, which is derived from a price table and is not a measurement). Last updated 2026-11-22.

Short names used for the evaluation reports (all under `backend/artifacts/eval/`):

| short name | report | what it evaluates |
|---|---|---|
| frozen | `croma_base_heads_ben19fix_v4/report.md` | frozen CROMA-base embeddings, heads trained on them |
| fine-tuned | `croma_reben_ft_ep8_heads_v1/report.md` | CROMA-base fine-tuned on reBEN (epoch 8), heads trained on its embeddings |
| combined (live) | `croma_concat_frozen_ft_v1/report.md` | per-encoder L2-normalised frozen and fine-tuned embeddings concatenated (1536-d), heads trained on those |

All three: split `grouped_v1:test`, 800 test patches, 1,000 bootstrap resamples (95% CI), same-location exclusion 1.3 km, headline
configuration C (heads plus semantic verification). Hardware line from the reports: "Intel64 Family 6 Model 142 Stepping 9,
GenuineIntel, 4 logical cores, 7.4 GB RAM, Windows 10, torch 2.15.0+cpu (CUDA not available)".

---

## 1. Problem

Sentinel-1 (C-band SAR, VV and VH backscatter) and Sentinel-2 (multispectral optical) observe the same ground in different physical
terms. SAR responds to structure, roughness and moisture and works through cloud; optical imagery records reflectance. An analyst who
holds one image, for example a SAR scene acquired under cloud, may want to find the same place or the same kind of landscape in the other
sensor. Keyword or metadata search cannot do this, and pixel similarity across the two sensors is meaningless. The task is therefore
**content-based cross-modal retrieval**: given a patch in one modality, rank patches of the other modality (or the same one) by
how well they depict the same ground or the same land cover.

A retrieval list alone is not enough for an operational user. The system should also say whether a match is semantically plausible, how
much to trust it, and what in the images supports it. This project builds that whole chain on a small, carefully audited dataset
and measures each stage.

## 2. Research question

> Can a pretrained radar-optical foundation encoder (CROMA), with small trained alignment heads, retrieve the matching optical patch for a
> SAR query (and vice versa) and semantically similar landscapes in all four modality pairs, and does semantic verification,
> calibrated confidence and explanation add measurable value on top of the similarity ranking?

Sub-questions that the evaluation answers:

1. How much do alignment heads add over frozen embeddings (ablation A to B)?
2. How much does semantic verification add (B to C)?
3. Does fine-tuning the encoder on a large external dataset (reBEN, with a leakage guard) help, and on which relevance definition?
4. Are the reported probabilities calibrated?
5. Are saliency explanations faithful? (§6.9: Integrated Gradients beats a random map on both deletion and insertion; the cheaper methods do not on both; n = 33 pairs, wide CIs)
6. Do the conclusions transfer to a second, larger benchmark? (§6.8: in direction yes; the combined model's pair-recall parity with frozen does not hold on a 20k gallery)
7. Can a natural-language description or an uploaded GeoTIFF be used as the query without changing the measured pipeline? (§6.10 and §6.11)

## 3. Dataset and audit findings

**Dataset.** BEN-GE-8K: 8,000 co-located Sentinel-1 / Sentinel-2 patches (120 x 120 px at 10 m, 1.2 km), each with BigEarthNet CORINE labels
(43 classes, mapped to the 19-class nomenclature), plus ERA5, WorldCover and DEM side products (SPEC section 1). The audit below was run on a
local copy of all 8,000 patches; the scripts and outputs are in `backend/scripts/validate_dataset.py`, `investigate_*.py` and
`backend/artifacts/reports/`. The consolidated narrative is `VALIDATION_REPORT.md`.

**File-level validity** (`VALIDATION_REPORT.md` section 1, `backend/artifacts/reports/dataset_validation.md`). 8,000 unique S2 ids and 8,000
unique S1 ids, 0 null cells. One patch with an issue: `S2A_MSIL2A_20170613T101031_12_84` lacks band B03 (S1-only, excluded from S2 use). Footprints
from label JSON/GeoTIFF agree with the metadata coordinates (median 0.36 m, max 0.70 m); S1 and S2 of each pair have identical footprints and labels.

**WorldCover misalignment** (`VALIDATION_REPORT.md` section 5, `backend/artifacts/reports/split_balance_and_sources.md`). The WorldCover rasters are
offset from the S2 patch centres by a median of 1,473 m (min 1,412, max 1,767), 100% in the NW quadrant, an exact 45 degree diagonal
shift (about 106 WorldCover pixels), with a mean overlap of 1.5% of the patch. This is a systematic geotransform error that cannot be corrected to
10 m. WorldCover is quarantined and never used as ground truth or verifier.

**DEM.** Excluded (misaligned; prior audit, `SPEC.md` section 1). **ERA5.** Complete and in plausible units, but taken at the pressure level of the scene (800 to
1000 hPa) rather than at the surface, 119 rows have relative humidity above 100%, and S1 and S2 values come from different times (median |dT| about 3 K).
It remains `unvalidated`, informational only (`VALIDATION_REPORT.md` section 5).

**Split leakage and the grouped split.** In the original split, 116 locations span splits and 214 of 800 test patches have a train patch
centre within 1.3 km (`SPEC.md` section 1; reproduced in `backend/artifacts/splits/grouped_v1/manifest.json`: "test_patches_with_train_patch_within_radius": 214, 737
cross-split pairs within the radius). We therefore build `grouped_v1`: patches within 1.3 km are linked transitively (union-find over a
spherical grid hash), and whole groups are assigned to train/val/test about 80/10/10 with seed 42. Result (`manifest.json`): 6,400 / 800 / 800 patches, 6,411 groups
(5,514 singletons, largest group 28), independent brute-force haversine check passed, minimum cross-split distance 1.426 km. 2,690 patches change split
relative to the original. Duplicate audit (`backend/artifacts/reports/duplicates.md`, summarised in `VALIDATION_REPORT.md` section 2): 0 exact duplicate images;
305 repeated-location groups (631 patches) all fall inside a single grouped split; CROMA near-duplicates across splits (cosine >= 0.98) are look-alike open sea far apart
(minimum 1.69 km). Residual: about 350 test patches lie 1.4 to 3 km from a train patch (spatial autocorrelation by design). Split balance
(`split_balance_and_sources.md`): total-variation distance of grouped_v1 vs train for labels 0.019 (p 0.97), climate zone 0.047, season 0.031, region 0.048, none
significant against a random-reassignment null.

**Label-mapping fix.** The 43 to 19 class mapping was first written from memory (`DECISIONS.md`, [backend-data] entry). Checked against TorchGeo's `label_converter` and
the ben-docs label page, one error was found: "Intertidal flats" had been merged into "Coastal wetlands"; the official scheme drops it. 17 patches changed (Coastal wetlands 131 to 114,
all other classes unchanged). Catalog, heads, evaluation (`croma_base_heads_ben19fix_v4`) and index were rebuilt. The mapping was then confirmed identical to the official
TU Berlin `label_indices.json` (43 entries, 19 names and order, 11 dropped classes). Sources: `VALIDATION_REPORT.md` section 3, `backend/artifacts/reports/label_mapping.md`, `DECISIONS.md`.

**Label-noise example.** Test patch `S2B_MSIL2A_20180522T093029_76_6` carries the labels coniferous forest, mixed forest and transitional woodland
(61.2 N, 30.6 E, near Lake Ladoga) but is open water in both sensors: S2 NIR (B08) mean 45 against a train mean of about 2,400, NDVI -0.18, NDWI +0.33 on 100% of
pixels; S1 VV -24.1 dB and VH -31.5 dB (calm water). The imagery is valid, the label is wrong (`VALIDATION_REPORT.md` section 2). The patch is kept
unchanged and counts as a semantic failure in the evaluation even when the retrieved neighbours are correctly water (it appears as failure #7 of the s1->s2 list and #5 of the s2->s1 list in
`backend/artifacts/reports/results_analysis.md`, with top-1 labels "Marine waters" and Jaccard 0.00).

### 3.1 Datasets and what each is used for

| dataset | size used | used for | never used for |
|---|---|---|---|
| SSL4EO-S12 | not touched by this project | pre-training of the CROMA encoders (per the CROMA paper, Fuller et al., 2023; this is a statement about the published weights `CROMA_base.pt`, not something re-measured here) | any training or evaluation in this repository |
| BigEarthNet v2.0 / reBEN train | 120,000 train pairs + 10,000 val pairs (`models/croma_reben_ft/croma_base_reben_ft_ep8.pt.json`: `n_train_used` 120000, `n_val_used` 10000) | fine-tuning one copy of the encoders (Kaggle T4, 8 epochs, last 4 blocks) | heads, tuning, evaluation |
| BEN-GE-8K `grouped_v1` train | 6,400 pairs (`backend/artifacts/splits/grouped_v1/manifest.json`) | training the alignment and label heads, per-band normalisation statistics for the frozen encoder | evaluation |
| BEN-GE-8K `grouped_v1` val | 800 pairs | verification weight, calibration model, early stopping | evaluation |
| BEN-GE-8K `grouped_v1` test | 800 pairs | headline evaluation (sections 6.1 to 6.7), NL-query precision (6.10) | any training or tuning |
| reBEN official test (guarded) | 20,000 seeded pairs | second benchmark (6.8) | any training or tuning |
| WorldCover, DEM, ERA5 | 8,000 each | nothing in retrieval (misaligned, excluded or unvalidated, section 3) | |

**What the model is trained on.** The encoders are pre-trained by the CROMA authors on SSL4EO-S12 (per the CROMA paper). One copy was then fine-tuned here on 120,000 BigEarthNet v2 (reBEN) train pairs, with 10,000 validation pairs, on a Kaggle T4 for 8 epochs with only the last 4 blocks of each encoder trainable. The alignment heads and the 19-class label head are trained on the 6,400-pair BEN-GE-8K grouped train split only; the verification weight, calibration and early stopping use the 800-pair val split; the model is evaluated on the 800-pair BEN-GE-8K test split and on 20,000 reBEN test pairs. These sets are kept separate by construction. BEN-GE-8K train/val/test are separated by the 1.3 km grouped split (minimum cross-split distance 1.426 km, `manifest.json`). reBEN fine-tuning data is separated from BEN-GE-8K val/test by a leakage guard that removed 23,312 reBEN patches (`models/croma_reben_ft/selection_stats.json`). The reBEN test benchmark is separated from all of BEN-GE-8K (including train) by a larger guard list of 85,131 ids that removed 20,565 patches from the 119,825-patch reBEN test pool (`backend/artifacts/eval/reben_test_croma_concat_frozen_ft_heads_s0_20261122T045054/report.md`). Residual leakage beyond 1.3 km (spatial autocorrelation) is not excluded (limitation 4).

## 4. Method

### 4.1 Encoders

CROMA-base (Fuller et al., Contrastive Radar-Optical Masked Autoencoders) provides a unimodal Sentinel-1 encoder (2 channels, VV and VH) and a
unimodal Sentinel-2 encoder (12 channels, order B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12), each producing a 768-d global-average-pooled embedding. The
model definition is vendored in `backend/app/models/croma.py` from `use_croma.py` of the official repository (MIT licence, copied to `backend/app/models/CROMA_LICENSE`;
only change: einops replaced by reshape/permute, tested equal; `DECISIONS.md` [ml-encoder]). Weights `CROMA_base.pt`: 777,563,846 bytes, sha256
`0238d814b53108f3574bf1ea240e38a0a6edd46173816d9a6962070561893b63` (`DECISIONS.md`). Input normalisation follows the CROMA convention (per channel mean plus/minus 2 std, clipped to [0,1]) with **fixed
train-split statistics** instead of per-batch statistics, so an embedding never depends on its batch (`DECISIONS.md`, [ml-encoder] deviation). S1 is clipped to
VV [-25, 0] and VH [-32.5, 0] dB; S2 20 m and 60 m bands are bilinearly upsampled to 120 x 120 (`SPEC.md` section 2, `DECISIONS.md` [verifier]).

Observation reported by the evaluation itself: raw frozen CROMA embeddings are not comparable across modalities. Ablation A (no heads) gives cross-modal pair recall@10
of 0.015 / 0.020 (frozen, `croma_base_heads_ben19fix_v4/report.md`) and 0.018 / 0.024 (combined, `croma_concat_frozen_ft_v1/report.md`), i.e. chance level on an 800-item gallery. The alignment heads
carry the cross-modal task.

**Fine-tuned encoder.** CROMA-base was fine-tuned on BigEarthNet v2.0 (reBEN, Zenodo record 10891137) on a Kaggle GPU: last 4 blocks of each encoder, final norms, GAP FFNs and
heads trainable (57M of 137M parameters), symmetric InfoNCE plus 0.5 x BCE, batch 96, AdamW (encoder lr 5e-5, heads 1e-3), 8 epochs, 120,000 train and 10,000 validation pairs
(`kaggle/README.md`; `models/croma_reben_ft/croma_base_reben_ft_ep8.pt.json`: `cfg`, `n_train_used` 120000, `n_val_used` 10000, step 10000). A **leakage guard** removes
23,312 reBEN patches (all 8,000 BEN-GE ids matched by v1 name, plus any patch within 1.3 km of a BEN-GE grouped_v1 val/test centre; `kaggle/README.md`, `models/croma_reben_ft/selection_stats.json`).
Training log (`models/croma_reben_ft/metrics.jsonl`, 10,000 validation pairs per epoch): the heads' mean cross-modal recall@10 rises from 0.0787 (epoch 1) to 0.3254 (epoch 8),
val label micro-F1 from 0.6072 to 0.7325, and raw GAP recall stays at chance (epoch 0: 0.0009, epoch 8: 0.0012). Elapsed time at epoch 8: 10,070 s (about 2 h 48 min), about 100 samples/s. Two process findings
are documented: (i) the script selected the "best" epoch by raw-GAP recall, which is chance level, so it exported epoch 1; the epoch-8 weights were exported locally from `ckpt_last.pt` and
selection now uses head recall (`DECISIONS.md` [orchestrator]; `VALIDATION_REPORT.md` section 7); (ii) the Kaggle script fed unclipped S1 while the backend cache holds clipped S1; this was fixed in the
script (`DECISIONS.md` [verifier]); the repository does not record whether the run that produced the epoch-8 weights used the fixed script (see Limitations). The fine-tuned encoder uses the reBEN normalisation statistics
(`models/croma_reben_ft/norm_stats_reben.json`), so its features are extracted with `--norm-stats`.

**Combined model (live).** Frozen and fine-tuned embeddings are each L2-normalised and concatenated (1536-d; `backend/artifacts/features/croma_concat_frozen_ft/meta.json`,
note: "per-encoder L2-normalised embeddings concatenated (frozen | fine-tuned)"). Fine-tuned feature extraction on the laptop CPU ran at 4.425 patches/s (S1) and 2.013 patches/s (S2) (same meta.json, `last_run_throughput`).

### 4.2 Alignment heads

Per modality an MLP head D -> 512 -> 256 (GELU, dropout 0.1) with L2-normalised output (`SPEC.md` 7.3). Loss: symmetric InfoNCE over S1/S2 pairs with learnable temperature (init 0.07) and
**false-negative masking** (in-batch pairs located within 1.3 km are not treated as negatives), plus 0.5 x multi-label BCE from a shared 19-class label head on the 256-d embedding. Training on the
grouped_v1 train split, early stopping on validation cross-modal recall@10, seeds 0, 1, 2 (`backend/scripts/train_heads.py`; hyper-parameters per run in `backend/artifacts/runs/<run_id>/config.json`).
The masking and loss are covered by an adversarial test against a manual implementation (`backend/tests/test_verify_adversarial.py`, `DECISIONS.md` [verifier]).

### 4.3 Semantic verification

The label head predicts 19-class probabilities for the query. A candidate in the top 50 by similarity is re-scored with `fused = similarity + w * soft-Jaccard(predicted query label probabilities, candidate ground-truth labels)`
(`DECISIONS.md` [ml-train-eval]; index manifest `backend/artifacts/index/croma_concat_v1/manifest.json`: `rerank_depth` 50, `verification_weight` 1.5). The weight is tuned **on VAL only** on a balanced objective
`0.5 * mean_4modes(val strict_map@10) + 0.5 * mean_cross_modes(val pair_recall@10)`. The balanced objective replaced a loose-mAP objective that drifted to w = 6 and cut test pair R@10 from 0.96 to 0.73 for a gain of about 0.01 (`DECISIONS.md` [ml-train-eval]).
Selected weights: frozen 1.0 (`croma_base_heads_ben19fix_v4/report.md`), fine-tuned 0.75 (`croma_reben_ft_ep8_heads_v1/report.md`), combined 1.5 (`croma_concat_frozen_ft_v1/report.md`).
Note that the verifier uses the candidate's catalogue labels; see Limitations for the consequence for the evaluation.

### 4.4 Calibrated confidence

A numpy logistic regression on [similarity, semantic, rank, margin] over the top 10 of VAL, pooled over the 4 modes, predicts "any shared label" relevance; two variants exist (with and without semantic score) because
verification is optional per request (`DECISIONS.md` [ml-train-eval]). Calibration is reported on TEST with ECE (15 bins) and a reliability table (section 6.6).

### 4.5 Template explanations and visual explanations

Text explanations are **deterministic templates** filled from evidence (similarity, shared labels, predicted labels, confidence), not an LLM (`SPEC.md` 7.5). Visual explanations (`backend/app/explainability/`): Grad x Input, Integrated Gradients (per-band mean-image baseline), occlusion (20 x 20 px), with a random map as faithfulness baseline, served by `POST /api/v1/explain` and an "Explain match" panel in the console (`SPEC.md` 7.8). The faithfulness protocol is deletion and insertion AUC
(Petsiuk et al., RISE), specified in `SPEC.md` 7.8 and run by `backend/scripts/eval_explanations.py`; results are in section 6.9. The faithfulness run used 32 midpoint steps for Integrated Gradients (`explanations_v1/report.md`, Protocol); the SPEC text says 16 and the independent check recorded a completeness error of 7.3% at 16 steps against 0.66% at 32 on one side of one pair (`DECISIONS.md` [verifier-explain]).

### 4.6 Orchestration and the role of the LLM ("agentic architecture")

The runtime pipeline is a **deterministic orchestrator**: `RetrievalEngine` runs fixed stages (validate, encode or cached-feature lookup, retrieve, verify, context filters, confidence, explain, rank) and returns each stage's status and milliseconds as a `trace` with every response (`SPEC.md` sections 3, 4 and 7.5; `backend/app/retrieval/engine.py`). No model decides which stage runs, and every score, label probability and confidence comes from the measured pipeline. The only LLM component in the product is the **natural-language planner** (section 6.10): it reads a text request and plans which existing tool call to make (label search or image search, with which class, season, modality and region filters), but it never produces a score, a label or a ranking, and its output is re-validated by the project's own schema before anything runs; without an API key the offline keyword parser does the same job. The Claude Sonnet coding agents used during development to write and check this code are not part of the product and are not present at run time. The repository records these reasons for keeping the retrieval path deterministic: the engine and `scripts/evaluate.py` share the same code for verification and ranking, so every number in section 6 is produced by exactly the code that serves the API (`DECISIONS.md` [ml-train-eval]); text explanations are templates so that they cannot assert anything not in the evidence (`SPEC.md` 7.5); and queries run from cached features in about a millisecond (section 6.7). No agentic (LLM-planned) retrieval variant was compared against the deterministic one, so the report makes no empirical claim that one is better, only that the deterministic path is reproducible and auditable.

## 5. Evaluation protocol

- **Gallery and queries**: grouped_v1 TEST split, 800 patches; patches flagged `missing_band_B03` are excluded from S2 use. Four modes: s1->s1, s1->s2, s2->s1, s2->s2. For every mode the query itself and all patches within 1.3 km are removed from the gallery
  (`SPEC.md` 7.4; reports show gallery 800 and "same-location exclusion 1.3 km"). Cross-modal exact-pair queries use only patches that have both modalities.
- **Relevance definitions** (three):
  1. **Exact pair (R1)**, cross-modal only: the co-located counterpart is the single relevant item. Metrics `pair_recall@{1,5,10}`, `pair_mrr`.
  2. **Any shared label (R2)**: relevant if the candidate shares at least one BigEarthNet-19 label with the query. Metrics `precision/recall/f1/map@{5,10,20}`, `ndcg@10` (gain = Jaccard of label sets). Chance level `base_rate`.
  3. **Strict (R3)**: relevant only if the label-set Jaccard similarity is >= 0.5 (`--strict-jaccard`). Metrics prefixed `strict_`. Chance level `strict_base_rate`.
- **Base rates (chance levels)** from the reports (`croma_concat_frozen_ft_v1/report.md`, strict-relevance table): `base_rate` is 0.499 to 0.500 and `strict_base_rate` is 0.074 to 0.076 in every mode. Any-shared-label precision is therefore saturated
  (a random gallery already gives about 0.50), which is why the strict definition is the headline semantic measure and why verification weights are not tuned on loose mAP.
- **Uncertainty**: 95% percentile bootstrap CIs over queries, 1,000 resamples (`--n-boot`); paired bootstrap for contrasts (`backend/artifacts/reports/results_analysis.md`, p resolution 0.0020); mean and std over 3 head-training seeds (0, 1, 2) in the "Seeds" section of each report.
  The headline tables are seed 0 (`..._heads_s0_...`), the seed section gives the 3-seed mean and std.
- **Ablation**: A frozen encoder embeddings (no heads); B plus trained alignment heads; C plus semantic verification (weight tuned on VAL). User context filters are not part of the scored ablations.
- **Latency**: CPU, stated hardware, 100 queries, direction s1->s2, gallery 800.
- **Internal checks**: metrics were checked against brute-force implementations and protocol leak-freedom tests (`backend/tests/test_verify_adversarial.py`), and the results analysis recomputes 18 stored values with max difference 0 (`results_analysis.md`, header).

## 6. Results (BEN-GE-8K, grouped_v1 test, 800 patches)

All cells are `value [95% CI low, high]` exactly as printed in the cited report.

### 6.1 Headline: frozen vs fine-tuned vs combined (configuration C)

Cross-modal exact-pair retrieval (sources: frozen `croma_base_heads_ben19fix_v4/report.md`, fine-tuned `croma_reben_ft_ep8_heads_v1/report.md`, combined `croma_concat_frozen_ft_v1/report.md`, "Per-mode metrics" tables):

| mode | metric | frozen | fine-tuned | combined (live) |
|---|---|---|---|---|
| s1->s2 | pair_recall@1 | 0.724 [0.694, 0.752] | 0.419 [0.385, 0.453] | 0.659 [0.626, 0.689] |
| s1->s2 | pair_recall@10 | 0.956 [0.941, 0.970] | 0.850 [0.828, 0.874] | 0.950 [0.935, 0.965] |
| s1->s2 | pair_mrr | 0.808 [0.786, 0.828] | 0.574 [0.548, 0.600] | 0.761 [0.736, 0.783] |
| s2->s1 | pair_recall@1 | 0.713 [0.681, 0.741] | 0.448 [0.412, 0.484] | 0.694 [0.664, 0.724] |
| s2->s1 | pair_recall@10 | 0.966 [0.953, 0.979] | 0.873 [0.850, 0.896] | 0.950 [0.935, 0.965] |
| s2->s1 | pair_mrr | 0.800 [0.777, 0.821] | 0.594 [0.567, 0.623] | 0.785 [0.762, 0.807] |

Strict semantic retrieval ("Strict relevance" tables; `strict_base_rate` 0.074 to 0.076):

| mode | metric | frozen | fine-tuned | combined (live) |
|---|---|---|---|---|
| s1->s1 | strict_precision@10 | 0.461 [0.438, 0.484] | 0.525 [0.501, 0.549] | 0.526 [0.502, 0.550] |
| s1->s1 | strict_map@10 | 0.368 [0.344, 0.391] | 0.435 [0.410, 0.461] | 0.442 [0.416, 0.469] |
| s1->s2 | strict_precision@10 | 0.525 [0.504, 0.546] | 0.589 [0.566, 0.612] | 0.588 [0.565, 0.610] |
| s1->s2 | strict_map@10 | 0.450 [0.428, 0.472] | 0.517 [0.493, 0.543] | 0.522 [0.498, 0.545] |
| s2->s1 | strict_precision@10 | 0.542 [0.523, 0.564] | 0.599 [0.577, 0.622] | 0.607 [0.585, 0.630] |
| s2->s1 | strict_map@10 | 0.471 [0.449, 0.493] | 0.527 [0.502, 0.551] | 0.541 [0.518, 0.564] |
| s2->s2 | strict_precision@10 | 0.482 [0.458, 0.506] | 0.556 [0.533, 0.580] | 0.557 [0.535, 0.582] |
| s2->s2 | strict_map@10 | 0.391 [0.365, 0.415] | 0.477 [0.452, 0.503] | 0.476 [0.451, 0.501] |

Reading: fine-tuning on reBEN raises strict semantic precision in every mode but lowers exact-pair recall (s1->s2 R@10 0.956 to 0.850, R@1 0.724 to 0.419), and the CIs do not overlap for R@1 and R@10. Concatenation keeps the frozen model's R@10 (0.950 vs 0.956, CIs overlap)
and the fine-tuned model's strict precision (0.588 vs 0.589 for s1->s2). Frozen alone is still best on exact-pair R@1 and MRR (`VALIDATION_REPORT.md` section 7). The concatenated model was adopted as live (`DECISIONS.md` [orchestrator]).

### 6.2 Full per-mode table of the live model (combined, configuration C)

Source: `backend/artifacts/eval/croma_concat_frozen_ft_v1/report.md`, "Per-mode metrics (headline config)".

| mode | queries (pair/sem) | gallery | pair_recall@1 | pair_recall@5 | pair_recall@10 | pair_mrr | precision@5 | precision@10 | precision@20 | recall@10 | f1@10 | map@10 | ndcg@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1->s1 (same_modal) | 0/800 | 800 | n/a | n/a | n/a | n/a | 0.937 [0.923, 0.951] | 0.935 [0.922, 0.948] | 0.924 [0.910, 0.937] | 0.029 [0.028, 0.031] | 0.056 [0.053, 0.058] | 0.916 [0.900, 0.931] | 0.607 [0.591, 0.622] |
| s1->s2 (cross_modal) | 800/800 | 800 | 0.659 [0.626, 0.689] | 0.892 [0.871, 0.914] | 0.950 [0.935, 0.965] | 0.761 [0.736, 0.783] | 0.955 [0.942, 0.966] | 0.947 [0.934, 0.958] | 0.933 [0.920, 0.945] | 0.029 [0.028, 0.031] | 0.056 [0.054, 0.059] | 0.934 [0.920, 0.947] | 0.697 [0.684, 0.710] |
| s2->s1 (cross_modal) | 800/800 | 800 | 0.694 [0.664, 0.724] | 0.902 [0.882, 0.922] | 0.950 [0.935, 0.965] | 0.785 [0.762, 0.807] | 0.966 [0.955, 0.975] | 0.960 [0.948, 0.969] | 0.945 [0.934, 0.956] | 0.030 [0.029, 0.031] | 0.057 [0.055, 0.060] | 0.950 [0.937, 0.962] | 0.716 [0.704, 0.729] |
| s2->s2 (same_modal) | 0/800 | 800 | n/a | n/a | n/a | n/a | 0.960 [0.947, 0.970] | 0.953 [0.941, 0.964] | 0.942 [0.928, 0.953] | 0.030 [0.028, 0.031] | 0.057 [0.055, 0.060] | 0.943 [0.929, 0.956] | 0.634 [0.620, 0.649] |

Recall@10 is small by construction (the gallery holds about 400 any-shared-label positives per query, so recall@10 is bounded by about 10/400). Any-shared-label precision is about 0.93 to 0.96 against a base rate of 0.499 to 0.500; read it together with the strict table below.

Strict relevance, live model (same report, "Strict relevance (headline config)"):

| mode | base_rate | strict_base_rate | strict_precision@10 | strict_recall@10 | strict_f1@10 | strict_map@10 |
|---|---|---|---|---|---|---|
| s1->s1 | 0.499 [0.486, 0.512] | 0.074 [0.071, 0.077] | 0.526 [0.502, 0.550] | 0.099 [0.092, 0.105] | 0.151 [0.144, 0.158] | 0.442 [0.416, 0.469] |
| s1->s2 | 0.500 [0.487, 0.513] | 0.076 [0.073, 0.078] | 0.588 [0.565, 0.610] | 0.116 [0.110, 0.122] | 0.176 [0.170, 0.182] | 0.522 [0.498, 0.545] |
| s2->s1 | 0.500 [0.487, 0.513] | 0.076 [0.073, 0.078] | 0.607 [0.585, 0.630] | 0.119 [0.114, 0.126] | 0.181 [0.175, 0.187] | 0.541 [0.518, 0.564] |
| s2->s2 | 0.499 [0.486, 0.512] | 0.074 [0.071, 0.077] | 0.557 [0.535, 0.582] | 0.105 [0.099, 0.111] | 0.161 [0.154, 0.167] | 0.476 [0.451, 0.501] |

Strict precision@10 is 7 to 8 times the strict base rate in every mode (0.526 / 0.074, 0.588 / 0.076, 0.607 / 0.076, 0.557 / 0.074; the ratio is computed here from the tabulated values).

Three-seed variability of the live model (same report, "Seeds (3)", mean and std over `..._heads_s0/s1/s2_20261122T045054`): s1->s2 pair_recall@10 0.9483 +/- 0.0014, s2->s1 0.9500 +/- 0.0025; pair_recall@1 0.6596 +/- 0.0051 and 0.6929 +/- 0.0163;
strict_precision@10 s1->s1 0.5134 +/- 0.0135, s1->s2 0.5774 +/- 0.0102, s2->s1 0.5937 +/- 0.0136, s2->s2 0.5455 +/- 0.0119; strict_map@10 0.4278 +/- 0.0165, 0.5090 +/- 0.0131, 0.5261 +/- 0.0153, 0.4623 +/- 0.0149 (same mode order).

### 6.3 Ablation A / B / C

Columns: cross-modal exact-pair recall@10 and MRR, any-shared-label precision@10 and mAP@10, strict precision@10 and strict mAP@10. Each cell is copied from the "Ablation" section of the cited report; `n/a` where undefined.

**Frozen encoder, `backend/artifacts/eval/croma_base_heads_ben19fix_v4/report.md`**

| config | mode | pair_recall@10 | pair_mrr | precision@10 | map@10 | strict_precision@10 | strict_map@10 |
|---|---|---|---|---|---|---|---|
| A | s1->s1 | n/a | n/a | 0.856 [0.841, 0.872] | 0.804 [0.785, 0.825] | 0.403 [0.382, 0.425] | 0.306 [0.285, 0.327] |
| A | s1->s2 | 0.015 [0.007, 0.024] | 0.008 [0.006, 0.010] | 0.452 [0.435, 0.470] | 0.314 [0.296, 0.331] | 0.069 [0.061, 0.076] | 0.032 [0.027, 0.037] |
| A | s2->s1 | 0.020 [0.010, 0.030] | 0.012 [0.008, 0.015] | 0.417 [0.401, 0.434] | 0.278 [0.261, 0.295] | 0.080 [0.071, 0.090] | 0.039 [0.032, 0.046] |
| A | s2->s2 | n/a | n/a | 0.888 [0.873, 0.901] | 0.848 [0.830, 0.865] | 0.423 [0.401, 0.445] | 0.325 [0.302, 0.347] |
| B | s1->s1 | n/a | n/a | 0.842 [0.827, 0.858] | 0.784 [0.765, 0.803] | 0.390 [0.367, 0.411] | 0.288 [0.267, 0.309] |
| B | s1->s2 | 0.959 [0.945, 0.973] | 0.849 [0.828, 0.869] | 0.868 [0.855, 0.881] | 0.830 [0.814, 0.846] | 0.454 [0.436, 0.472] | 0.378 [0.358, 0.395] |
| B | s2->s1 | 0.964 [0.951, 0.976] | 0.835 [0.814, 0.856] | 0.871 [0.857, 0.884] | 0.830 [0.814, 0.847] | 0.458 [0.440, 0.476] | 0.383 [0.365, 0.401] |
| B | s2->s2 | n/a | n/a | 0.865 [0.851, 0.880] | 0.818 [0.800, 0.835] | 0.404 [0.383, 0.426] | 0.302 [0.281, 0.323] |
| C | s1->s1 | n/a | n/a | 0.904 [0.890, 0.918] | 0.875 [0.858, 0.893] | 0.461 [0.438, 0.484] | 0.368 [0.344, 0.391] |
| C | s1->s2 | 0.956 [0.941, 0.970] | 0.808 [0.786, 0.828] | 0.925 [0.912, 0.937] | 0.905 [0.890, 0.919] | 0.525 [0.504, 0.546] | 0.450 [0.428, 0.472] |
| C | s2->s1 | 0.966 [0.953, 0.979] | 0.800 [0.777, 0.821] | 0.934 [0.921, 0.946] | 0.916 [0.901, 0.930] | 0.542 [0.523, 0.564] | 0.471 [0.449, 0.493] |
| C | s2->s2 | n/a | n/a | 0.926 [0.913, 0.939] | 0.904 [0.888, 0.919] | 0.482 [0.458, 0.506] | 0.391 [0.365, 0.415] |

**Combined (live), `backend/artifacts/eval/croma_concat_frozen_ft_v1/report.md`**

| config | mode | pair_recall@10 | pair_mrr | precision@10 | map@10 | strict_precision@10 | strict_map@10 |
|---|---|---|---|---|---|---|---|
| A | s1->s1 | n/a | n/a | 0.892 [0.878, 0.906] | 0.853 [0.835, 0.871] | 0.454 [0.432, 0.477] | 0.353 [0.330, 0.375] |
| A | s1->s2 | 0.018 [0.009, 0.026] | 0.010 [0.008, 0.012] | 0.531 [0.508, 0.551] | 0.402 [0.379, 0.423] | 0.085 [0.074, 0.094] | 0.043 [0.036, 0.050] |
| A | s2->s1 | 0.024 [0.015, 0.034] | 0.013 [0.009, 0.017] | 0.599 [0.580, 0.619] | 0.476 [0.456, 0.498] | 0.103 [0.092, 0.116] | 0.057 [0.048, 0.066] |
| A | s2->s2 | n/a | n/a | 0.919 [0.906, 0.931] | 0.890 [0.873, 0.906] | 0.485 [0.463, 0.506] | 0.385 [0.362, 0.407] |
| B | s1->s1 | n/a | n/a | 0.865 [0.851, 0.880] | 0.815 [0.798, 0.835] | 0.415 [0.393, 0.435] | 0.316 [0.293, 0.338] |
| B | s1->s2 | 0.971 [0.959, 0.983] | 0.848 [0.826, 0.868] | 0.892 [0.880, 0.905] | 0.859 [0.845, 0.875] | 0.487 [0.469, 0.507] | 0.412 [0.393, 0.432] |
| B | s2->s1 | 0.968 [0.954, 0.979] | 0.842 [0.821, 0.862] | 0.895 [0.883, 0.908] | 0.862 [0.848, 0.878] | 0.485 [0.466, 0.505] | 0.410 [0.390, 0.429] |
| B | s2->s2 | n/a | n/a | 0.896 [0.882, 0.910] | 0.861 [0.844, 0.878] | 0.435 [0.414, 0.458] | 0.341 [0.319, 0.364] |
| C | s1->s1 | n/a | n/a | 0.935 [0.922, 0.948] | 0.916 [0.900, 0.931] | 0.526 [0.502, 0.550] | 0.442 [0.416, 0.469] |
| C | s1->s2 | 0.950 [0.935, 0.965] | 0.761 [0.736, 0.783] | 0.947 [0.934, 0.958] | 0.934 [0.920, 0.947] | 0.588 [0.565, 0.610] | 0.522 [0.498, 0.545] |
| C | s2->s1 | 0.950 [0.935, 0.965] | 0.785 [0.762, 0.807] | 0.960 [0.948, 0.969] | 0.950 [0.937, 0.962] | 0.607 [0.585, 0.630] | 0.541 [0.518, 0.564] |
| C | s2->s2 | n/a | n/a | 0.953 [0.941, 0.964] | 0.943 [0.929, 0.956] | 0.557 [0.535, 0.582] | 0.476 [0.451, 0.501] |

The fine-tuned model's A/B/C tables are in `backend/artifacts/eval/croma_reben_ft_ep8_heads_v1/report.md` ("Ablation").

Reading. (1) Heads convert chance-level cross-modal retrieval into 0.959 / 0.964 pair R@10 (frozen A to B). (2) Verification (B to C) raises strict precision and mAP in every mode and leaves pair R@10 about unchanged for the frozen model (0.959 to 0.956, 0.964 to 0.966),
but lowers R@1 and MRR for the live model (s1->s2 MRR 0.848 to 0.761, R@10 0.971 to 0.950): the verification weight trades exact-pair rank for semantic precision, and the VAL weight table shows the trade-off (`croma_concat_frozen_ft_v1/report.md`, "Semantic verification weight":
at w = 0 val pair recall@10 0.9706 and val strict mAP@10 0.3449; selected w = 1.5 gives 0.9330 and 0.4628). (3) Same-modal retrieval with heads alone (B) is **worse** than the frozen embeddings (A), e.g. frozen s1->s1 strict_map@10 0.306 to 0.288 and s2->s2 0.325 to 0.302; only with verification (C) do the heads exceed A (0.368, 0.391).

### 6.4 Significance (paired bootstrap, 1,000 resamples)

Source: `backend/artifacts/reports/results_analysis.md`, section 2. This analysis was run on the earlier active setup (index `croma_base_heads_v3`, eval `croma_base_heads_balanced_v3`, verification weight 1.0, rerank depth 50), before the label-mapping fix, so its point values differ slightly from the v4 report above; the conclusions are the same.

| mode | metric | contrast | from | to | delta | 95% CI | p |
|---|---|---|---|---|---|---|---|
| s1->s2 | pair_recall@10 | B-A | 0.0150 | 0.9600 | +0.9450 | [+0.9287, +0.9600] | 0.0020 |
| s1->s2 | pair_recall@10 | C-B | 0.9600 | 0.9600 | +0.0000 | [-0.0088, +0.0075] | 1.0000 |
| s2->s1 | pair_recall@10 | B-A | 0.0200 | 0.9613 | +0.9413 | [+0.9237, +0.9587] | 0.0020 |
| s2->s1 | pair_recall@10 | C-B | 0.9613 | 0.9613 | +0.0000 | [-0.0100, +0.0088] | 1.0000 |
| s1->s2 | strict_map@10 | C-B | 0.3767 | 0.4478 | +0.0711 | [+0.0622, +0.0809] | 0.0020 |
| s2->s1 | strict_map@10 | C-B | 0.3839 | 0.4703 | +0.0864 | [+0.0775, +0.0955] | 0.0020 |
| s1->s1 | strict_map@10 | B-A | 0.3058 | 0.2888 | -0.0170 | [-0.0271, -0.0083] | 0.0020 |
| s1->s1 | strict_map@10 | C-B | 0.2888 | 0.3688 | +0.0800 | [+0.0717, +0.0888] | 0.0020 |
| s1->s1 | strict_map@10 | C-A | 0.3058 | 0.3688 | +0.0629 | [+0.0514, +0.0744] | 0.0020 |
| s2->s2 | strict_map@10 | B-A | 0.3240 | 0.3012 | -0.0228 | [-0.0333, -0.0129] | 0.0020 |
| s2->s2 | strict_map@10 | C-B | 0.3012 | 0.3901 | +0.0889 | [+0.0793, +0.0973] | 0.0020 |
| s2->s2 | strict_map@10 | C-A | 0.3240 | 0.3901 | +0.0661 | [+0.0535, +0.0776] | 0.0020 |

p is a two-sided bootstrap p with minimum resolution 0.0020. The full list (including loose mAP@10) is in the same file. Frozen vs fine-tuned vs combined was compared by the reports' confidence intervals (section 6.1); no paired bootstrap between those three models exists in the repository.

### 6.5 Per-class results

Source: `backend/artifacts/reports/results_analysis.md`, section 1 (config C, index `croma_base_heads_v3`; per-class numbers have not been regenerated for v4 or the live model). Strict P@10 for the cross-modal mode s1->s2 (strict base rate in the last column; "n" = number of queries with the class):

| class | n | strict P@10 | strict base | pair R@10 |
|---|---|---|---|---|
| Marine waters | 110 | 0.684 | 0.078 | 0.855 |
| Coniferous forest | 232 | 0.589 | 0.095 | 0.983 |
| Inland wetlands | 84 | 0.568 | 0.079 | 0.976 |
| Mixed forest | 228 | 0.555 | 0.094 | 0.978 |
| Transitional woodland, shrub | 249 | 0.553 | 0.085 | 0.956 |
| Arable land | 300 | 0.492 | 0.080 | 0.990 |
| Urban fabric | 155 | 0.424 | 0.060 | 1.000 |
| Industrial or commercial units | 40 | 0.383 | 0.036 | 1.000 |
| Agro-forestry areas | 48 | 0.354 | 0.043 | 1.000 |
| Permanent crops | 62 | 0.284 | 0.032 | 0.968 |
| Natural grassland and sparsely vegetated areas | 19 | 0.274 | 0.035 | 0.895 |
| Coastal wetlands | 11 | 0.136 | 0.011 | 0.909 |

(A subset of the 19 rows; all four modes and all classes are in the source file.) Best classes by strict P@10 are Marine waters and the coniferous and mixed forests; worst are Permanent crops, Agro-forestry, Industrial and Urban fabric (`VALIDATION_REPORT.md` section 6). Classes with fewer than 20 test patches (Coastal wetlands 11, Beaches/dunes/sands 19, Natural grassland 19) have noisy per-class metrics (`split_balance_and_sources.md`, `VALIDATION_REPORT.md` section 4).

### 6.6 Calibration

Source: "Confidence calibration" of each report (model `with_semantic`, n = 32,000 top-10 results over the 4 modes on TEST, 15 bins; the logistic regression is fitted on VAL).

| model | ECE | base rate | report |
|---|---|---|---|
| frozen | 0.0131 | 0.922 | `croma_base_heads_ben19fix_v4/report.md` |
| fine-tuned | 0.0159 | 0.940 | `croma_reben_ft_ep8_heads_v1/report.md` |
| combined (live) | 0.0163 | 0.949 | `croma_concat_frozen_ft_v1/report.md` |

Reliability table of the live model (`croma_concat_frozen_ft_v1/report.md`):

| bin | n | mean confidence | empirical accuracy |
|---|---|---|---|
| 0.13-0.20 | 1 | 0.195 | 0.000 |
| 0.20-0.27 | 7 | 0.240 | 0.143 |
| 0.27-0.33 | 40 | 0.304 | 0.375 |
| 0.33-0.40 | 97 | 0.368 | 0.485 |
| 0.40-0.47 | 131 | 0.436 | 0.489 |
| 0.47-0.53 | 189 | 0.502 | 0.545 |
| 0.53-0.60 | 323 | 0.569 | 0.684 |
| 0.60-0.67 | 516 | 0.635 | 0.680 |
| 0.67-0.73 | 700 | 0.702 | 0.746 |
| 0.73-0.80 | 1006 | 0.769 | 0.810 |
| 0.80-0.87 | 1876 | 0.837 | 0.880 |
| 0.87-0.93 | 4136 | 0.905 | 0.934 |
| 0.93-1.00 | 22978 | 0.981 | 0.988 |

Interpretation. The probability targets "any shared label" relevance, whose base rate is 0.949 among retrieved top-10 items, so ECE is dominated by the top bin (22,978 of 32,000 items). The model is mildly under-confident in the middle bins (for example 0.53-0.60: confidence 0.569, accuracy 0.684). The low bins hold few items (1 to 40). Calibration of the strict relevance is not reported.

### 6.7 Latency

Source: "Latency (CPU)" of `croma_concat_frozen_ft_v1/report.md`: 100 queries, direction s1->s2, gallery 800 test patches, backend faiss (index manifest `backend/artifacts/index/croma_concat_v1/manifest.json` also says `"backend": "faiss"`).

| stage | mean (ms) | p50 (ms) | p95 (ms) |
|---|---|---|---|
| search_only | 0.2528 | 0.2517 | 0.2924 |
| cached_feature_to_results | 1.4224 | 1.3720 | 1.7759 |
| with_encoder_forward | not measured | not measured | not measured |

The encoder forward pass is not part of the latency number above (reported null). It was measured separately in `backend/artifacts/reports/latency_v1.md` (`scripts/measure_latency.py`, n = 30 timed queries after 3 warm-up, batch 1, live model with both encoders, 8k gallery, idle laptop):

| stage (4 threads) | median (ms) | P90 (ms) |
|---|---|---|
| encode S1 upload (both encoders + heads) | 617 | 896 |
| encode S2 upload | 989 | 1,203 |
| search (8k gallery) | 2.4 | 2.9 |
| dataset-patch query, end to end (cached embedding) | 3.6 | 4.0 |

Model load takes 10.9 s once. With 2 threads S1 encoding is 582 ms and S2 1,057 ms. The encoder is over 99 % of upload latency. Live queries by patch id use cached features.

### 6.8 Second benchmark: reBEN official test split

Sources: `backend/artifacts/eval/reben_test_croma_concat_frozen_ft_heads_s0_20261122T045054/report.{md,json}` ("Side by side" and per-encoder sections), `VALIDATION_REPORT.md` section 8, embeddings from the Kaggle kernel `edi-reben-test-embed` (`kaggle/reben_test_embed.py`, `data/reben_test/run_info.json`), evaluation script `backend/scripts/evaluate_reben.py` (64 min on the laptop CPU, `DECISIONS.md` [reben-benchmark]).

**Selection and leakage guard.** The pool is the reBEN v2.0 official test split, 119,825 patches. The guard list `kaggle/benge_exclusion_all.json` holds all BEN-GE-8K ids including train (85,131 ids, sha256 prefix `2961ece028a6107e`) plus reconstructed positions; it removed 20,565 test patches, 0 patches were unlabelled. 20,000 of the remainder were drawn with seed 42 (`report.md` header: "requested 20000, seed 42"; `VALIDATION_REPORT.md` §8: 10 countries, Finland 7,352, Serbia 3,178, Portugal 2,976 and so on). 0 bad files and 0 non-finite embeddings; the fine-tuned weights rebuilt on Kaggle were verified identical to the local epoch-8 model by parameter checksum (`5d388b1d...`, VALIDATION_REPORT §8). The kernel refuses the narrower guard file `benge_exclusion.json` because it does not cover BEN-GE train (`DECISIONS.md` [ml-train-eval]). The gallery is the whole 20,000-patch subset (25 times the BEN-GE test gallery); same-modal exclusion radius 1.3 km. Heads (seed 0, one run per model) and verification weights (frozen 1.0, fine-tuned 0.75, combined 1.5) come from BEN-GE-8K train and val; nothing was tuned on reBEN. Chance levels from the report: `base_rate` 0.554 for any-shared-label, `strict_base_rate` 0.109, and 10/20,000 = 0.05 % for pair recall@10 (`VALIDATION_REPORT.md` §8).

**Side by side, configuration C (heads plus verification)**, value [95 % bootstrap CI] where the report prints one:

| metric | frozen | fine-tuned | combined (live) |
|---|---|---|---|
| S1→S2 exact-pair R@10 | **0.602** [0.595, 0.608] | 0.304 [0.298, 0.311] | 0.535 [0.529, 0.543] |
| S1→S2 exact-pair R@1 | **0.307** [0.300, 0.313] | 0.078 [0.074, 0.082] | 0.244 [0.238, 0.250] |
| S2→S1 exact-pair R@10 | **0.604** [0.597, 0.611] | 0.312 [0.306, 0.319] | 0.558 [0.552, 0.566] |
| S2→S1 exact-pair R@1 | **0.309** [0.303, 0.315] | 0.079 [0.075, 0.082] | 0.259 [0.253, 0.266] |
| S1→S2 strict P@10 | 0.659 [0.654, 0.663] | **0.718** [0.714, 0.723] | 0.713 |
| S2→S1 strict P@10 | 0.676 [0.671, 0.680] | **0.749** [0.744, 0.753] | 0.746 |
| S1→S2 strict mAP@10 | 0.584 [0.579, 0.589] | **0.657** [0.652, 0.663] | 0.653 |
| S1→S1 strict P@10 | 0.638 [0.634, 0.643] | **0.707** [0.702, 0.711] | 0.699 |
| S2→S2 strict P@10 | 0.674 [0.670, 0.678] | **0.757** [0.753, 0.762] | 0.743 |

(Combined strict values without a CI are copied from `VALIDATION_REPORT.md` §8, which quotes the same report; the combined section of `report.md` has the CIs.)

**Heads only (B) versus heads plus verification (C), S1→S2**, 20k gallery (`VALIDATION_REPORT.md` §8, from the same report):

| S1→S2 | frozen B | frozen C | fine-tuned B | fine-tuned C | combined B | combined C |
|---|---|---|---|---|---|---|
| exact-pair R@1 | **0.388** | 0.307 | 0.107 | 0.078 | 0.385 | 0.244 |
| exact-pair R@10 | 0.671 | 0.602 | 0.379 | 0.304 | **0.691** | 0.535 |
| strict P@10 | 0.603 | 0.659 | 0.630 | **0.718** | 0.638 | 0.713 |
| strict mAP@10 | 0.506 | 0.584 | 0.523 | **0.657** | 0.541 | 0.653 |

**Findings.**

- The BEN-GE conclusions transfer in direction. Fine-tuning improves land-cover retrieval (about +0.06 to +0.08 strict P@10, CIs disjoint) and hurts exact-location matching (pair R@10 about halves). The heads are essential: without them cross-modal pair R@10 is about 0.001 for every encoder (config A rows). All models are 6 to 7 times above the strict chance level of 0.109.
- Correction to section 6.1: on the 800-patch BEN-GE gallery the combined model matched frozen's pair R@10 (0.950 vs 0.956). On the 20,000-patch gallery the gap is real, 0.535 vs 0.602 with disjoint CIs. The combined model keeps about 99 % of the fine-tuned semantic precision (0.713 vs 0.718) but not all of frozen's pair recall.
- Verification trades pair recall for semantics at large gallery size: B to C lowers S1→S2 pair R@10 from 0.671 to 0.602 (frozen), 0.379 to 0.304 (fine-tuned) and 0.691 to 0.535 (combined) while strict P@10 rises by 0.06 to 0.09. Without verification the combined model has the best pair R@10 of all (0.691 [0.685, 0.698]). The weight was tuned on an 800-patch val gallery and 1.5 is too strong at this scale (see Future work).

**Multi-seed check** (`backend/artifacts/eval/reben_test_ms3_{frozen,ft,concat}`, 3 head seeds, same weights, configs B and C, cross-modal only). S1→S2 pair R@10, B / C, mean ± std: frozen 0.674 ± 0.003 / 0.620 ± 0.018, fine-tuned 0.376 ± 0.014 / 0.301 ± 0.007, combined 0.690 ± 0.005 / 0.549 ± 0.015. The seed-0 conclusions hold.

**Limitations of this benchmark.** Strict metrics are from head seed 0 only (pair recall has 3 seeds). The fine-tuned encoder was trained on reBEN train patches (same archive, different patches, plus residual spatial autocorrelation), so its semantic gain is partly in-domain. Config C uses candidate ground-truth labels (limitation 3). Any-shared-label precision is near ceiling (0.97 to 0.99 against chance 0.554) and uninformative here; recall@10 is tiny by construction. The cloud/shadow and seasonal-snow slices are **empty** (0 queries): the reBEN test metadata contains no flagged patches, so robustness to cloud and snow is not measured by this benchmark. Rare classes are noisy (Beaches, dunes and sands n = 7, Coastal wetlands n = 15; per-class table in `report.md`).

### 6.9 Visual explanation faithfulness

Source: `backend/artifacts/eval/explanations_v1/report.md` (and `report.json`). Live model `croma_concat_frozen_ft` (index `croma_concat_v1`). **33 pairs from 20 test queries** (20 true counterparts, 13 top-1 retrieved candidates that differ from the counterpart; 10 queries per direction s1->s2 and s2->s1). Protocol: 20 steps of 5 % of the 14,400 pixels, pixels ordered by saliency (largest first), one side perturbed at a time (the candidate side is the headline), baseline = per-band train-mean image; Integrated Gradients with 32 midpoint steps; occlusion with 20 px tiles at stride 20; AUC normalised by the unperturbed score; mean over pairs with a 1,000-resample percentile bootstrap over queries (pairs of the same query share a cluster), seed 0. Hardware: the 4-thread CPU laptop (torch 2.15.0+cpu, no CUDA). Runtime: 7,115 s over 2 sessions, 216 s per pair for all methods and sides.

Candidate side (headline). Deletion AUC: lower is more faithful. Insertion AUC: higher is more faithful. Paired columns are method minus random on the same pairs, [95 % CI], p:

| method | deletion AUC | insertion AUC | deletion vs random | insertion vs random | saliency time (s) |
|---|---|---|---|---|---|
| Grad x Input | 0.339 [0.263, 0.405] | 0.386 [0.327, 0.441] | +0.022 [-0.012, +0.058], p=0.212 | +0.069 [+0.032, +0.109], p=0.002 | 2.0 |
| Integrated Gradients | 0.207 [0.121, 0.286] | 0.349 [0.288, 0.407] | -0.109 [-0.146, -0.067], p=0.001 | +0.032 [+0.006, +0.057], p=0.03 | 59.8 |
| Occlusion | 0.392 [0.330, 0.462] | 0.499 [0.446, 0.553] | +0.076 [+0.007, +0.163], p=0.046 | +0.182 [+0.106, +0.269], p=0.001 | 28.8 |
| random (baseline) | 0.316 [0.237, 0.388] | 0.317 [0.242, 0.385] | n/a | n/a | 0.0 |

By pair kind, candidate side (means, no CI): Integrated Gradients deletion 0.197 (top-1) / 0.214 (true), insertion 0.318 / 0.369; occlusion deletion 0.376 / 0.403, insertion 0.440 / 0.538; Grad x Input deletion 0.313 / 0.355, insertion 0.370 / 0.397; random deletion 0.298 / 0.328, insertion 0.293 / 0.333.

**Interpretation.**

- **Integrated Gradients is the only method that beats random on both curves**: deletion falls 0.109 below random (CI excludes 0, p=0.001) and insertion is 0.032 above random (CI excludes 0, p=0.03). It is also by far the best on deletion (0.207).
- **Occlusion is best on insertion but worse than random on deletion.** Its insertion AUC (0.499) is the highest and +0.182 above random, but its deletion AUC (0.392) is 0.076 above random (p=0.046), i.e. deleting its top-ranked pixels hurts the score less than deleting random pixels. A plausible reason, not tested here, is that the 20 px tiles give 36 coarse cells, so pixels inside one tile all share one value and the method cannot rank pixels within a tile; the fine-grained deletion curve then removes pixels that matter little before those that matter.
- **Grad x Input beats random on insertion only** (+0.069, p=0.002); on deletion it is not distinguishable from random (+0.022, CI spans 0, p=0.212).
- **Evidence strength is modest.** n = 33 pairs from 20 queries, the CIs are wide and several overlap between methods, and the pairs are test-split patches of one model on one machine. The report supports "Integrated Gradients is more faithful than random on both measures in this sample", not a ranking of the three methods with confidence, and not a claim about human interpretability (no user study).
- **Console default.** The console defaults to Grad x Input for speed (about 10 s against about 1 min for Integrated Gradients on the laptop CPU) and labels Integrated Gradients as the most faithful. The "about 10 s" and "about a minute" figures and the "Most faithful (tested)" label are the console's own text (`frontend/src/components/search/ExplainPanel.tsx`), not a report number; the measured saliency-only times in the table above are 2.0 s, 59.8 s and 28.8 s per pair side on the evaluation run, and earlier single-call measurements are in `DECISIONS.md` [backend-explain] (Grad x Input 2.8 s, IG(16) 41 s, occlusion 38 s on an s2 side).
- The "Query side" table in the report is empty (no query-side result was computed in this run), so only the candidate side is reported.

**Larger re-run, explanations_v2** (`backend/artifacts/eval/explanations_v2/report.md`): 90 pairs from 60 test queries (60 true counterparts, 30 top-1 candidates; 30 queries per direction). The protocol is the same as v1, except occlusion uses finer 10 px tiles (`occlusion10`, evaluation only). Runtime 24,074 s over 4 sessions. Candidate side:

| method | deletion AUC | insertion AUC | deletion vs random | insertion vs random |
|---|---|---|---|---|
| Grad x Input | 0.347 [0.295, 0.397] | 0.405 [0.364, 0.448] | +0.023 [+0.004, +0.044], p=0.014 | **+0.078** [+0.058, +0.100], p=0.001 |
| Integrated Gradients | **0.221** [0.167, 0.281] | 0.337 [0.286, 0.389] | **-0.103** [-0.121, -0.082], p=0.001 | +0.010 [-0.007, +0.026], p=0.228 |
| Occlusion (10 px) | 0.347 [0.300, 0.397] | **0.418** [0.375, 0.462] | +0.023 [-0.017, +0.063], p=0.266 | **+0.091** [+0.056, +0.131], p=0.001 |
| random | 0.324 | 0.327 | n/a | n/a |

With nearly three times the sample, **no method beats random on both curves**. The v1 claim for Integrated Gradients was a small-sample effect.
- **Integrated Gradients** is by far the best on deletion, and that result is robust: −0.103, CI well clear of 0. Its insertion advantage is not significant.
- **Grad x Input** and **occlusion** are the best on insertion. On deletion, Grad x Input is slightly worse than random (p=0.014) and occlusion is indistinguishable from random.
- Finer occlusion tiles (10 px instead of 20 px) removed occlusion's significant deletion penalty from v1.

The methods capture different things. Integrated Gradients finds the pixels whose removal destroys the match, while Grad x Input and occlusion find the pixels that rebuild it fastest. The console text "Most faithful (tested)" for Integrated Gradients should be softened to "Best on deletion". Keeping Grad x Input as the fast default is defensible (best-equal on insertion, 1.7 s vs 53.5 s), which resolves the SPEC/README default-method inconsistency in favour of the README.

### 6.10 Natural-language query

Design: `SPEC.md` 7.9; code `backend/app/nlq/`; report `backend/artifacts/reports/nlq_eval.md` (script `backend/scripts/eval_nlq.py`, cases `backend/tests/data/nlq_cases.json`); API `POST /api/v1/nlq/parse` and `POST /api/v1/nlq/search`. A text request becomes a validated plan (target modality, include and exclude classes from the 19 official names, season, one of 10 country boxes, top-k, optional `similar_to_patch_id`, unmatched terms). The plan is executed by the existing pipeline: with `similar_to_patch_id` it is a normal image search with filters, otherwise a **label search** that ranks patches of the target modality by the mean model-predicted probability of the include classes minus the largest predicted probability of an exclude class. Text results carry no calibrated confidence (the console shows "Text query - confidence not calibrated").

- **Keyword parser (offline, deterministic): 30/30 on all five core fields** (`nlq_eval.md`: modality, include, exclude, season, region each 30/30; top_k 2/2, similar_to_patch_id 2/2, unmatched_terms 4/4). **This is a development set, not a generalisation estimate**: the 30 sentences were written by the author of the parser (`DECISIONS.md` [backend-nlq]), so the score shows the parser implements its own design, nothing about unseen phrasing.
- **Label-search precision@10** (grouped TEST split, keyword plans, index `croma_concat_v1`; 25 of 26 searchable cases returned results): mean P@10 **0.688** (catalogue labels contain all include classes and none of the exclude classes) against a mean base rate of **0.205** on the same filtered pools; the looser "any include class" variant is 0.768 (`nlq_eval.md`, supplementary). That is about 3.4 times the base rate (ratio computed here from the two tabulated values).
- **LLM parser: implemented, not evaluated.** `backend/app/nlq/llm.py` calls the official `anthropic` SDK (2.12.0) with the default model `claude-opus-5-5` (`EDI_LLM_MODEL`; `EDI_LLM_ENABLED`, key from `ANTHROPIC_API_KEY`), structured outputs (`messages.parse` into a pydantic plan), `effort: low`, 30 s timeout, 2 retries and the server-side refusal fallback beta. Its output is always re-validated by the project's schema; a class, season or modality outside the allowed sets is rejected; on any failure (rate limit, API error, connection, validation, refusal) the keyword parser answers and the response says `parser: "keyword"` with a `fallback_reason` (`DECISIONS.md` [verifier-nlq], mocked-LLM tests). **No API key is configured in this project, so the LLM path was never run against the real API and `nlq_eval.md` reports it as "not run".** No accuracy, latency or agreement figure for the LLM parser exists.
- **Approximate cost per query (estimate, not measured).** The system prompt in `llm.py` is 2,110 characters (about 530 tokens at 4 characters per token, a rule-of-thumb estimate) plus up to 300 characters of user text and the output schema; the model's price in the Claude API reference table used by the development tooling (cached 2026-11-03) is $4 per million input and $20 per million output tokens for `claude-opus-5-5`. Input is therefore a fraction of a cent (below $0.005 even with a generous allowance for the schema), and the output cap is 2,048 tokens, which bounds the output at about $0.04 per query; a plan is a short structured object, so the real figure should be well below that bound. Actual usage must be read from `response.usage` once a key is configured. The keyword parser costs nothing.
- Real checks (not evaluation): 'summer cropland near rivers, SAR' returned 10 S1 results with mean predicted probability Arable land 0.753 and Inland waters 0.634 against 0.396 and 0.152 for the summer-S1 population (`DECISIONS.md` [backend-nlq]).

Limitations: the keyword parser's vocabulary is fixed (unknown words go to `unmatched_terms`); the country boxes are approximate and only 10 countries exist; label-search quality is bounded by the label head (the P@10 is judged with the same catalogue labels, so it is a measure of agreement with BigEarthNet labels); P@10 covers keyword plans only.

### 6.11 GeoTIFF upload query

Design: `SPEC.md` 7.10; code `backend/app/upload/`; `POST /api/v1/retrieval/search/upload` (multipart; replaced the earlier 501).

- **Accepted inputs.** 1 to 13 files of at most 20 MB each, `.tif`/`.tiff` only (`reader.py`: `MAX_FILES` 13, `MAX_FILE_BYTES` 20 MiB, `MAX_SAMPLES` 60,000,000 decompressed samples per file). Either one multi-band GeoTIFF (2 bands = Sentinel-1 VV,VH, linear values converted to dB; 12 bands = Sentinel-2 in CROMA order; 13 bands = Sentinel-2 with B10 dropped) or several single-band files named by band (`_VV`, `_VH`, `_B01` to `_B12`, `_B8A`, BigEarthNet naming); 20 m and 60 m bands are upsampled to the 10 m grid like the dataset preprocessing; the result is centre-cropped to 120 x 120 pixels. The assumed band order is returned in the response (`assumptions`).
- **Rejection rules.** HTTP 422 `UNSUPPORTED_IMAGE` with a readable message for: non-TIFF files, 1-, 3- and 4-band images, uint8 RGB, unsupported pixel types, rasters with no finite pixels, implausible value ranges, missing or duplicated bands, mixing S1 and S2 bands, bands that do not share one grid, rasters smaller than 120 x 120 after resampling, and oversize rasters (SPEC 7.10; messages in `reader.py`).
- **Compressed GeoTIFFs** (LZW, DEFLATE) are read through `imagecodecs` (pinned in `backend/requirements.txt`, `imagecodecs==2026.11.11`).
- **Encoding and search.** The upload is encoded by the same live model as the explainer (frozen plus fine-tuned CROMA, concatenated, heads), then searched through `RetrievalEngine.search_vector`, the function `search` now delegates to; patch-query output is unchanged. Upload embeddings equal the index vectors of the same dataset patch (cosine 1.000000, arrays identical to the cache; `DECISIONS.md` [backend-upload]).
- **Latency (measured by the TestClient on the busy 2-core laptop, `DECISIONS.md` [backend-upload])**: first request 45 s cold (25 s model load plus 5 s duplicate index); afterwards about 1.3 s per S1 upload and about 2.9 s per 12-band S2 upload (encode 1.2 to 3.0 s). The console says "Encoding on CPU, ~5-10 s" as a conservative note.
- **Duplicate detection.** The preprocessed array is compared with the cache (hash plus direct comparison); a match returns `matched_dataset_patch_id` and the console highlights it.
- **Privacy.** Uploaded bytes are processed in memory or a temporary directory and deleted; nothing is written into artifacts or data.
- **Upload evaluation** (`backend/artifacts/upload_eval/upload_eval_n200_s0/report.md`, `scripts/evaluate_upload.py`): 200 TEST patches re-exported as GeoTIFFs (S1 float32 dB, S2 uint16, UTM geotransform) and sent through the upload route. The uploaded embedding equals the index embedding (cosine 1.0000 for all 200). Rank of the true counterpart over the whole 8k gallery by raw cosine: S1 R@1 0.535 [0.47, 0.60], R@10 0.860; S2 R@1 0.565, R@10 0.845 (Wilson CIs). Robustness subset (n = 50): a 4-pixel shift, 0.5 dB Gaussian noise on S1 or a 10 % gain on S2 lower R@10 by 0.04 to 0.14 with overlapping CIs; perturbed uploads correctly no longer match the duplicate detector. Median encode time 505 ms (S1) and 966 ms (S2) on 2 threads. With verification on (weight 1.5) R@10 drops by 0.02 to 0.08 (section 6.12).
- **Limitations.** Imagery that is not Sentinel-1/2 L2A-like or that has different radiometry from the training data is outside what was tested. Same-location exclusion is skipped unless the file has a CRS and geotransform. "Explain match" is not available for uploads. Band order for 12- and 13-band files is assumed, not detected, so a file with the right band count but a different order would be encoded without warning beyond the stated assumption.

### 6.12 Follow-up experiments: verification weight, predicted labels, score fusion, per-class v4

Details and sources: `VALIDATION_REPORT.md` section 9.

**Verification weight re-tuned on a larger gallery** (`backend/artifacts/eval/verifier_gallery_<run>/`): 800 VAL queries against a 7,200-patch VAL+TRAIN gallery, balanced objective. New weights: frozen 0.5 (was 1.0), fine-tuned 0.5 (was 0.75), combined 0.75 (was 1.5). For the combined model on that gallery, weight 1.5 gives pair R@10 0.732 and strict mAP@10 0.524; weight 0.75 gives 0.799 and 0.492. **Confirmed on the 20k reBEN gallery** (`backend/artifacts/eval/reben_test_retuned_w`, config C, seed 0): the combined model's S1→S2 pair R@10 rises from 0.535 to 0.624 and R@1 from 0.244 to 0.315, while strict P@10 moves from 0.713 to 0.702. Frozen goes from 0.602 to 0.651 pair R@10. The combined model's new weight is **live since 2026-11-23** (index `croma_concat_v2`, same embeddings and heads, confidence refit; `croma_concat_v1` kept for rollback).

**Predicted candidate labels (config C′)** (`*_predlabels_v1`, 3 seeds). Combined model, S1→S2 strict mAP@10: B 0.415, C (catalogue labels) 0.509, C′ (predicted labels) 0.434; pair R@10 0.971 / 0.948 / 0.968. About three quarters of the verification gain depends on the candidates' ground-truth labels (limitation 3).

**Score fusion** (`backend/artifacts/eval/fusion_frozen_ft_heads_v1`): similarity = α·cos(frozen heads) + (1−α)·cos(fine-tuned heads), α and weight tuned jointly on VAL (α = 0.5, weight 0.75). TEST, config C, seed 0 with CIs:

| S1→S2 | frozen | combined (live) | **fusion** |
|---|---|---|---|
| exact-pair R@1 | 0.724 | 0.659 | **0.731** [0.700, 0.760] |
| exact-pair R@10 | 0.956 | 0.950 | 0.960 |
| strict P@10 | 0.525 | 0.588 | 0.583 |
| strict mAP@10 | 0.450 | 0.522 | 0.514 |

Fusion matches frozen on exact-pair recall and keeps about 99 % of the combined model's semantic precision. For comparison, the combined model re-tuned with the same objective (`concat_heads_r1obj_v1`, weight 1.0) reaches R@1 0.713 and strict P@10 0.572. Fusion is not yet tested on the 20k reBEN gallery.

**LoRA fine-tune (Kaggle run v2, rank 16)** (`backend/artifacts/eval/croma_reben_lora_v2_heads_v1`, 3 seeds, TEST config C, seed 0): S1→S2 exact-pair R@1 0.585, R@10 0.930, strict P@10 0.554, strict mAP@10 0.477. It sits between frozen (0.724 / 0.956 / 0.525) and the full fine-tune (0.419 / 0.850 / 0.589). LoRA protects location matching but gains only about half the semantic improvement, so it is dominated by score fusion and was not adopted (`VALIDATION_REPORT.md` §9.8).

**Per-class and significance, regenerated for the current models** (`backend/artifacts/reports/results_analysis_v4/`): fine-tuned and combined beat frozen on strict metrics in all four modes (paired bootstrap p = 0.002); combined vs fine-tuned is mostly not significant. Fine-tuning helps most for Agro-forestry (+0.13 S1→S2 strict P@10), Permanent crops (+0.10), Broad-leaved forest and Pastures (+0.07 to +0.08). It hurts pair recall most for Marine waters (0.836 → 0.618), Agro-forestry and Moors; the combined model restores them.

## 7. Failure analysis

Sources: `backend/artifacts/reports/results_analysis.md` section 3 (config C, index `croma_base_heads_v3`) and `VALIDATION_REPORT.md` section 6.

- **Rank distribution of the true counterpart (s1->s2)**: median 1, p90 5, max 325; 32 of 800 queries have rank > 10, fraction with rank > 50 is 0.005. s2->s1: median 1, p90 5, max 456, 31 queries with rank > 10, fraction rank > 50 is 0.00375.
- **Open sea dominates the worst cases**: 47 to 53% of the worst cross-modal queries are open-sea patches (2.4 to 2.6 times enriched). The exact pair is lost among look-alike water scenes, but the top result is still sea, so it is semantically correct (e.g. failures #2, #4, #5, #11, #13 of s1->s2 all have top-1 "Marine waters", Jaccard 1.00). Exact-pair metrics therefore understate usefulness for homogeneous scenes.
- **Label noise** produces semantic failures that are not retrieval errors: failure #7 (s1->s2) is the Lake Ladoga water patch labelled as forest (section 3).
- **Mixed-class landscapes**: the failures with Jaccard 0.00 to 0.40 (e.g. #3, #8, #9 of s1->s2) have 2 to 6 labels and the top-1 shares few of them.
- **Not drivers**: season and the S1-S2 acquisition time gap do not explain failures (`VALIDATION_REPORT.md` section 6). The 15 worst cases have previews in `backend/artifacts/reports/failures/`.
- **Class difficulty**: Permanent crops (strict P@10 0.284, base 0.032), Agro-forestry (0.354), Industrial (0.383) and Urban fabric (0.424), mixed-use classes whose labels co-occur with many others, are weakest (section 6.5).

## 8. Limitations

1. **Europe only, small dataset.** BEN-GE-8K covers Europe (BigEarthNet region), 800 test patches; results do not transfer to other regions or to scenes with different cloud, snow or season statistics without further testing. CIs are bootstrap over 800 queries only.
2. **Label noise and a coarse label space.** BigEarthNet labels are derived from CORINE, are multi-label and contain errors (section 3). Any shared label is a loose criterion (base rate 0.50), strict Jaccard >= 0.5 is stricter but still label-based, not human-judged relevance.
3. **Verification uses candidate ground-truth labels.** Configuration C scores a candidate with its catalogue labels and then the evaluation judges relevance with the same labels. The C gains in strict mAP are therefore optimistic relative to a deployment in which candidate labels are unknown. A and B do not use candidate labels. This is stated in `DECISIONS.md` ([ml-train-eval] verification definition). Measured with predicted candidate labels (config C′, section 6.12), about three quarters of the gain disappears (combined S1→S2 strict mAP@10 0.509 → 0.434, against 0.415 without verification). The live gallery for the API is all 8,000 patches, which includes train patches, whereas the evaluation gallery is the test split only.
4. **Fine-tuning artefacts.** The fine-tuned encoder trades exact-location matching for semantic precision (section 6.1). The S1-clipping parity fix (`DECISIONS.md` [verifier]) is in `kaggle/reben_finetune.py`, but the stale copy `kaggle/_push/kernel/reben_finetune.py` lacks it, The source of the epoch-8 run, pulled back from Kaggle, contains the fix (`kaggle/PROVENANCE_ep8.md`), so the weights very likely used clipped S1. This is not proven by a hash of the code that ran. The model was trained with reBEN normalisation stats, not BEN-GE stats. reBEN contains neighbouring patches of the same scenes, so reBEN validation recall is mildly pessimistic (`kaggle/README.md`). The leakage guard is built by name match plus reconstructed positions within 1.3 km (accurate below 1 m); residual leakage beyond 1.3 km (spatial autocorrelation) is not excluded.
5. **Band B03.** One patch lacks B03 and is S1-only.
6. **ERA5 and WorldCover/DEM unused.** WorldCover is misaligned by about 1.5 km, DEM is excluded, ERA5 is unvalidated and coarse, so no auxiliary context contributes to retrieval, verification or confidence.
7. **Same-modal heads negative result.** The alignment heads, trained for cross-modal alignment, degrade same-modal retrieval relative to frozen embeddings (section 6.3, significance in 6.4); recovery relies on verification (limitation 3).
8. **Calibration scope.** ECE is reported for any-shared-label relevance with a base rate of 0.949; it says little about calibration of strict relevance or of exact-pair correctness, and low-confidence bins contain few samples.
9. **Per-class tables in section 6.5 are from the earlier v3 setup**; they were regenerated for the current frozen, fine-tuned and combined models in `results_analysis_v4` (section 6.12).
10. **Upload evaluation uses re-exported dataset patches** (section 6.11): it shows the upload path is consistent and robust to small perturbations, but imagery from outside the dataset (other processors, other regions) is untested.
11. **Explanation evidence is mixed.** On 90 pairs from 60 queries (explanations_v2, candidate side only), no method beats a random map on both deletion and insertion. Integrated Gradients wins on deletion; Grad x Input and occlusion win on insertion (section 6.9). The v1 result (33 pairs) was a small-sample effect. There is no user study of whether the maps help people, and IG with 32 steps is an approximation.
12. **Natural-language query.** The keyword parser's 30/30 is a development-set score on sentences written with the parser, not a generalisation estimate; the LLM parser (`claude-opus-5-5`) has never been run against the API (no key configured) and has no measured accuracy; the cost per query is an estimate from a price table (section 6.10).
13. **Second benchmark.** reBEN strict metrics use one head seed (pair recall has 3), no cloud or snow slice (empty), and a fine-tuned encoder partly in-domain (section 6.8). The re-tuned weights were confirmed on reBEN (section 6.12); score fusion has not been evaluated there.
14. **Single hardware setting**: all measurements on one 2-core / 4-thread laptop CPU (the reports list 4 logical cores).

## 9. Future work

- Put score fusion (section 6.12) into the live model and upload path, after confirming it on the 20k reBEN gallery.
- Extend the faithfulness evaluation (section 6.9; 90 pairs) to the query side and to other metrics (e.g. ROAD, which avoids out-of-distribution deletion artefacts), ideally on a GPU, and run a small user study.
- Run the LLM parser against the real API on a held-out set of sentences not written by the parser's author, and measure its latency, token usage and agreement with the keyword parser.
- Improve the label head so that verification with predicted labels (C′) keeps more of the C gain, and report calibration for strict relevance.
- Try score fusion of frozen and LoRA heads, or a fine-tuning objective with an explicit exact-pair term, since LoRA alone (section 6.12) did not beat fusion.
- Extend beyond Europe and beyond label-based relevance (expert-judged relevance sets), add region, season and cloud stratified reporting.
- Evaluate uploads on imagery from outside the dataset (other processing chains and regions).
- The only LLM in the product is the query planner. A broader agentic layer (a planner choosing among all existing tools) could be built and compared on the same protocol, if the project wants to support that claim.

## 10. Data, licences and citations

- **BEN-GE-8K**: Mommert et al., IGARSS 2023; dataset Zenodo DOI 10.5281/zenodo.8121208, licence CC-BY-4.0 (checked in `docs/CITATIONS_CHECK.md`).
- **BigEarthNet v2.0 / reBEN** (fine-tuning data, Zenodo record 10891137, version 2.0.0): licence CDLA-Permissive-1.0 as probed from the record (`kaggle/README.md`). Cite the reBEN paper as Clasen et al., IGARSS **2025** (not 2024; `docs/CITATIONS_CHECK.md`) and BigEarthNet v1 (Sumbul et al., 2019).
- **Copernicus attribution** is required in the report and the console: "Contains modified Copernicus Sentinel data [year]".
- **CROMA** (Fuller, Millard, Green, NeurIPS 2023; weights `antofuller/CROMA` on Hugging Face): MIT licence, copyright 2023 Anthony Fuller; the licence text is in `backend/app/models/CROMA_LICENSE`.
- Sentinel-1 and Sentinel-2 data are Copernicus products; the dataset is used read-only and the raw data is not redistributed in this repository (`.gitignore` excludes `data/`, `models/`, `backend/artifacts/`).
- Integrated Gradients (Sundararajan et al., 2017), Grad x Input, occlusion and the deletion/insertion metric (Petsiuk et al., RISE, 2018) are cited in the explanation design (`SPEC.md` 7.8); citation details to be verified before submission.

## Appendix A. Artifact index

| item | path |
|---|---|
| Evaluation reports | `backend/artifacts/eval/{croma_base_heads_ben19fix_v4, croma_reben_ft_ep8_heads_v1, croma_concat_frozen_ft_v1}/report.{md,json}` |
| reBEN test benchmark | `backend/artifacts/eval/reben_test_croma_concat_frozen_ft_heads_s0_20261122T045054/report.{md,json}` |
| Explanation faithfulness | `backend/artifacts/eval/explanations_v1/report.{md,json}` |
| NL-query evaluation | `backend/artifacts/reports/nlq_eval.md`, cases `backend/tests/data/nlq_cases.json` |
| Superseded evaluations (kept) | `backend/artifacts/eval/croma_base_frozen_heads_v1`, `..._v2`, `croma_base_heads_balanced_v3` |
| Audit reports | `backend/artifacts/reports/*.md`, `VALIDATION_REPORT.md` |
| Grouped split | `backend/artifacts/splits/grouped_v1/{train,val,test}.csv`, `manifest.json` |
| Live index | `backend/artifacts/index/croma_concat_v1/` (`active.json` points to it) |
| Live heads run | `backend/artifacts/runs/croma_concat_frozen_ft_heads_s{0,1,2}_20261122T045054/` |
| Fine-tuned encoder | `models/croma_reben_ft/croma_base_reben_ft_ep8.pt` (+ `.json`), sha256 `6e58a8f319fd5cfafa5ac74049b0f35381ea660225211819fa28eee811d74b1d` (sidecar) |
| Fine-tuning log | `models/croma_reben_ft/metrics.jsonl`, `edi-croma-reben-finetune.log` |
| Decisions log | `DECISIONS.md` |
