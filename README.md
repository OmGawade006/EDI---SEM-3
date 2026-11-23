# XMR/09: Cross-Modal Satellite Image Retrieval (EDI Sem 3, SY_D9, Group 09, VIT Pune)

Guide: Prof. Rahul Rathod. Dataset: BEN-GE-8K (Sentinel-1 SAR + Sentinel-2 optical, 8,000 co-located 1.2 km patches).

## What this is

A retrieval system that, given a Sentinel-1 or Sentinel-2 patch, finds similar landscapes in either modality (S1->S1, S1->S2, S2->S1, S2->S2). For every
result it returns a similarity score, a semantic-verification score, a calibrated probability that the match is relevant, shared labels as evidence, a
template-based explanation, and (on demand) saliency maps showing which image regions drove the match. The query can be a patch from the archive, a
natural-language description ("summer cropland near rivers, SAR"), or an uploaded GeoTIFF.

- **Encoders**: CROMA-base (frozen, and a copy fine-tuned on BigEarthNet v2 / reBEN with a leakage guard). The live model concatenates both (1536-d).
- **Alignment heads**: small MLPs trained locally on cached features (masked InfoNCE + multi-label BCE).
- **Semantic verification, calibrated confidence, template explanations**: deterministic stages, no LLM.
- **Agentic architecture**: the runtime pipeline is a deterministic orchestrator (`RetrievalEngine` stages plus a trace). The only LLM component is the optional natural-language planner, which turns text into a validated plan and calls the existing tools; it never produces a score, label or ranking, and without an API key an offline keyword parser does the same job. The Claude coding agents used while developing the project are not part of the product.
- **Evaluation**: grouped (leak-free) split, three relevance definitions incl. strict label-Jaccard, base rates, bootstrap CIs, seeds; a second benchmark on 20,000 reBEN test pairs; a deletion/insertion faithfulness test of the saliency maps.
- **App**: FastAPI backend (`backend/`) and a React 19 + Vite frontend (`frontend/`) with a landing page and a retrieval console (modes: pick a patch, describe it, upload GeoTIFF).

### Datasets and what each is used for

| dataset | used for |
|---|---|
| SSL4EO-S12 | pre-training of the CROMA encoders by the CROMA authors (per the CROMA paper); not used here |
| BigEarthNet v2 / reBEN train | fine-tuning one copy of the encoders: 120,000 train + 10,000 val pairs, Kaggle T4, 8 epochs, last 4 blocks |
| BEN-GE-8K grouped train (6,400 pairs) | alignment and label heads, normalisation statistics |
| BEN-GE-8K grouped val (800 pairs) | verification weight, calibration, early stopping |
| BEN-GE-8K grouped test (800 pairs) | headline evaluation, NL-query precision |
| reBEN official test (20,000 seeded pairs) | second benchmark |

The sets are kept strictly separate: a 1.3 km grouped split inside BEN-GE-8K, a leakage guard that removed 23,312 reBEN patches from fine-tuning, and a guard of 85,131 BEN-GE ids that removed 20,565 patches from the reBEN test pool (119,825 patches). Details and sources: `docs/PROJECT_REPORT.md` section 3.1.

The full write-up with every table is in [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md). `SPEC.md` is the build contract, `DECISIONS.md` logs every decision, `VALIDATION_REPORT.md` is the data audit.

## Architecture

```mermaid
flowchart LR
  subgraph OFFLINE["Offline pipeline (backend/scripts)"]
    Z[BEN-GE-8K zip] --> A[extract_dataset]
    A --> B[build_catalog<br/>labels 43 to 19]
    B --> C[build_grouped_split<br/>1.3 km groups]
    C --> D[build_cache<br/>S1 2ch + S2 12ch, 120x120]
    D --> E[compute_norm_stats<br/>train split only]
    W[download_weights<br/>CROMA_base.pt] --> F
    E --> F[extract_features<br/>frozen / fine-tuned]
    K[Kaggle: reBEN fine-tune<br/>leakage guard] --> X[export_checkpoint] --> F
    F --> G[train_heads<br/>InfoNCE + BCE, seeds 0-2]
    G --> H[evaluate<br/>A / B / C, CIs, ECE]
    G --> I[build_index<br/>heads, label probs, verifier, confidence]
  end
  subgraph ONLINE["Online service (backend/app)"]
    Q[POST /retrieval/search] --> V[validate]
    V --> R[retrieve<br/>cached features + index]
    R --> S[semantic verify<br/>rerank top 50]
    S --> P[calibrated confidence]
    P --> T[template explanation]
    T --> O[ranked results + trace]
    EX[POST /explain<br/>IG / GradxInput / occlusion] -.-> O
    NQ[POST /nlq/parse + /nlq/search<br/>keyword parser or LLM planner] --> R
    UP[POST /retrieval/search/upload<br/>GeoTIFF to live model] --> R
  end
  I --> R
  H -->|report.json| EV[GET /evaluation]
  UI[React frontend :5173] <--> Q
  UI <--> EX
  UI <--> EV
```

## Quick start (Windows PowerShell 5.1)

Prerequisites: the venv `backend\.venv` already created, Node 24 / npm 11, the dataset extracted to `D:\edi-retrieval\data\ben-ge-8k`, and `backend\.env` containing
`EDI_DATASET_ROOT='D:\edi-retrieval\data\ben-ge-8k'` (see `backend\.env.example`; `.env` is gitignored). The built artifacts (`backend\artifacts`, `models\`) are gitignored and are
not in a fresh clone: run the pipeline below to create them.

Backend (API on http://localhost:8000/api/v1):

```powershell
Set-Location D:\edi-retrieval\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Frontend (http://localhost:5173), in a second terminal:

```powershell
npm --prefix D:\edi-retrieval\frontend run dev
```

Tests (final check 2026-11-22: backend 317 passed with `-m "not dataset"`, 9 dataset-marked tests passed against the real data, Kaggle helpers 27 passed — 353 in total):

```powershell
Set-Location D:\edi-retrieval\backend
.\.venv\Scripts\python.exe -m pytest -m "not dataset" -q
Set-Location D:\edi-retrieval
backend\.venv\Scripts\python.exe -m pytest kaggle\tests -q
```

Frontend type-check and build: `npm --prefix D:\edi-retrieval\frontend run build`.

## API endpoints (base `http://localhost:8000/api/v1`)

| endpoint | purpose | notes |
|---|---|---|
| `POST /retrieval/search` | search by archive patch id and modality | cached features; ~1.4 ms mean from cached features to results on the evaluation run (`docs/PROJECT_REPORT.md` 6.7) |
| `POST /retrieval/search/upload` | search by uploaded GeoTIFF(s) (multipart: `files`, `target_modality`, `top_k`, optional `filters`/`options`) | 1 to 13 `.tif`/`.tiff` files, <= 20 MB each; multi-band (2 = S1 VV,VH; 12 or 13 = S2) or per-band files named `_VV`/`_VH`/`_B01`..`_B12`/`_B8A`; compressed (LZW/DEFLATE) files need `imagecodecs`; 422 `UNSUPPORTED_IMAGE` with a readable reason otherwise. About 45 s on the first request (model load), then about 1.3 s (S1) to 2.9 s (12-band S2) on the dev laptop (`DECISIONS.md` [backend-upload]) |
| `POST /explain` | saliency maps for a query/candidate pair; `method` = `gradxinput`, `integrated_gradients`, `occlusion` | CPU only; Grad x Input is the console default (about 10 s), Integrated Gradients is best on the deletion test but not the insertion test (about 1 min; `docs/PROJECT_REPORT.md` 6.9) |
| `POST /nlq/parse` | text (1..300 chars) to an editable query plan | `parser` is `llm` or `keyword`; `fallback_reason` explains a fallback |
| `POST /nlq/search` | run a (possibly edited) plan | label search over predicted class probabilities, or image search if the plan names a patch; returns the same result cards plus a trace |
| `GET /evaluation`, `GET /metadata` | newest eval report (and `explanations` faithfulness block), component status | |

### Enabling the LLM planner (optional)

Without a key everything works: the offline keyword parser handles `/nlq/parse` (it scored 30/30 on a development set written with it, not a generalisation estimate; the LLM path has never been run because no key is configured in this project, see `docs/PROJECT_REPORT.md` 6.10). To enable the LLM, add to `backend\.env` (gitignored; the key is never logged or returned):

```
ANTHROPIC_API_KEY=<your key>
EDI_LLM_MODEL=claude-opus-5-5     # default; any model that supports structured outputs
EDI_LLM_ENABLED=true              # default; set false to force the keyword parser
```

Restart the backend. `GET /metadata` then reports the `nl_query` component as "LLM <model> available". Output is always re-validated against the project's schema and any failure falls back to the keyword parser. Cost note: each parse is one short request (system prompt of about 530 tokens by a rule-of-thumb estimate, at most 2,048 output tokens). At the `claude-opus-5-5` list price of $4 / $20 per million input / output tokens that is well under one cent of input and at most about $0.04 of output as an upper bound per query; this is an estimate from a price table, not a measurement.

## Reproduction pipeline

Run from `D:\edi-retrieval\backend` unless a path is absolute. Every long step is resumable and accepts `--limit N` where noted. Read the dataset from the local copy,
never write under `G:\`.

```powershell
Set-Location D:\edi-retrieval\backend
$py = ".\.venv\Scripts\python.exe"

# 1. Extract the dataset zip to local disk (the source zip is only read; fast local reads)
& $py scripts\extract_dataset.py "<path to ben-ge-8k zip>" D:\edi-retrieval\data

# 2. Catalog: metadata + original splits + label JSONs -> artifacts\catalog\catalog_v1.parquet (43 -> 19 labels)
& $py scripts\build_catalog.py --workers 4

# 3. Leak-free grouped split (patches <= 1.3 km linked transitively, seed 42, 80/10/10) -> artifacts\splits\grouped_v1
& $py scripts\build_grouped_split.py --seed 42

# 4. Preprocessing cache: S1 (N,2,120,120) float16, S2 (N,12,120,120) uint16
& $py scripts\build_cache.py

# 5. Train-split-only per-band statistics -> artifacts\cache\norm_stats.json
& $py scripts\compute_norm_stats.py

# 6. CROMA_base.pt from Hugging Face antofuller/CROMA -> D:\edi-retrieval\models\croma
& $py scripts\download_weights.py --size base

# 7. Frozen CROMA features -> artifacts\features\croma_base
& $py scripts\extract_features.py --encoder croma_base --batch-size 16 --threads 4

# 8. Alignment heads, 3 seeds -> artifacts\runs\croma_base_heads_s{0,1,2}_<stamp>
& $py scripts\train_heads.py --encoder croma_base --seeds 0 1 2

# 9. Evaluate (ablation A/B/C, bootstrap CIs, ECE, latency) -> artifacts\eval\<id>\report.{md,json}
& $py scripts\evaluate.py --run-id <run_id_s0> <run_id_s1> <run_id_s2> --eval-id <name>

# 10. Retrieval index for the API (first --run-id is primary) -> artifacts\index\<version>, activated via active.json
& $py scripts\build_index.py --run-id <run_id_s0> --version <name>
```

Optional audits (write to `backend\artifacts\reports`): `scripts\validate_dataset.py`, `investigate_duplicates.py`, `investigate_label_mapping.py`,
`investigate_split_balance_and_sources.py`, `investigate_results_analysis.py`.

### Fine-tuned encoder (Kaggle GPU) and the combined model

Detailed step-by-step, estimates and troubleshooting are in [`kaggle/README.md`](kaggle/README.md). In short:

```powershell
Set-Location D:\edi-retrieval
# Leakage guard: reBEN patches that match or lie within 1.3 km of BEN-GE val/test patches (23,312 ids) -> kaggle\benge_exclusion.json
backend\.venv\Scripts\python.exe kaggle\benge_exclusion.py --benge-meta data\ben-ge-8k\ben-ge-8k_meta.csv --splits-dir backend\artifacts\splits\grouped_v1 --reben-metadata kaggle\_research\metadata.parquet --download --out kaggle\benge_exclusion.json
backend\.venv\Scripts\python.exe kaggle\reben_finetune.py --dry-run          # local smoke test on a synthetic archive
# Push kaggle\reben_finetune.py to a Kaggle GPU kernel (user's account, see kaggle\README.md), then download the output into models\croma_reben_ft\
# Export final-epoch weights from ckpt_last.pt in the official CROMA layout:
backend\.venv\Scripts\python.exe kaggle\export_checkpoint.py models\croma_reben_ft\ckpt\ckpt_last.pt models\croma\CROMA_base.pt models\croma_reben_ft\croma_base_reben_ft_ep8.pt --sidecar-from models\croma_reben_ft\croma_base_reben_ft.pt.json
```

Extract features with the **reBEN** statistics the model was trained with (not the BEN-GE `norm_stats.json`), then train heads and evaluate as in steps 8 to 10:

```powershell
Set-Location D:\edi-retrieval\backend
& $py scripts\extract_features.py --encoder croma_base --weights D:\edi-retrieval\models\croma_reben_ft\croma_base_reben_ft_ep8.pt --out-name croma_base_reben_ft_ep8 --norm-stats D:\edi-retrieval\models\croma_reben_ft\norm_stats_reben.json
& $py scripts\train_heads.py --encoder croma_base_reben_ft_ep8 --seeds 0 1 2
```

The live model is the concatenation of the L2-normalised frozen and fine-tuned embeddings (`artifacts\features\croma_concat_frozen_ft`, 1536-d, heads run `croma_concat_frozen_ft_heads_*_20261122T045054`). The active index is `croma_concat_v2`: the same embeddings and heads as `croma_concat_v1`, with the gallery-tuned verification weight 0.75 (`VALIDATION_REPORT.md` §9.1). `croma_concat_v1` (weight 1.5) is kept for rollback.
There is **no committed script that writes that feature directory**; the same construction is implemented in `build_concat_embeddings` in `backend\scripts\evaluate_reben.py` and documented in the directory's `meta.json`.
Once it exists, `train_heads.py --encoder croma_concat_frozen_ft`, `evaluate.py` and `build_index.py` work as above.

### reBEN benchmark (second benchmark; results in `VALIDATION_REPORT.md` §8)

`kaggle\reben_test_embed.py` (Kaggle kernel, embeds a seeded 20k subset of the reBEN test split minus `kaggle\benge_exclusion_all.json`) then locally:

```powershell
& $py scripts\evaluate_reben.py --data-dir <kernel output dir> --frozen-run-id <run> --ft-run-id <run> --concat-run-id <run>
```

## Folder map

| path | contents |
|---|---|
| `backend/app/` | FastAPI app: `api/` routes, `data/` catalog, labels, splits, `preprocessing/`, `models/croma.py` (vendored CROMA, MIT), `training/`, `evaluation/`, `retrieval/` (index, engine, verifier, confidence, template explanations), `explainability/` (saliency, faithfulness), `nlq/` (keyword + LLM planner, label search), `upload/` (GeoTIFF reader), `services/` |
| `backend/scripts/` | the pipeline scripts above, audits (`validate_dataset`, `investigate_*`), `evaluate_reben` |
| `backend/tests/` | pytest suite (synthetic fixtures; `dataset` marker needs the real data) |
| `backend/artifacts/` (gitignored) | `cache/`, `catalog/`, `splits/grouped_v1/`, `features/`, `runs/`, `index/`, `eval/<id>/report.{md,json}` (the only source of metrics), `reports/` (audits), `previews/` |
| `frontend/` | Vite + React 19 + TypeScript; landing page and retrieval console (`src/pages`, `src/sections`, `src/components/search`) |
| `kaggle/` | reBEN fine-tune and test-embedding kernels, leakage-guard builder and lists, checkpoint export, tests, `README.md` |
| `models/` (gitignored) | `croma/CROMA_base.pt`, `croma_reben_ft/` (fine-tuned weights, sidecar JSON, norm stats, training log) |
| `data/` (gitignored) | local copy of BEN-GE-8K (read-only use) |
| `docs/PROJECT_REPORT.md` | academic write-up for the EDI report |
| `SPEC.md`, `DECISIONS.md`, `VALIDATION_REPORT.md` | contract, decision log (append-only), data audit |

## Data, licences, citations

- **BEN-GE-8K**: used read-only. The footer cites Mommert et al., IGARSS 2023; the exact reference and dataset licence still have to be verified before submission (open item in `DECISIONS.md`).
- **BigEarthNet v2.0 / reBEN** (fine-tuning and second benchmark, Zenodo record 10891137): licence CDLA-Permissive-1.0 as read from the record (`kaggle/README.md`). BEN-GE-8K is a subset of BigEarthNet v1, so a leakage guard excludes
  every matching or neighbouring reBEN patch from fine-tuning. Cite the reBEN paper (Clasen et al., 2024) and BigEarthNet (Sumbul et al., 2019); verify both references before submission.
- **CROMA** (Fuller, Millard, Green, NeurIPS 2023): code vendored from `antofuller/CROMA` under the MIT licence (copyright 2023 Anthony Fuller; text in `backend/app/models/CROMA_LICENSE`); weights from Hugging Face `antofuller/CROMA` (MIT per the kernel notes in `kaggle/README.md`).
- Sentinel-1 / Sentinel-2 are Copernicus data. Raw data, weights and artifacts are not committed.

## Status (honest)

Built and measured (BEN-GE-8K, grouped_v1 test, 800 patches; numbers in `docs/PROJECT_REPORT.md`, sources `backend/artifacts/eval/*/report.md`):

- Data audit complete on all 8,000 patches; WorldCover quarantined (1.47 km misalignment), DEM excluded, ERA5 informational; 43 to 19 mapping fixed and confirmed against the official file.
- Live model = frozen + fine-tuned CROMA-base, concatenated, with heads and semantic verification (index `croma_concat_v1`): cross-modal exact-pair recall@10 0.950 for both directions, strict precision@10 0.526 / 0.588 / 0.607 / 0.557 (s1->s1, s1->s2, s2->s1, s2->s2) against strict chance levels of about 0.074 to 0.076; ECE 0.0163.
  Source: `backend/artifacts/eval/croma_concat_frozen_ft_v1/report.md`.
- Fine-tuning on reBEN improves semantic precision but lowers exact-pair recall; on the 800-patch BEN-GE test gallery the combined model keeps both (frozen R@10 0.956, fine-tuned 0.850, combined 0.950 for s1->s2), but on the 20,000-pair reBEN gallery it does not fully keep frozen's pair recall (0.602 / 0.304 / 0.535 with verification).
- Heads alone are slightly worse than frozen embeddings for same-modal retrieval; verification recovers it.

Caveats you should know before quoting numbers:

- Semantic verification scores candidates with their catalogue labels, which are also the evaluation's relevance labels, so configuration C is optimistic. With predicted candidate labels (config C′) about three quarters of the gain disappears (combined S1->S2 strict mAP@10 0.509 -> 0.434, vs 0.415 without verification; `VALIDATION_REPORT.md` §9.2).
- Measured latency (`backend/artifacts/reports/latency_v1.md`): patch queries about 4 ms; uploads about 0.6 s (S1) and 1.0 s (S2) median, almost all of it the encoder.
- The live console uses the gallery-tuned verification weight 0.75 (index `croma_concat_v2`; on the 20k reBEN gallery it lifts S1->S2 pair R@10 from 0.535 to 0.624 for -0.011 strict P@10). The headline table above is for weight 1.5 on the 800-patch test gallery. Score fusion of the frozen and fine-tuned heads (exact-pair R@1 0.731) is evaluated but not live (`VALIDATION_REPORT.md` §9).
- Saliency explanations were tested on 90 pairs from 60 queries (`backend/artifacts/eval/explanations_v2/report.md`). No method beats a random map on both curves. Integrated Gradients is clearly best on deletion (-0.103 AUC vs random, p=0.001) but not on insertion. Grad x Input (+0.078) and 10 px occlusion (+0.091) beat random on insertion, not on deletion. The smaller v1 run (33 pairs) had suggested IG wins both, which did not hold up. No user study.
- The reBEN test benchmark (20,000 pairs, pair recall confirmed over 3 head seeds, no cloud/snow slices because the split has none flagged; `VALIDATION_REPORT.md` §8): on that larger gallery the combined model loses some exact-pair recall versus frozen (S1->S2 R@10 0.535 vs 0.602), and verification costs pair recall (combined 0.691 without it).
- The natural-language keyword parser's 30/30 is a development-set score; keyword label-search P@10 is 0.688 against a base rate of 0.205 (`backend/artifacts/reports/nlq_eval.md`). The LLM parser is implemented but unevaluated (no API key).
- Upload queries were evaluated on 200 re-exported test patches (R@10 0.86 / 0.85 on the 8k gallery, robust to small shifts and noise), not on imagery from outside the dataset (`docs/PROJECT_REPORT.md` 6.11).
- The S1-clipping fix was very likely in the epoch-8 run (the kernel source contains it), but this is not proven by a hash (`kaggle/PROVENANCE_ep8.md`).
- Europe-only data, label noise (example in the report), one 2-core CPU laptop for all measurements.
