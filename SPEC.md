# EDI Cross-Modal Retrieval — Build Spec (v1)

Single source of truth for the parallel backend + frontend build. Every agent reads this
file first. If something here is ambiguous, choose the simplest option and write the
decision into `DECISIONS.md` (append-only, one line per decision, prefixed with your agent role).

Project: Agentic Cross-Modal Satellite Image Retrieval (EDI Sem 3, SY_D9, Group 09, VIT Pune,
guide Prof. Rahul Rathod). Dataset: BEN-GE-8K (Sentinel-1 SAR + Sentinel-2 optical).

## 0. Ground rules (all agents)

- Code lives in `D:\edi-retrieval`. The dataset is READ-ONLY at
  `G:\My Drive\SEM-3 EDI\ben-ge-8k\ben-ge-8k` (configurable, never hardcoded in code).
  Never write, move or delete anything under `G:\`.
- Google Drive reads are SLOW (~1 s per file open). During this build, no command may read more
  than ~50 patches from the dataset. All long jobs take `--limit N` and are resumable.
- Never fabricate metrics, labels, results or "trained" status. Untrained/unbuilt components
  report `not_built`. UI shows honest empty states.
- No secrets in source. `.env` is gitignored; ship `.env.example`.
- Stay inside the files you own (section 6). Do not edit another role's files. If you need
  something from another role, note it in `DECISIONS.md` and work around it.
- Windows 10, PowerShell 5.1 (no `&&`). Node 24 / npm 11. System Python 3.14 (git is NOT installed).

## 1. Verified data facts (use these; do not re-derive)

- 8,000 patches. `ben-ge-8k_meta.csv`: patch_id (S2 id), patch_id_s1, timestamp_s2, timestamp_s1,
  season_s2, season_s1, lon, lat, climatezone. No missing values, ids unique.
- `sentinel-1/<patch_id_s1>/<patch_id_s1>_{VV,VH}.tif` float32 120x120, dB-like (≈ -40..0),
  plus `<patch_id_s1>_labels_metadata.json`.
  Folders `S1A_IW_GRDH_1SDV_20170613T165043_33UUP_67_49` and `S1A_IW_GRDH_1SDV_20170617T064659_29UPU_44_6`
  each contain a NESTED duplicate sub-folder; always read files directly inside
  `sentinel-1/<id>/`, never recursively.
- `sentinel-2/<patch_id>/<patch_id>_B{01..12,8A}.tif` uint16, no B10. 10 m bands (B02,B03,B04,B08)
  120x120; 20 m bands (B05,B06,B07,B8A,B11,B12) 60x60; 60 m bands (B01,B09) 20x20.
  Values ≈ L2A reflectance × 10000. Patch `S2A_MSIL2A_20170613T101031_12_84` has NO B03 (it is in
  the original test split) → excluded from S2 use, flagged `missing_band_B03`.
- Each S2 and S1 patch has a `_labels_metadata.json` with `labels` (BigEarthNet CORINE 43-class
  names), `coordinates` {ulx, uly, lrx, lry (S1 uses key "lly")}, `projection` (WKT, UTM),
  S2: `tile_source`, `acquisition_date`; S1: `corresponding_s2_patch`, `scene_source`, `acquisition_time`.
  S1 and S2 label sets are identical and footprints identical (verified 300/300 sample).
- Original splits: `splits/ben-ge-8k_{train,val,test}.csv`, one patch_id per line, NO header,
  6400/800/800, disjoint. LEAKAGE: 116 identical locations span splits; 214/800 test patches have
  a train patch centre within 1.3 km. → we build a location-grouped split (section 3).
- WorldCover rasters/CSV are spatially MISALIGNED with S2 (centre offset median 1.47 km, 0/300
  within 10 m) → status `quarantined`; never used as ground truth or as a verifier.
- DEM: excluded (misaligned, prior audit). ERA5: `ben-ge-8k_era-5.csv` (8000 rows, cols patch_id,
  patch_id_s1, atmpressure_level, temperature_s2/_s1 [K], wind-u_s2/_s1, wind-v_s2/_s1 [m/s],
  relhumidity_s2/_s1 [%]) → status `unvalidated`, shown as informational only.
- Primary semantic labels = BigEarthNet labels (43 raw + 19-class nomenclature mapping).

## 2. Backend architecture (`backend/`)

Python package `app`, FastAPI, pydantic v2, pydantic-settings. Python: use system 3.14 in a venv at
`backend/.venv`. Raster reading via **tifffile** + numpy (no rasterio/GDAL dependency in phases 1–2).
Coordinates via **pyproj** only if needed. Tables via pandas + pyarrow (parquet).

```
backend/
  pyproject.toml            # deps + pytest config (markers: dataset)
  requirements.txt          # pinned-ish, mirrors pyproject
  .env.example              # EDI_DATASET_ROOT=..., EDI_ARTIFACTS_DIR=./artifacts, EDI_CORS_ORIGINS=http://localhost:5173
  app/
    __init__.py
    main.py                 # create_app(): FastAPI, CORS, routers, error handlers, lifespan loads catalog
    core/config.py          # Settings (pydantic-settings, env prefix EDI_)
    core/logging.py         # structured JSON-ish logging
    core/errors.py          # AppError(code, message, status, detail) + envelope
    data/paths.py           # resolve file paths for a patch (S1 direct files only, S2 bands, json)
    data/metadata.py        # load meta CSV, era5 CSV, original splits
    data/labels.py          # read label json; CORINE-43 list; 43→19 BigEarthNet mapping
    data/catalog.py         # Catalog: build/load parquet; query/filter/paginate; get(patch_id)
    data/splits.py          # grouped split builder (union-find over ≤1.3 km neighbours)
    preprocessing/sentinel1.py  # load VV/VH → float32 (2,120,120); clip VV [-25,0], VH [-32.5,0]
    preprocessing/sentinel2.py  # load 10 bands (B02,B03,B04,B05,B06,B07,B08,B8A,B11,B12), bilinear-upsample 20m→120, uint16
    preprocessing/normalize.py  # per-band stats computed on TRAIN split only; apply/inverse
    preprocessing/quicklook.py  # PNG previews: s2 rgb (B04,B03,B02), s2 falsecolor (B08,B04,B03), s1 vv, vh, composite (VV,VH,VV/VH); 2–98 percentile stretch
    services/previews.py    # cached preview generation → artifacts/previews/<modality>/<variant>/<id>_<size>.png
    services/status.py      # component status registry (what is built / not_built / quarantined / excluded)
    api/deps.py
    api/schemas.py          # all pydantic models from section 4
    api/routes/health.py, metadata.py, patches.py, retrieval.py
  scripts/
    validate_dataset.py     # Phase 1 report → artifacts/reports/dataset_validation.{json,md}; --limit
    build_catalog.py        # reads meta + splits + label jsons → artifacts/catalog/catalog_v1.parquet; --limit; resumable
    build_grouped_split.py  # → artifacts/splits/grouped_v1/{train,val,test}.csv + manifest.json (seed 42, 80/10/10)
    build_cache.py          # memmap arrays artifacts/cache/{s1.npy (N,2,120,120) float16, s2.npy (N,10,120,120) uint16, index.parquet}; --limit; resumable
    compute_norm_stats.py   # train-only per-band mean/std/p2/p98 → artifacts/cache/norm_stats.json
  tests/                    # pytest; synthetic tiny GeoTIFF fixtures written with tifffile in tmp_path
  artifacts/                # gitignored outputs
```

Grouped split: two patches are in the same group if centres are ≤ 1.3 km apart (transitively,
union-find; use a lat/lon grid hash so no sklearn/scipy needed). Assign whole groups to
train/val/test ≈ 80/10/10 with seed 42 (greedy by group size, shuffled). Report group stats and
assert no cross-split pair within 1.3 km. Originals are never modified; the API reports which split
is active (`grouped_v1` if built, else `original`).

Catalog row fields: patch_id, patch_id_s1, split_original, split_grouped (nullable), lat, lon,
timestamp_s2, timestamp_s1, season_s2, season_s1, climatezone, labels_43 (list[str] | null),
labels_19 (list[str] | null), quality_flags (list[str]). If the catalog parquet does not exist yet,
the API falls back to meta CSV + original splits with labels = null and flag `labels_not_loaded`.

## 3. Retrieval in this build

No model, no index. `POST /retrieval/search` validates the request fully, then returns HTTP 503
with error code `INDEX_NOT_BUILT`. Upload queries return 501 `NOT_IMPLEMENTED`.
The `trace` concept and response schema are defined now so the frontend can be built against them.

## 4. API contract (JSON, snake_case). Base URL `http://localhost:8000/api/v1`

Error envelope (all non-2xx): `{"error": {"code": str, "message": str, "detail": object|null}}`

- `GET /health` → `{"status":"ok","version":"0.1.0","dataset_root_exists":bool,"catalog_loaded":bool,"catalog_source":"parquet"|"csv_fallback"}`
- `GET /metadata` →
  ```
  {"dataset":{"name":"BEN-GE-8K","n_patches":8000,"patch_size_m":1200,"pixel_size_m":10,
              "modalities":[{"id":"s1","name":"Sentinel-1 SAR","bands":["VV","VH"]},
                            {"id":"s2","name":"Sentinel-2 optical","bands":["B02",...10 used],"bands_available":12}],
              "active_split":"grouped_v1"|"original","split_counts":{"train":int,"val":int,"test":int},
              "label_scheme":"BigEarthNet-19","n_label_classes":19},
   "components":[{"id":"catalog"|"grouped_split"|"preprocessing_cache"|"encoder"|"index"|"semantic_verifier"|"confidence"|"explainer"|"reranker",
                  "name":str,"status":"available"|"not_built"|"quarantined"|"excluded","note":str}],
   "sources":[{"id":"sentinel1"|"sentinel2"|"bigearthnet_labels"|"worldcover"|"dem"|"era5","status":"trusted"|"quarantined"|"excluded"|"unvalidated","note":str}],
   "retrieval_modes":[{"query":"s1"|"s2","target":"s1"|"s2","kind":"same_modal"|"cross_modal","supported":bool,"reason":str|null}],
   "known_issues":[{"id":str,"title":str,"detail":str}]}
  ```
- `GET /patches?split=train|val|test|all&label=<19-class name>&season=winter|spring|summer|autumn&limit=1..100(24)&offset=0&q=<substring>`
  → `{"total":int,"limit":int,"offset":int,"items":[PatchSummary]}`
  `PatchSummary = {"patch_id","patch_id_s1","split","lat","lon","timestamp_s2","timestamp_s1","season_s2","climatezone","labels_19":[str]|null,"quality_flags":[str]}`
- `GET /patches/{patch_id}` → `PatchDetail = PatchSummary + {"labels_43":[str]|null,"season_s1":float,
  "era5":{"status":"unvalidated","values":{...}|null},"worldcover":{"status":"quarantined","note":str},
  "available_previews":[{"modality":"s1"|"s2","variant":str}]}` ; unknown id → 404 `PATCH_NOT_FOUND`
- `GET /patches/{patch_id}/preview.png?modality=s1|s2&variant=rgb|falsecolor|vv|vh|composite&size=128|256|512(256)`
  → `image/png`, `Cache-Control: public, max-age=86400`. Invalid modality/variant combo → 422.
  Patch ids are validated against the catalog (no raw paths from the client, ever).
- `POST /retrieval/search` body:
  ```
  {"query":{"patch_id":str,"modality":"s1"|"s2"},"target_modality":"s1"|"s2","top_k":1..50(10),
   "filters":{"season":[...]|null,"climatezone":[int]|null,"max_distance_km":float|null,"exclude_same_location":true},
   "options":{"semantic_verification":true,"explain":true}}
  ```
  Success shape (defined now, returned once an index exists):
  ```
  {"request_id":str,"mode":"same_modal"|"cross_modal","query":{...},"target_modality":str,
   "results":[{"rank":int,"patch_id":str,"modality":str,"lat":float,"lon":float,"labels_19":[str]|null,
               "scores":{"similarity":float,"semantic":float|null,"fused":float|null},
               "confidence":{"p_relevant":float,"calibrated":bool}|null,
               "evidence":{"shared_labels":[str],"predicted_query_labels":[str]|null},
               "explanation":str|null}],
   "trace":{"stages":[{"name":"validate"|"encode"|"retrieve"|"verify"|"context"|"confidence"|"explain"|"rank","status":"executed"|"skipped"|"failed","ms":float|null,"note":str|null}]},
   "index":{"version":str,"built_at":str}}
  ```
  Now: 503 `{"error":{"code":"INDEX_NOT_BUILT","message":"No retrieval index has been built yet.","detail":{"trace":{"stages":[validate executed, others skipped with note]}}}}`
- `POST /retrieval/search/upload` (multipart) → 501 `NOT_IMPLEMENTED`.
- CORS: origins from `EDI_CORS_ORIGINS` (default `http://localhost:5173`).

Season mapping from `season_s2` is NOT derivable from the [0,1] sine encoding alone (it is symmetric);
derive season from the `timestamp_s2` month instead: DJF winter, MAM spring, JJA summer, SON autumn.

## 5. Frontend (`frontend/`)

Vite + React 19 + TypeScript (strict) (React 19 because @react-three/fiber v9 / drei v10 require it; if peer
conflicts arise, fall back to React 18 + fiber v8 + drei v9 and log it). Deps (installed by the foundation role only):
`react-router-dom`, `gsap`, `@gsap/react`, `lenis`, `framer-motion`, `three`, `@react-three/fiber`,
`@react-three/drei`, `zustand`, `clsx`, `@types/three`, fonts via fontsource
(`@fontsource-variable/geist` if it exists, else `@fontsource-variable/inter-tight`) and
`@fontsource-variable/jetbrains-mono`. No Tailwind — CSS modules + global tokens.
Dev server port 5173; API base from `VITE_API_BASE` (default `http://localhost:8000/api/v1`).

### Design language (original; inspired by the genre of immersive WebGL scroll sites, NOT a copy
of any specific site — no borrowed copy, logos, assets or 3D models)

- Canvas: pure black `#000`; text `#fff`; muted `rgba(255,255,255,.56)`; hairlines `rgba(255,255,255,.12)`;
  faint 64px grid overlay at 4% opacity.
- Modality colour coding (the only colours): optical `--optical: #39A7FF`, SAR `--sar: #F4B740`.
  Status colours only inside status badges: available `#5BD69A`, not_built `rgba(255,255,255,.4)`,
  quarantined `#F4B740`, excluded `#FF6B6B`.
- Type: one geometric grotesk (Geist / Inter Tight) + JetBrains Mono for data, ids, HUD.
  `--fs-display: clamp(2.75rem, 5vw, 5.75rem)` uppercase, weight 600, line-height .82, letter-spacing -0.03em.
  `--fs-h2: clamp(1.5rem, 2.1vw, 2.125rem)` sentence case, 600, lh 1.18, ls -0.015em.
  `--fs-eyebrow: .8125rem` uppercase 600, ls .02em, colour by modality/accent.
  `--fs-body: .9375rem` lh 1.55; `--fs-mono: .75rem` uppercase ls .06em.
- Layout: 12-col grid, 24px gutters, 32px side margin (16px < 640px). Generous negative space.
- Persistent chrome on the landing page: minimal fixed header (wordmark "XMR/09", links Pipeline ·
  Dataset · Evaluation · Console, outlined "Open console" button); fixed bottom-right CTA
  ("Query the archive" + square arrow box); fixed bottom-centre segmented HUD progress bar with
  chapters QUERY · EMBED · RETRIEVE · VERIFY · EXPLAIN · RANK whose segments fill as the pipeline
  section is scrolled, and show the current chapter label in mono.

### Motion system

- Lenis smooth scroll (lerp ~0.1) driven by `gsap.ticker` (`lenis.raf(time*1000)`, `lagSmoothing(0)`),
  `lenis.on('scroll', ScrollTrigger.update)`. Exposed via `src/lib/scroll.ts` (`useLenis`, `scrollTo`).
- GSAP + ScrollTrigger for all scroll-driven animation (pinning, scrubbing, line-by-line reveals,
  counters). Use `@gsap/react` `useGSAP` with scoped contexts; clean up on unmount.
- Framer Motion for route transitions (`AnimatePresence` in `App.tsx`, curtain/wipe transition)
  and console micro-interactions (result cards layout animations, panel enter/exit).
- `prefers-reduced-motion`: Lenis smoothing off, scrubs jump to end states, 3D renders a static frame.
- Shared scroll state in a zustand store `src/lib/store.ts`: `{ chapter: number, chapterProgress: number,
  sceneProgress: number, section: string }` written by ScrollTriggers, read by the 3D scene + HUD.

### Pages

1. `/` Landing (single long page, pinned sections):
   - Preloader: mono counter 000→100 then curtain lift (only on first load).
   - Hero: persistent 3D canvas (dot-matrix globe with fresnel rim glow + small procedural
     wireframe satellite on an orbit). Eyebrow "Cross-modal satellite retrieval"; display
     "One Earth.<br>Two senses."; sub: "Find the same landscape across radar and optical imagery —
     and show the evidence for every match."
   - Problem: "Optical sees colour. Radar sees structure." Pinned split: left SAR (amber), right
     optical (blue); scroll-scrubbed wipe slider over REAL previews of one patch from the API
     (`/patches?limit=1` then preview pngs); fallback to a generated noise pattern + "backend offline" mono tag.
   - Pipeline: pinned ~6 viewports; one chapter per stage with display word + short honest text +
     live status badge from `/metadata.components`; drives HUD + 3D scene state.
   - Dataset: big counters (8,000 pairs · 2 SAR bands · 12 optical bands · 1.2 km patches ·
     19 label classes), then "Known issues" cards from `/metadata.known_issues` + source status
     (WorldCover quarantined, DEM excluded) — research honesty as a design element.
   - Evaluation: metric table (P@K, R@K, F1@K, mAP, NDCG, ECE, latency) for same-modal and cross-modal,
     every cell "not yet measured" unless the API provides values (it does not yet).
   - CTA: display "Query the archive." button → `/search`; globe pulls back.
   - Footer: Group 09 · SY_D9 · VIT Pune · Guide Prof. Rahul Rathod · BEN-GE-8K citation.
2. `/search` Retrieval console (normal scroll, no 3D canvas needed; Lenis still on):
   - Left: query picker — browse `/patches` (split/label/season filters, paginated grid of s2 rgb
     thumbnails with s1 toggle), select a patch → detail drawer (both previews, labels, metadata,
     quality flags, ERA5 "unvalidated", WorldCover "quarantined").
   - Centre: mode selector (query modality × target modality, 4 modes from `/metadata.retrieval_modes`),
     top_k, filters, options; "Run retrieval".
   - Right/results: on 503 INDEX_NOT_BUILT show a designed empty state ("No index yet — the encoder
     hasn't been trained.") plus the returned pipeline trace (validate ✓, others skipped). Result card
     component built against the success schema (ranked list, scores, evidence chips, confidence
     meter, explanation) but rendered only when real results exist.
   - Backend offline → clear banner with the expected URL; no crash.

### Frontend structure

```
frontend/
  package.json, vite.config.ts, tsconfig*.json, index.html, .env.example
  src/
    main.tsx, App.tsx                       # router + AnimatePresence page transitions
    styles/tokens.css, global.css, reset.css
    lib/api.ts                              # typed fetch client, ApiError(code,status,detail)
    lib/types.ts                            # TS types mirroring section 4 exactly
    lib/scroll.ts, lib/gsap.ts, lib/store.ts, lib/useMetadata.ts, lib/reducedMotion.ts
    components/layout/Header.tsx, HudProgress.tsx, CtaFloating.tsx, PageTransition.tsx, Preloader.tsx, Footer.tsx, GridOverlay.tsx
    components/ui/StatusBadge.tsx, Eyebrow.tsx, SplitLines.tsx (line/word reveal helper), Counter.tsx, Button.tsx
    pages/Landing.tsx, pages/Search.tsx, pages/NotFound.tsx
    sections/Hero.tsx, Problem.tsx, Pipeline.tsx, Dataset.tsx, Evaluation.tsx, CtaSection.tsx (+ .module.css)
    three/SceneCanvas.tsx, DotGlobe.tsx, Satellite.tsx, PatchPlane.tsx, shaders/*
    components/search/*                     # PatchBrowser, PatchCard, PatchDrawer, ModeSelector, SearchForm, ResultsPanel, ResultCard, TracePanel, EmptyState, OfflineBanner
```

## 6. File ownership

| Role | Owns |
|---|---|
| backend-data | `backend/pyproject.toml`, `requirements.txt`, `.env.example`, `.venv`, `app/__init__.py`, `app/core/**`, `app/data/**`, `app/preprocessing/**`, `scripts/**`, `tests/` except `tests/test_api*.py` |
| backend-api | `app/main.py`, `app/api/**`, `app/services/**`, `tests/test_api*.py` |
| frontend-foundation | everything in `frontend/` EXCEPT `src/sections/**`, `src/three/**`, `src/pages/Landing.tsx`, `src/pages/Search.tsx`, `src/components/search/**` |
| frontend-landing | `src/pages/Landing.tsx`, `src/sections/**`, `src/three/**` |
| frontend-console | `src/pages/Search.tsx`, `src/components/search/**` |
| orchestrator | `SPEC.md`, `README.md`, `.gitignore` (root) |

Everyone may append to `DECISIONS.md`.

## 7. ML build (v2) — encoder, alignment, evaluation, index, Kaggle fine-tuning

Hardware facts: laptop = Intel i3-7020U (2 cores/4 threads), 7.4 GB RAM, no CUDA GPU. Local work is
CPU-only: preprocessing, frozen feature extraction, small heads. Real fine-tuning runs on Kaggle GPUs.
Local dataset copy (fast): `D:\edi-retrieval\data\ben-ge-8k` (set `EDI_DATASET_ROOT` to it once extracted).
Python venv `backend\.venv` has torch (CPU), torchvision, timm, einops, huggingface_hub, safetensors,
faiss-cpu (if a wheel exists; else exact numpy search), scikit-learn.

### 7.1 Encoder: CROMA-base (primary)
- Weights: Hugging Face `antofuller/CROMA` file `CROMA_base.pt` (mirror `torchgeo/croma`). Download with
  huggingface_hub into `D:\edi-retrieval\models\croma\`. Vendor the model definition from the official
  `use_croma.py` (github.com/antofuller/CROMA) into `backend/app/models/croma.py` with attribution and
  its license header; check the license allows it (record in DECISIONS.md).
- Inputs: S1 2 ch (VV, VH) and S2 12 ch at 120×120, in the band order and normalisation the official code
  expects (read use_croma.py / README; do not guess). The preprocessing cache therefore stores ALL 12 S2
  bands (B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12 or the CROMA order), all bilinear-upsampled to 120.
- Outputs used: per-modality pooled embeddings (s1 encoder → 768-d, s2 encoder → 768-d). CROMA's
  unimodal encoders were trained with cross-modal contrastive alignment, so zero-shot cross-modal
  retrieval is a legitimate baseline ("frozen CROMA").

### 7.2 Artifacts (all under backend/artifacts)
- `cache/s1.npy` (N,2,120,120) float16, `cache/s2.npy` (N,12,120,120) uint16, `cache/index.parquet`
  (row → patch_id, status), `cache/norm_stats.json` (train split only).
- `features/<encoder>/s1.npy`, `s2.npy` float32 (N,D) row-aligned with cache index; `meta.json`
  {encoder, weights_sha256, n, dim, created, torch_version}.
- `runs/<run_id>/` heads checkpoint `heads.pt`, `config.json` (all hyper-params + seed + split name +
  feature encoder), `metrics_val.json`, `log.jsonl`.
- `index/<index_version>/` `{s1,s2}.faiss` (or `.npy`), `ids.json`, `manifest.json` {run_id, encoder,
  split, gallery definition, hashes, built_at}.
- `eval/<run_id>/report.json` + `report.md` (the ONLY source of numbers shown anywhere).

### 7.3 Alignment heads (trained locally on cached features, CPU minutes)
- Heads: per-modality MLP D→512→256 (GELU, dropout 0.1), L2-normalised output.
- Loss: symmetric InfoNCE over S1↔S2 pairs (learnable temperature, init 0.07) with false-negative
  masking: in-batch pairs at the same location (≤1.3 km) are not negatives; plus λ=0.5 × multi-label
  BCE from a shared 19-class label head on the 256-d embeddings (BigEarthNet-19 labels from catalog).
- Train on `grouped_v1` train, early stopping on val cross-modal Recall@10, seeds {0,1,2}.
- Baselines evaluated with the same code: (a) frozen CROMA embeddings (no heads), (b) heads.

### 7.4 Evaluation protocol (scripts/evaluate.py)
- Gallery and queries = grouped_v1 TEST split (exclude patches flagged missing_band_B03 for S2).
- Modes: s1→s1, s1→s2, s2→s1, s2→s2. Same-modal: query itself and same-location patches (≤1.3 km)
  removed from the gallery.
- R1 exact pair (cross-modal only): Recall@1/5/10, MRR.
- R2 semantic (all modes): relevant ⇔ shares ≥1 BEN-19 label; P@K, R@K, F1@K, mAP@K for K∈{5,10,20};
  NDCG@10 with gain = Jaccard(label sets).
- 95% bootstrap CIs (1,000 resamples over queries); mean ± std over seeds; query latency (ms) with and
  without query encoding, CPU, stated hardware.
- Ablation rows: A frozen CROMA; B +heads; C +semantic verification (predicted query labels vs
  candidate GT labels, fused score weight tuned on VAL only); D +context filters are user filters only
  and are NOT part of scored ablations.
- Confidence: logistic regression on [similarity, semantic, rank, margin] fitted on VAL to predict R2
  relevance; report ECE (15 bins) + reliability table on TEST.

### 7.5 Retrieval service
- `app/retrieval/` (index.py, engine.py, verifier.py, confidence.py, explain.py): loads the active index
  manifest + heads + cached features at startup if present. Query by patch_id uses cached features (no
  CNN/ViT forward at request time). Gallery for the live API = all patches with features (not just test),
  query's own patch and same-location patches excluded by default (`exclude_same_location`).
- Search returns the success schema from section 4 with a real trace (ms per stage). Explanation is a
  deterministic template from evidence (similarity, shared labels, predicted labels, confidence) — no LLM.
- Component statuses become `available` only when the corresponding artifact exists.
- New endpoint `GET /api/v1/evaluation` → `{"available": bool, "run_id": str|null, "encoder": str|null,
  "hardware": str|null, "modes": [{"query","target","kind","metrics": {name: {"value","ci_low","ci_high"}}}],
  "ablation": [{"id","label","metrics": {...}}], "confidence": {"ece": float, "bins": [...]}|null}` read
  from `eval/<active run>/report.json`; `available=false` if none. Frontend Evaluation section reads it
  and keeps "not yet measured" for missing values.

### 7.6 Kaggle fine-tuning pipeline (`kaggle/`)
- Dataset: BigEarthNet v2.0 / reBEN (Zenodo record 10891137; ~118 GB total: two archives of ~54 GB and
  ~63 GB + metadata parquet). 549,488 S1/S2 pairs, 19 classes, official train/val/test split.
- LEAKAGE GUARD: BEN-GE-8K is a subset of BigEarthNet v1. Exclude from fine-tuning every reBEN patch whose
  v1 name matches a BEN-GE-8K patch_id, and every patch within 1.3 km of a BEN-GE-8K val/test patch
  (use reBEN metadata; verify which columns exist, e.g. a v1-name column; if none, exclude by
  S2 tile + row/col mapping and document).
- Notebook script `kaggle/reben_finetune.py` + `kernel-metadata.json` (GPU, internet on): stream-download
  the archives, extract only a configurable subset (default 120k train pairs + 10k val) into compact
  uint16/float16 shards on local scratch, fine-tune CROMA-base (last N=4 blocks unfrozen per encoder or
  LoRA r=16; AMP; batch 96; InfoNCE + BCE as 7.3; cosine LR; 8 epochs), checkpoint every epoch to
  /kaggle/working (resumable across sessions), log to jsonl, export `croma_base_reben_ft.pt` (<1 GB).
- Must run end-to-end in a local dry-run mode (`--dry-run`) on a tiny synthetic tar so it can be tested
  without Kaggle. Do NOT push to Kaggle (needs the user's token; orchestrator does it).

### 7.8 Visual explanations + faithfulness (v3)
Goal: show WHICH image regions drove a query↔candidate match, and MEASURE whether those maps are faithful.
- Live model = concatenated frozen | fine-tuned CROMA-base embeddings (`features/croma_concat_frozen_ft`, heads run
  `croma_concat_frozen_ft_heads_s0_20261122T045054`, index `croma_concat_v1`). Explanations must use exactly this
  model: frozen encoder (BEN-GE norm stats, `cache/norm_stats.json`) + fine-tuned encoder
  (`models/croma_reben_ft/croma_base_reben_ft_ep8.pt`, reBEN stats `models/croma_reben_ft/norm_stats_reben.json`),
  per-encoder L2-normalise, concat, run the modality's projection head → 256-d; score = cosine(query, candidate).
  Inputs come from the preprocessing cache (`cache/s1.npy`, `cache/s2.npy`) by patch row. CPU only.
- Methods (`app/explainability/saliency.py`), each returning a (120,120) map per side (query and candidate):
  1. `gradxinput`: |∂score/∂x · x| summed over bands (one backward pass).
  2. `integrated_gradients`: 16 steps from a per-band "mean image" baseline (normalised value of the train mean).
  3. `occlusion`: slide a 20×20 px patch (stride 20 → 6×6 grid) replaced by the baseline; map = score drop.
  4. `random`: uniform noise map (baseline for faithfulness only, never shown in the UI).
- Faithfulness (`app/explainability/faithfulness.py`): deletion and insertion curves (Petsiuk et al., RISE): order
  pixels by saliency (in 20 steps of 5 % of pixels), progressively replace with the baseline (deletion) or reveal on
  top of the baseline (insertion), record the score; AUC of the score normalised by the unperturbed score.
  Lower deletion-AUC and higher insertion-AUC = more faithful. Perturb one side at a time (candidate side reported
  as headline; query side also reported).
- `scripts/eval_explanations.py`: N cross-modal TEST pairs (default 60: 30 s1→s2 + 30 s2→s1; the true counterpart
  and the top-1 retrieved candidate if different), all 4 methods, deletion/insertion AUC mean ± 95 % bootstrap CI,
  paired comparison vs `random`; batched forward passes; resumable; writes `artifacts/eval/explanations_<id>/
  report.{json,md}` + a few example PNGs. Must state hardware and runtime.
- API: `POST /api/v1/explain` body `{"query": {"patch_id", "modality"}, "candidate": {"patch_id", "modality"},
  "method": "gradxinput"|"integrated_gradients"|"occlusion" (default "integrated_gradients")}` →
  `{"method", "score": float, "query": {"heatmap_png": "data:image/png;base64,...", "overlay_png": "...",
  "top_regions": [{"row","col","share"}]}, "candidate": {same}, "faithfulness": {"deletion_auc", "insertion_auc"} |
  null (computed for this pair only when "with_faithfulness": true), "runtime_ms", "note": str}`; 503
  `EXPLAINER_UNAVAILABLE` if models/cache missing; 404 for unknown patches. Model objects load lazily on first call and
  are cached. Overlays: heatmap (perceptually uniform colormap, no rainbow) alpha-blended over the same preview the
  console shows (S1 composite / S2 RGB).
- Status: component `explainer` note mentions visual explanations available + the method list.
- Frontend: ResultCard gets an "Explain match" button → a panel/modal (Framer Motion) showing query and candidate
  overlays side by side with a method switch (IG default, Grad×Input, Occlusion), the score, a one-line plain-language
  reading ("Bright areas raised the match score the most"), the faithfulness numbers from
  `GET /api/v1/evaluation` → `explanations` block if present (else omit), loading (~seconds) and error states.
  Keyboard accessible; Esc closes.
- `GET /api/v1/evaluation` gains an optional `explanations` block read from the newest
  `eval/explanations_*/report.json`: `{"run_id", "n_pairs", "methods": [{"method", "deletion_auc": {value, ci_low,
  ci_high}, "insertion_auc": {...}}]}`.

### 7.9 Natural-language query (v4) — offline keyword parser + LLM planner
Text → validated structured plan → existing retrieval tools. The LLM only produces the plan; every score/label still
comes from the measured pipeline. It is an ADDITIONAL input; image (patch) search is unchanged.
- Plan schema (pydantic, `app/nlq/schema.py`): `{"target_modality": "s1"|"s2"|null, "include_classes": [BEN19 names],
  "exclude_classes": [BEN19 names], "season": ["winter"|"spring"|"summer"|"autumn"], "region": {"name": str,
  "lat_min","lat_max","lon_min","lon_max"} | null, "top_k": 1..50 (default 10), "similar_to_patch_id": str|null,
  "unmatched_terms": [str], "parser": "llm"|"keyword", "summary": str}`. Validation rejects anything outside the 19
  official class names, 4 seasons, 2 modalities; region boxes must lie inside the dataset's lat/lon range
  (lat 36.9–67.8, lon −9.0–31.5) — a known-country gazetteer (`app/nlq/gazetteer.py`: the 10 BigEarthNet countries
  Austria, Belgium, Finland, Ireland, Kosovo, Lithuania, Luxembourg, Portugal, Serbia, Switzerland with approximate
  bounding boxes; mark them as approximate in code comments).
- Keyword parser (`app/nlq/keyword.py`, offline, deterministic): synonym dictionary → BEN-19 classes (e.g. crop/
  farmland/field/agriculture → Arable land; forest/woods → the forest classes by qualifier conifer/broadleaf/mixed,
  default all three; river/lake/reservoir → Inland waters; sea/coast/ocean → Marine waters; town/city/urban/buildings
  → Urban fabric; industrial/factory/port → Industrial or commercial units; wetland/marsh/bog → Inland wetlands; beach/
  dune → Beaches, dunes, sands; vineyard/orchard/olive → Permanent crops; pasture/meadow/grazing → Pastures; shrub/scrub
  → Transitional woodland, shrub; heath/moor → Moors, heathland and sclerophyllous vegetation; grassland → Natural
  grassland and sparsely vegetated areas), negation ("no water", "without urban", "except forest") → exclude_classes,
  seasons + months, modality words (SAR/radar/Sentinel-1 → s1; optical/RGB/Sentinel-2/colour → s2), "top N", gazetteer
  countries; lowercase, punctuation-insensitive, simple plural stripping; every unrecognised content word → unmatched_terms.
- LLM parser (`app/nlq/llm.py`): official `anthropic` Python SDK (install into the venv). Use
  `client.beta.messages.parse(model=settings.llm_model, max_tokens=2048, output_format=<pydantic plan model without
  parser/summary fields or with them>, output_config={"effort": "low"}, betas=["server-side-fallback-2026-07-01"],
  fallbacks="default", system=<instructions listing the 19 classes, seasons, modalities, gazetteer, "map to the closest
  class and put anything you could not map into unmatched_terms; never invent classes">, messages=[user text])`; read
  `response.parsed_output`. If the installed SDK rejects `fallbacks`/`betas` on parse, fall back to
  `client.messages.parse(...)` without them (log once). Check `response.stop_reason == "refusal"` before using output.
  Settings: `EDI_LLM_MODEL` (default `claude-opus-5-5`), `EDI_LLM_ENABLED` (default true), API key from
  `ANTHROPIC_API_KEY` (standard SDK env var; may be set in backend/.env — never logged, never returned). Timeout 30 s,
  max_retries 2. Error handling: catch `anthropic.RateLimitError`, `anthropic.APIStatusError`,
  `anthropic.APIConnectionError` (most specific first) and pydantic validation errors → fall back to the keyword parser
  and report `parser="keyword"` with a `fallback_reason`. The LLM output is ALWAYS re-validated by our schema.
- Execution (`app/nlq/execute.py`): if `similar_to_patch_id` → normal image retrieval (engine.search) with the plan's
  filters/target modality; else label search: candidates = patches of the target modality (default s2) passing
  season/region filters; score = mean of the model-predicted probabilities (index `label_probs_<mod>.npy`) for
  include_classes, minus the max predicted probability of any exclude_class (or a hard filter if prob > 0.5); rank;
  return the SAME result card schema as search (scores.similarity = label score, scores.semantic = null, confidence =
  null with note "not calibrated for text queries", evidence.predicted_query_labels = null, explanation = template
  "Model predicts <classes with probs> for this patch").
- API: `POST /api/v1/nlq/parse` `{"text": str (1..300 chars)}` → plan (+ `fallback_reason`); `POST /api/v1/nlq/search`
  `{"plan": <plan, possibly edited by the user>}` → `{"plan", "results": [...same as search...], "n_candidates",
  "trace": {"stages": [{"name": "plan"|"filter"|"rank"|"explain", ...}]}}`. `GET /metadata` → component
  `nl_query` {status available, note: "keyword parser always; LLM <model> available|not configured"}.
- Evaluation (`scripts/eval_nlq.py`): 30 hand-written test sentences in `backend/tests/data/nlq_cases.json` with
  expected plans (classes, exclusions, season, modality, region); report per-parser exact-field accuracy; for label
  search, precision@10 that results' catalog labels contain ALL include_classes and none of exclude_classes, on the
  grouped TEST split only. LLM part runs only if a key is configured; otherwise reported as "not run".
- Frontend: console gets an input-mode switch "Pick a patch | Describe it"; text box → parse → editable chips
  (modality, season, region, include/exclude classes; remove/add from the 19-class list) → "Search" → results in the
  existing ResultsPanel (ResultCard handles null confidence by hiding the meter and showing "Text query — confidence
  not calibrated"); shows which parser was used and unmatched terms ("Not understood: …"). Combined mode: when a patch
  is selected, the text box acts as refinement (filters) and sets similar_to_patch_id.

### 7.10 GeoTIFF upload query (v5)
`POST /api/v1/retrieval/search/upload` (multipart) replaces the 501. Form fields: `files` (1..13 files, each
≤ 20 MB, .tif/.tiff only), `target_modality` (s1|s2), `top_k` (1..50, default 10), optional JSON `filters`/`options`
(same as search). Accepted inputs (`app/upload/reader.py`, tifffile + GeoTIFF tags, no GDAL):
- one multi-band GeoTIFF: 2 bands → S1 (VV, VH; float; if values look linear (all ≥ 0, median < 1) convert to dB
  10·log10 with a floor; band order VV,VH assumed and stated in the response); 12 bands → S2 in CROMA order
  B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12; 13 bands → S2 with B10 at index 10 dropped (standard L1C/L2A
  order B01..B12 incl. B8A after B08 — document the assumed order);
- several single-band files whose names end with `_VV`/`_VH` or `_B01`…`_B12`/`_B8A` (BigEarthNet / BEN-GE naming)
  → assembled by band name; missing bands → 422 listing them.
- Pixel size from ModelPixelScaleTag: 10 m bands at 10 m; 20 m / 60 m single-band files are bilinear-upsampled to the
  10 m grid exactly like app/preprocessing/sentinel2.py does; multi-band files must share one grid (if pixel size ≠ 10 m,
  resample to 10 m). Then centre-crop to 120×120 (reject if smaller than 120×120 after resampling, 422 with the size).
- Reject (422 `UNSUPPORTED_IMAGE`, human-readable message saying what is expected): non-TIFF, 1/3/4-band images,
  uint8 RGB, NaN-only, wrong value ranges (S2 must look like reflectance×10000: max > 100; S1 dB mostly in −50..+10).
- Encoding: reuse `app/explainability/model.LiveModel` (already proven identical to the live index) to produce the 256-d
  embedding for the uploaded modality; the uploaded image is preprocessed with the SAME normalisation as dataset patches
  (frozen: cache/norm_stats.json; fine-tuned: reBEN stats). Model objects shared with the explainer (lazy, cached, lock).
- Search: same engine path as patch queries (new engine method `search_vector(query_vec, query_modality, ...)`
  refactored out of `search`, no behaviour change for patch queries); semantic verification uses the label head on the
  uploaded embedding; same-location exclusion is skipped (no location) unless the upload carries a CRS + geotransform,
  in which case its centre lat/lon is computed (pyproj) and reported.
- Duplicate check: compare the preprocessed 120×120 arrays against the cache (exact or max-abs-diff < 1e-3 after
  same preprocessing, using a fast hash of the uint16/float16 arrays + direct compare) → `matched_dataset_patch_id`.
- Response: the normal search success schema + `upload`: `{"detected_modality", "bands", "assumptions": [str],
  "original_shape", "pixel_size_m", "cropped": bool, "centre_lat_lon": [lat, lon]|null,
  "matched_dataset_patch_id": str|null}`; trace stage `validate` notes the checks, `encode` has real ms.
- Uploaded bytes are processed in memory/temp dir and deleted; never written into artifacts or data.
- Tests: synthetic GeoTIFFs written with tifffile (with ModelPixelScale/Tiepoint tags): multi-band S1/S2, per-band
  files incl. 20/60 m, linear-to-dB, too small, RGB uint8 rejected, wrong band count; plus a dataset-marked test that
  uploads a real BEN-GE patch's S1 files and checks its S2 counterpart is at rank 1 with exclude_same_location false.

### 7.7 v2 ownership
| Role | Owns |
|---|---|
| ml-encoder | `app/models/**`, `app/preprocessing/sentinel2.py` (12-band support), `scripts/build_cache.py`, `scripts/compute_norm_stats.py`, `scripts/download_weights.py`, `scripts/extract_features.py`, `tests/test_models*.py` |
| ml-train-eval | `app/training/**`, `app/evaluation/**`, `app/retrieval/**`, `scripts/train_heads.py`, `scripts/evaluate.py`, `scripts/build_index.py`, `tests/test_train*.py`, `tests/test_eval*.py`, `tests/test_retrieval*.py` |
| ml-kaggle | `kaggle/**` |
| integration | `app/api/**`, `app/services/**`, `app/main.py`, `tests/test_api*.py`, frontend `src/lib/types.ts`, `src/lib/api.ts`, `src/sections/Evaluation*` |
