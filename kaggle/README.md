# Fine-tuning CROMA-base on BigEarthNet v2.0 (reBEN) on Kaggle

Goal: a CROMA-base S1/S2 encoder pair fine-tuned for cross-modal retrieval on a large public dataset
(reBEN: 549,488 Sentinel-1/Sentinel-2 pairs, 19 classes, official train/val/test split), **without ever
training on BEN-GE-8K patches or their neighbours** (BEN-GE-8K is a subset of BigEarthNet v1; reBEN re-processes the same scenes).

Nothing here has been run on Kaggle yet. Everything marked "estimate" below is an estimate, not a measurement.
The script prints real throughput numbers in the first minutes; trust those over this file.

## Files

| File | Purpose |
|---|---|
| `reben_finetune.py` | Single-file Kaggle script: select, stream-extract, fine-tune, export. `--dry-run` runs everything on a synthetic tiny archive on CPU. |
| `kernel-metadata.json` | GPU + internet script kernel. Replace `<KAGGLE_USERNAME>` (twice). |
| `benge_exclusion.py` | Builds `benge_exclusion.json` (reBEN patch ids to exclude) from BEN-GE-8K meta + `grouped_v1` split. Run locally. |
| `benge_exclusion.json` | Output of the above for this project (23,312 ids, built from the real reBEN `metadata.parquet`). |
| `tests/` | `pytest kaggle/tests` (15 tests). |

## What was verified about the data (probed from the real Zenodo record 10891137, v2.0.0, CDLA-Permissive-1.0)

* Files: `BigEarthNet-S1.tar.zst` 54,439,153,171 B, `BigEarthNet-S2.tar.zst` 63,251,710,377 B (117.7 GB together),
  `metadata.parquet` 3.6 MB (md5 `55687065...`, matched), `metadata_for_patches_with_snow_cloud_or_shadow.parquet`, `Reference_Maps.tar.zst`.
  The two big files are **tar archives compressed with zstd**, uncompressed tars inside (TIFFs are not compressed).
  The server answers `Range` requests with `206`, so a dropped connection resumes at the same byte.
* Member layout (read from the first members of both archives):
  `BigEarthNet-S2/<scene>/<patch_id>/<patch_id>_<BAND>.tif` and `BigEarthNet-S1/<scene>/<s1_name>/<s1_name>_{VV,VH}.tif`.
  S2: uint16, B02/B03/B04/B08 120x120, B05/B06/B07/B8A/B11/B12 60x60, B01/B09 20x20 (no B10). S1: float32 120x120 in dB.
* `metadata.parquet` (480,038 rows; train 237,871 / validation 122,342 / test 119,825): `patch_id`, `labels` (list of the 19 class names),
  `split`, `country`, `s1_name`, `s2v1_name`, `contains_seasonal_snow`, `contains_cloud_or_shadow`.
  * `s2v1_name` **is the BigEarthNet v1 patch name**, in exactly the BEN-GE-8K `patch_id` format (including the dropped leading zero of the
    time, e.g. `...T94029_...`). 6,275 of the 8,000 BEN-GE-8K patches are found by exact name; the other 1,725 are in the
    snow/cloud/shadow-filtered part that is not in this parquet (they are not trainable anyway).
  * `s1_name` links each S2 patch to its S1 patch (S1 archive member folder = `s1_name`).
  * There is no lat/lon column, see "Leakage guard".

## Leakage guard (what is excluded and how)

`benge_exclusion.py` excludes every reBEN patch that is
1. a v1 name match of any BEN-GE-8K patch (all 8,000, any split): **6,275 patches**, or
2. within 1.3 km of the centre of a BEN-GE-8K `grouped_v1` val or test patch (1,600 guarded patches): this also catches the same footprint on
   other acquisition dates and the edge neighbours: **18,301 patches, 17,037 of them not caught by name**.

Total **23,312** patch ids. reBEN has no coordinates, so positions are reconstructed from the patch name
(`..._<tile>_<i>_<j>`, 1200 m grid per tile). Empirically (all 8,000 BEN-GE-8K patches, per-tile spread <= 0.8 m) `i` runs east and `j` runs
south: `E = x0 + (i+.5)*1200`, `N = y0 - (j+.5)*1200` in the tile's UTM zone; the tile origin `(x0, y0)` is derived from the BEN-GE-8K patches of
that tile. All 54 reBEN tiles contain BEN-GE-8K patches, so every reBEN patch could be positioned, including patches of an overlapping neighbour tile
(they are compared by true position, not by tile). The tile-origin estimate is accurate to < 1 m. If a future reBEN version adds tiles without any BEN-GE-8K
patch, those cannot be positioned and are reported in `stats.n_reben_patches_unpositioned`.
A test on real data (`test_real_inputs_consistency`) asserts that every name-matched guarded patch is also caught by the proximity rule.
The training script refuses to run without the list (override: `--allow-no-exclusion`, only for experiments that are never evaluated on BEN-GE-8K).
For a stricter list that also guards BEN-GE train locations: `--guard train,val,test`.

## Step by step

### 0. Local (laptop), once
```powershell
cd D:\edi-retrieval
backend\.venv\Scripts\python.exe kaggle\benge_exclusion.py `
  --benge-meta data\ben-ge-8k\ben-ge-8k_meta.csv `
  --splits-dir backend\artifacts\splits\grouped_v1 `
  --reben-metadata kaggle\_research\metadata.parquet --download `
  --out kaggle\benge_exclusion.json
backend\.venv\Scripts\python.exe -m pytest kaggle\tests -q
backend\.venv\Scripts\python.exe kaggle\reben_finetune.py --dry-run     # ~15 s on the laptop CPU
```

### 1. Kaggle account (user action)
Phone-verify the account (needed for GPU and internet). Create an API token (Settings > API) for the CLI; the token is a secret, never commit it.

### 2. Upload the exclusion list as a private dataset
```
mkdir kaggle_upload\edi-benge-exclusion ; copy kaggle\benge_exclusion.json kaggle_upload\edi-benge-exclusion\
kaggle datasets init -p kaggle_upload\edi-benge-exclusion      (edit dataset-metadata.json: id <KAGGLE_USERNAME>/edi-benge-exclusion, title "edi benge exclusion")
kaggle datasets create -p kaggle_upload\edi-benge-exclusion
```
The kernel finds it automatically at `/kaggle/input/*/benge_exclusion.json` (path differs by Kaggle version, the script globs).

### 3. Push and run the kernel
Edit `kernel-metadata.json` (`<KAGGLE_USERNAME>`), then `kaggle kernels push -p kaggle`. In the Kaggle UI pick accelerator **GPU T4 x2** (the script uses one GPU)
or **P100**. Kaggle script kernels get no command line: put options into the `KAGGLE_ARGS` list near the bottom of `reben_finetune.py`
(for example `["--subset-train", "60000"]`).
Pretrained weights come from Hugging Face `antofuller/CROMA/CROMA_base.pt` (public, MIT, ~1.7 GB), downloaded by the script (internet is on).

### 4. Retrieve results
Outputs in `/kaggle/working` (downloaded with `kaggle kernels output <user>/edi-croma-reben-finetune -p out`):
`croma_base_reben_ft.pt` (~0.55 GB fp32, official CROMA layout), `croma_base_reben_ft.pt.json` (norm stats, metrics, provenance, leakage-guard hash),
`metrics.jsonl`, `norm_stats_reben.json`, `selection_stats.json`, `ckpt/`.
Load locally with `app.models.croma.load_croma("base", weights_path=...)`.
**Important integration note:** the fine-tuned encoder was trained with the *reBEN* per-channel statistics stored in the `.json` sidecar
(`norm_stats`), not with the BEN-GE-8K `norm_stats.json`. Re-extract features for the fine-tuned encoder with those statistics.

### Resuming
* Inside one session: re-run the kernel with `--resume` (or `--time-budget-hours 8.5` to stop cleanly before the session limit; a checkpoint is also
  written every 1,500 steps and at every epoch end; resume is exact to the batch).
* New session: add the previous kernel run as `kernel_sources` and use `--resume-from /kaggle/input/<kernel-slug>`; the shards on scratch do not survive a session,
  so extraction repeats (it is restartable and skips nothing from a previous session), the selection is deterministic (seed 42) as long as `--subset-*` are unchanged.
  The script aborts if the checkpoint's config (including the selection hash) differs from the current run.

## What the script does (defaults follow SPEC 7.6)

* Subset: 120,000 train + 10,000 val pairs from reBEN's official train / validation splits, minus excluded and unlabeled patches, seeded random.
  Test split is never touched.
* Storage on scratch (`/kaggle/temp` or `/tmp`): native resolution, float16 S1 + uint16 S2 (10 m, 20 m, 60 m groups): **218 kB per pair, 28 GB for 130k pairs.**
  The script checks free space and shrinks `--subset-train` (loudly) if it does not fit; set `--no-auto-shrink` to fail instead.
  `/kaggle/working` (20 GB cap) only receives checkpoints and outputs.
* Download/extract: the S1 and S2 archives are streamed **concurrently** (two threads), zstd-decoded and tar-parsed on the fly; only members of selected
  patches are decoded; resume after a dropped connection is a `Range` reconnect at the same compressed byte; a hard stream error restarts the pass and skips finished patches.
  Both archives are read in full (selected patches are spread over the whole archive), then the pass stops as soon as the last wanted patch is written.
* Model: official CROMA-base unimodal encoders (S1: 6 blocks, S2: 12 blocks, dim 768) + GAP FFNs; last 4 blocks of each encoder + final norms + GAP FFNs +
  heads trainable (`--unfreeze-blocks 4`, 57M of 137M parameters) or LoRA on every attention/FFN linear (`--lora-r 16`, merged at export).
* Loss: symmetric InfoNCE (learnable temperature, init 0.07) on 256-d projection heads with in-batch false-negative masking (same footprint on another date or
  edge-adjacent patch in the same tile is not a negative) + 0.5 x multi-label BCE (19 classes). AdamW (encoder lr 5e-5, heads 1e-3), 300 warm-up steps, cosine,
  AMP fp16, grad clip 1.0, batch 96, 8 epochs, flip/rot90 augmentation applied identically to S1 and S2.
* Validation each epoch (10k pairs): exact-pair Recall@1/10 and MRR of the raw 768-d CROMA embeddings (this is what the exported encoder provides; the backend
  trains its own heads on them) and of the 256-d heads, val loss, label micro-F1. **Epoch 0 = the pretrained encoders before fine-tuning on the same val
  pairs**, so the report contains a real before/after. The exported weights are those of the best epoch by raw-embedding mean Recall@10.
  Note: reBEN val contains neighbouring patches of the same scenes, so exact-pair recall is mildly pessimistic; the project's own evaluation on `grouped_v1` test remains the headline.

## Time estimates (ESTIMATES, not measurements)

Assumptions: Kaggle GPU T4 (16 GB, fp16 ~ 65 TFLOPs peak, assume 15-20 effective) or P100; 4 CPU cores; Zenodo sustained throughput from Kaggle's data centre: **unknown**.
The only throughput measured so far is from the author's home laptop to Zenodo, **0.9 MB/s** (60 MB range request, laptop busy with other jobs): that is not
representative of Kaggle, but it shows Zenodo can be slow. At 0.9 MB/s the 117.7 GB would take ~36 h, which does not fit a session. Decide after the first
5 minutes of the kernel: the script logs MB/s and an ETA for each archive every 30 s.

| Stage | Assumption | Estimate |
|---|---|---|
| Download + extract, both archives in parallel (117.7 GB) | 30 MB/s per stream | ~35-45 min (S2 is the longer one) |
| | 10 MB/s per stream | ~1.8 h |
| | 3 MB/s per stream | ~5.8 h (too long, use a smaller dataset source) |
| zstd decode + tar parse + TIFF decode of 130k pairs | CPU-bound, overlaps the download | < 20 min, hidden behind the download |
| Pretrained weights (1.7 GB from HF) | | 1-3 min |
| Normalisation stats (2,000 train pairs) | | < 1 min |
| One epoch of 120k pairs, T4, batch 96, AMP, 4 blocks unfrozen | ~110 GFLOP per pair, 120-200 pairs/s | 10-17 min |
| 8 epochs + 8 validation passes (10k pairs fwd only) + checkpoints | | ~1.5-2.5 h |
| Same on P100 (no fp16 tensor cores) | 50-90 pairs/s | ~3-5 h |
| **Whole run on T4, if download is >= 30 MB/s** | | **~2.5-3.5 h**, well inside a 9-12 h session |

Kaggle GPU quota (about 30 h per week at the time of writing, check your account) and per-session limits apply. A smaller smoke run for a first try:
`--subset-train 20000 --subset-val 2000 --epochs 2` (4.4 GB of shards, the full archives are still streamed, so download time does not shrink much).

Only the **download time is a real unknown**: if it is bad, options are (a) look for a faster mirror of BigEarthNet v2.0 (for example a Hugging Face copy or a
Kaggle dataset; not verified here, and the archive layout must then match, otherwise the extractor needs adapting), or (b) fine-tune on BEN-GE-8K-like local data only,
which is much smaller but can not be done on the laptop in reasonable time.

## Troubleshooting

* `no BEN-GE-8K exclusion list found`: attach the dataset from step 2, or pass `--exclusion path`.
* CUDA out of memory: `--batch-size 64` (InfoNCE gets fewer negatives) or `--unfreeze-blocks 2`.
* Disk full: lower `--subset-train`; shards are deleted with the session.
* `--resume: checkpoint config differs`: the checkpoint belongs to a different `--epochs/--batch-size/--lr/--unfreeze-blocks/--lora-r/--seed`/selection. Use the same flags.
* Zenodo returns `429` or resets: the stream reconnects with exponential back-off up to 15 times per read; the pass then restarts (up to `--max-restarts`).

## Second benchmark (reBEN test subset)

| File | Purpose |
|---|---|
| `reben_test_embed.py` | Self-contained kernel: embeds a seeded 20k subset of the reBEN TEST split with frozen CROMA_base and the epoch-8 fine-tuned model (`--dry-run` for a CPU smoke test, `--verify-only` to check the model rebuild locally). |
| `reben_test_kernel-metadata.json` | Metadata for `omgawade007/edi-reben-test-embed` (stage it as `kernel-metadata.json` next to the script). |
| `benge_exclusion_all.json` | `benge_exclusion.py --guard all`: guards ALL BEN-GE-8K patches (train+val+test); needed for this benchmark. |

Evaluate locally with `backend/scripts/evaluate_reben.py`.
