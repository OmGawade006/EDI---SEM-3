# Provenance of the epoch-8 weights: did the training run use the S1 clip fix?

Weights: models/croma_reben_ft/croma_base_reben_ft_ep8.pt, exported from ckpt/ckpt_last.pt (sidecar: epoch 8, step 10000).

Verdict: USED THE FIX (high confidence, not cryptographically proven).

Evidence
- The only completed run of kernel omgawade007/edi-croma-reben-finetune started 2026-11-21 22:14 (`kaggle kernels list --mine`
  lastRunTime) and the log (models/croma_reben_ft/edi-croma-reben-finetune.log) starts at 22:14:09 and runs ~13,630 s. Status: COMPLETE.
  A later push would have started a new run and moved lastRunTime; it did not move, so the latest saved version is the version that ran.
- `kaggle kernels pull omgawade007/edi-croma-reben-finetune` (latest version) contains clip_s1 (S1_CLIP_DB, lines ~797-806), applied in
  to_croma_inputs (line 826) and compute_norm_stats (line 864). It is content-identical to kaggle/_push/kernel/reben_finetune.py
  (line-ending differences only). It still has the old gap_mean_recall@10 best-epoch selection, consistent with the logged run
  exporting epoch 1 (run-1 sidecar best_epoch 1), i.e. it is not the later v2 code.
- Pulled source differs from kaggle/reben_finetune.py (working copy) only in head_mean_recall@10 selection and KAGGLE_ARGS.

Contradicting / unresolved
- DECISIONS.md (verifier entry) says kaggle/_push/kernel/reben_finetune.py was a stale copy without the fix. The file now has the fix
  (mtime 02:57, after kernel-metadata.json 01:59). Local mtimes and the Kaggle clock cannot be ordered reliably, so the local
  timeline alone cannot show whether the push preceded the refresh. The Kaggle-side source is the stronger evidence.
- Nothing in the log, metrics.jsonl, sidecars, norm_stats_reben.json or ckpt cfg records a script hash or any clip marker, so the
  check cannot be made from run artifacts. Kaggle's CLI has no version-number listing.

Residual risk: if the Kaggle UI "Versions" tab shows the run's version was created before the clip edit (and a later no-run
edit/save changed the latest source), the verdict flips. Confirm there if it matters.
