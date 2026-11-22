"""Deterministic, template-based explanations (no LLM). Same inputs always give the same text."""

from __future__ import annotations

from typing import Sequence

MODALITY_NAMES = {"s1": "Sentinel-1 SAR", "s2": "Sentinel-2 optical"}


def _join(items: Sequence[str], limit: int = 3) -> str:
    items = list(items)
    shown = items[:limit]
    text = ", ".join(shown)
    if len(items) > limit:
        text += f" (+{len(items) - limit} more)"
    return text


def explain_result(
    *,
    rank: int,
    query_modality: str,
    target_modality: str,
    similarity: float,
    semantic: float | None,
    shared_labels: Sequence[str],
    predicted_query_labels: Sequence[str] | None,
    p_relevant: float | None,
    calibrated: bool,
    distance_km: float | None = None,
) -> str:
    """One-paragraph explanation built only from the supplied evidence."""
    kind = "cross-modal" if query_modality != target_modality else "same-modal"
    parts = [
        f"Rank {rank}: {kind} match ({MODALITY_NAMES.get(query_modality, query_modality)} query to "
        f"{MODALITY_NAMES.get(target_modality, target_modality)}) with embedding similarity {similarity:.3f}."
    ]
    if shared_labels:
        parts.append(f"Shares land-cover labels: {_join(shared_labels)}.")
    else:
        parts.append("No shared land-cover label with the query.")
    if predicted_query_labels is not None:
        if predicted_query_labels:
            parts.append(f"The model predicts the query as: {_join(predicted_query_labels)}.")
        else:
            parts.append("The model predicted no label above the 0.5 threshold for the query.")
    if semantic is not None:
        parts.append(f"Semantic agreement {semantic:.2f} (soft-Jaccard of predicted vs candidate labels).")
    if distance_km is not None:
        parts.append(f"Located {distance_km:.1f} km from the query.")
    if p_relevant is not None:
        tag = "calibrated on the validation split" if calibrated else "uncalibrated"
        parts.append(f"Estimated probability of being relevant: {p_relevant:.0%} ({tag}).")
    return " ".join(parts)
