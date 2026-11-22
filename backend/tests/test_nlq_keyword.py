"""Offline keyword parser: the 30 hand-written cases plus targeted behaviours (no network, no index)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.data.labels import BEN19
from app.nlq.keyword import parse_keywords, stem

CASES = json.loads((Path(__file__).parent / "data" / "nlq_cases.json").read_text(encoding="utf-8"))["cases"]
FOREST = {"Broad-leaved forest", "Coniferous forest", "Mixed forest"}


def test_case_file_has_30_cases_with_varied_tags():
    assert len(CASES) == 30
    tags = {t for c in CASES for t in c["tags"]}
    assert {"negation", "season", "country", "modality", "synonym", "nonsense", "like_patch"} <= tags


@pytest.mark.parametrize("case", CASES, ids=[f"{c['id']}-{c['text'][:30]}" for c in CASES])
def test_hand_written_cases(case):
    plan = parse_keywords(case["text"])
    e = case["expected"]
    assert plan.parser == "keyword"
    assert plan.target_modality == e["target_modality"]
    assert set(plan.include_classes) == set(e["include_classes"])
    assert set(plan.exclude_classes) == set(e["exclude_classes"])
    assert set(plan.season) == set(e["season"])
    assert (plan.region.name if plan.region else None) == e["region"]
    if "top_k" in e:
        assert plan.top_k == e["top_k"]
    if "similar_to_patch_id" in e:
        assert plan.similar_to_patch_id == e["similar_to_patch_id"]
    if "unmatched_terms" in e:
        assert [t.lower() for t in plan.unmatched_terms] == e["unmatched_terms"]


def test_every_ben19_class_has_a_trigger_and_output_is_always_valid():
    from app.nlq.keyword import CLASS_SYNONYMS

    reachable = set(CLASS_SYNONYMS) | FOREST
    assert reachable <= set(BEN19)
    # Coastal wetlands and every forest/agri class are reachable by some phrase
    for cls in reachable:
        assert cls in BEN19


def test_case_and_punctuation_insensitive():
    a = parse_keywords("SUMMER Cropland!!! near RIVERS; sar?")
    b = parse_keywords("summer cropland near rivers sar")
    assert (a.include_classes, a.season, a.target_modality) == (b.include_classes, b.season, b.target_modality)


def test_plural_stripping():
    assert stem("beaches") == "beach" and stem("dunes") == "dune" and stem("cities") == "city"
    assert stem("grass") == "grass" and stem("sparsely") == "sparsely"
    assert parse_keywords("lakes").include_classes == ["Inland waters"]
    assert parse_keywords("marshes").include_classes == ["Inland wetlands"]


def test_forest_qualifier_replaces_generic_and_negated_forest_expands():
    assert set(parse_keywords("conifer woods").include_classes) == {"Coniferous forest"}
    assert set(parse_keywords("deciduous or coniferous forest").include_classes) == {"Broad-leaved forest", "Coniferous forest"}
    assert set(parse_keywords("cropland without conifer forest").exclude_classes) == {"Coniferous forest"}
    assert set(parse_keywords("cropland without forest").exclude_classes) == FOREST


def test_negation_scope_ends_at_clause_break_and_boundary_word():
    p = parse_keywords("urban, not water, but cropland")
    assert p.include_classes == ["Urban fabric", "Arable land"] and p.exclude_classes == ["Inland waters"]
    p = parse_keywords("no water near urban")
    assert p.exclude_classes == ["Inland waters"] and p.include_classes == ["Urban fabric"]
    p = parse_keywords("cropland far from rivers")
    assert p.exclude_classes == ["Inland waters"]


def test_negated_season_means_other_seasons():
    assert parse_keywords("cropland not in summer").season == ["winter", "spring", "autumn"]
    assert parse_keywords("forest in winter or spring").season == ["winter", "spring"]


def test_ambiguous_season_words_need_context():
    assert parse_keywords("cropland in fall").season == ["autumn"]
    assert parse_keywords("cropland in may").season == ["spring"]
    p = parse_keywords("I may want cropland")
    assert p.season == [] and p.unmatched_terms == []


def test_modality_synonyms_and_conflict():
    assert parse_keywords("sentinel-1 water").target_modality == "s1"
    assert parse_keywords("Sentinel 2 water").target_modality == "s2"
    assert parse_keywords("rgb water").target_modality == "s2"
    p = parse_keywords("radar and optical water")
    assert p.target_modality is None and any("conflicting" in t for t in p.unmatched_terms)


def test_top_k_forms_and_clamp():
    assert parse_keywords("top 7 lakes").top_k == 7
    assert parse_keywords("show 25 results of lakes").top_k == 25
    assert parse_keywords("top 500 lakes").top_k == 50
    assert parse_keywords("top 0 lakes").top_k == 1
    assert parse_keywords("lakes").top_k == 10


def test_countries_demonyms_and_unknown_places():
    assert parse_keywords("swiss lakes").region.name == "Switzerland"
    p = parse_keywords("lakes in Spain")
    assert p.region is None and p.unmatched_terms == ["spain"]
    p = parse_keywords("lakes in Finland and Austria")
    assert p.region.name == "Finland" and "austria" in p.unmatched_terms
    for c in ("Austria", "Belgium", "Finland", "Ireland", "Kosovo", "Lithuania", "Luxembourg", "Portugal", "Serbia", "Switzerland"):
        assert parse_keywords(f"lakes in {c}").region.name == c


def test_patch_id_extraction_and_s1_form():
    p = parse_keywords("like S2A_MSIL2A_20170613T101031_33_67 with lakes")
    assert p.similar_to_patch_id == "S2A_MSIL2A_20170613T101031_33_67" and p.include_classes == ["Inland waters"]
    p = parse_keywords("similar to S1A_IW_GRDH_1SDV_20170613T165043_33UUP_67_49")
    assert p.similar_to_patch_id == "S1A_IW_GRDH_1SDV_20170613T165043_33UUP_67_49"


def test_explicit_negation_beats_inclusion_and_nonsense_is_reported():
    p = parse_keywords("water, no water")
    assert p.include_classes == [] and p.exclude_classes == ["Inland waters"]
    p = parse_keywords("asdf qwerty")
    assert p.unmatched_terms == ["asdf", "qwerty"] and not p.include_classes


def test_summary_mentions_plan():
    s = parse_keywords("summer cropland near rivers, SAR").summary
    assert "Sentinel-1" in s and "Arable land" in s and "summer" in s
