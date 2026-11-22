"""Plan schema validation: only official classes/seasons/modalities, region inside the dataset range."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.nlq.gazetteer import COUNTRIES, LAT_RANGE, LON_RANGE, region_for
from app.nlq.schema import QueryPlan, Region


def test_defaults():
    p = QueryPlan()
    assert p.top_k == 10 and p.parser == "keyword" and p.include_classes == [] and p.region is None


@pytest.mark.parametrize("bad", [
    {"include_classes": ["Spaceport"]},
    {"exclude_classes": ["Urban"]},
    {"season": ["monsoon"]},
    {"target_modality": "s3"},
    {"top_k": 0}, {"top_k": 51},
    {"parser": "magic"},
    {"unknown_field": 1},
    {"similar_to_patch_id": "../../etc/passwd"},
    {"include_classes": ["Arable land"], "exclude_classes": ["Arable land"]},
])
def test_rejects(bad):
    with pytest.raises(ValidationError):
        QueryPlan(**bad)


@pytest.mark.parametrize("box", [
    dict(lat_min=30.0, lat_max=40.0, lon_min=0.0, lon_max=5.0),      # below the dataset latitude range
    dict(lat_min=40.0, lat_max=70.0, lon_min=0.0, lon_max=5.0),      # above
    dict(lat_min=40.0, lat_max=45.0, lon_min=-10.0, lon_max=5.0),    # west of the dataset
    dict(lat_min=40.0, lat_max=45.0, lon_min=0.0, lon_max=40.0),     # east of the dataset
    dict(lat_min=45.0, lat_max=40.0, lon_min=0.0, lon_max=5.0),      # inverted
])
def test_region_must_lie_inside_dataset_range(box):
    with pytest.raises(ValidationError):
        Region(name="x", **box)


def test_all_gazetteer_boxes_are_valid_and_inside_range():
    assert len(COUNTRIES) == 10
    for name in COUNTRIES:
        r = Region(**region_for(name))
        assert LAT_RANGE[0] <= r.lat_min < r.lat_max <= LAT_RANGE[1]
        assert LON_RANGE[0] <= r.lon_min < r.lon_max <= LON_RANGE[1]


def test_duplicates_are_removed_and_order_kept():
    p = QueryPlan(include_classes=["Pastures", "Arable land", "Pastures"], season=["summer", "summer"])
    assert p.include_classes == ["Pastures", "Arable land"] and p.season == ["summer"]
