import pytest

from app.data import labels
from app.data.metadata import load_meta, load_original_splits, season_from_month, season_from_timestamp


def test_counts():
    assert len(labels.CORINE_43) == 43 and len(set(labels.CORINE_43)) == 43
    assert len(labels.BEN19) == 19
    assert set(labels.MAP_43_TO_19) == set(labels.CORINE_43)
    assert set(labels.BEN19_MEMBERS) == set(labels.BEN19)
    assert {v for v in labels.MAP_43_TO_19.values() if v} == set(labels.BEN19)
    # official BEN-19: 10 kept, 22 merged into 9, 11 dropped (incl. "Intertidal flats")
    assert sum(1 for v in labels.MAP_43_TO_19.values() if v is None) == 11
    assert labels.MAP_43_TO_19["Intertidal flats"] is None


def test_mapping_examples():
    assert labels.labels_43_to_19(["Continuous urban fabric", "Discontinuous urban fabric"]) == ["Urban fabric"]
    assert labels.labels_43_to_19(["Burnt areas", "Bare rock"]) == []  # dropped classes
    got = labels.labels_43_to_19(["Sea and ocean", "Rice fields", "Peatbogs", "Coniferous forest"])
    assert got == ["Arable land", "Coniferous forest", "Inland wetlands", "Marine waters"]  # nomenclature order


def test_name_variants_normalised():
    c, unk = labels.normalize_labels_43(["Peat bogs", "Beaches dunes sands", "Transitional woodland shrub", "Nonsense"])
    assert c == ["Peatbogs", "Beaches, dunes, sands", "Transitional woodland/shrub"]
    assert unk == ["Nonsense"]


def test_read_label_json(synthetic_root):
    from conftest import P_NORMAL

    rec = labels.read_label_json(synthetic_root / "sentinel-2" / P_NORMAL / f"{P_NORMAL}_labels_metadata.json")
    assert rec.unknown_labels == []
    assert "Urban fabric" in rec.labels_19 and "Marine waters" in rec.labels_19 and len(rec.labels_43) == 5


@pytest.mark.parametrize("m,s", [(12, "winter"), (1, "winter"), (2, "winter"), (3, "spring"), (5, "spring"),
                                 (6, "summer"), (8, "summer"), (9, "autumn"), (11, "autumn")])
def test_season_from_month(m, s):
    assert season_from_month(m) == s


def test_season_from_timestamp_and_bounds():
    assert season_from_timestamp("2017-10-02 09:40:31") == "autumn"
    with pytest.raises(ValueError):
        season_from_month(13)


def test_load_meta_and_splits(synthetic_root):
    assert len(load_meta(synthetic_root)) == 3
    sp = load_original_splits(synthetic_root)
    assert sorted(set(sp.values())) == ["test", "train"] and len(sp) == 3
