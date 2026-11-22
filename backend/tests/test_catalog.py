import pandas as pd
import pytest

from app.core.errors import AppError
from app.data.catalog import Catalog, base_frame
from conftest import P_NESTED, P_NOB03, P_NORMAL


def test_csv_fallback(settings):
    cat = Catalog.load(settings)
    assert cat.source == "csv_fallback" and cat.active_split == "original"
    assert cat.n_patches == 3 and cat.split_counts() == {"train": 2, "val": 0, "test": 1}
    row = cat.get(P_NORMAL)
    assert row["labels_19"] is None and "labels_not_loaded" in row["quality_flags"]
    assert "missing_band_B03" in cat.get(P_NOB03)["quality_flags"]
    assert "s1_nested_duplicate_folder" in cat.get(P_NESTED)["quality_flags"]
    assert cat.get("nope") is None


def test_query_filters_and_pagination(settings):
    cat = Catalog.load(settings)
    total, rows = cat.query(split="train")
    assert total == 2 and {r["patch_id"] for r in rows} == {P_NORMAL, P_NESTED}
    assert cat.query(split="all")[0] == 3
    assert cat.query(season="winter")[0] == 1  # P_NESTED is January
    assert cat.query(season="autumn")[0] == 1
    assert cat.query(q="20170613")[0] == 2
    assert cat.query(label="Marine waters")[0] == 0  # labels not loaded -> never match
    total, page = cat.query(limit=1, offset=1)
    assert total == 3 and len(page) == 1
    with pytest.raises(AppError):
        cat.query(split="bogus")
    with pytest.raises(AppError):
        cat.query(season="monsoon")


def test_parquet_roundtrip_with_labels_and_grouped_overlay(settings):
    df = base_frame(settings.dataset_root)
    df["labels_43"] = [["Sea and ocean"], None, ["Vineyards"]]
    df["labels_19"] = [["Marine waters"], None, ["Permanent crops"]]
    settings.catalog_dir.mkdir(parents=True)
    df.to_parquet(settings.catalog_path, index=False)
    d = settings.grouped_split_dir
    d.mkdir(parents=True)
    ids = df["patch_id"].tolist()
    (d / "train.csv").write_text(ids[0] + "\n")
    (d / "val.csv").write_text(ids[1] + "\n")
    (d / "test.csv").write_text(ids[2] + "\n")

    cat = Catalog.load(settings)
    assert cat.source == "parquet" and cat.active_split == "grouped_v1"
    assert cat.split_counts() == {"train": 1, "val": 1, "test": 1}
    assert cat.get(ids[0])["split"] == "train" and cat.get(ids[0])["split_original"] == "train"
    assert cat.query(label="marine waters")[0] == 1
    assert cat.query(label="Permanent crops", split="test")[0] == 1
    assert cat.labels_loaded == 2


def test_unavailable_without_dataset_or_catalog(tmp_path):
    from app.core.config import Settings

    s = Settings(_env_file=None, dataset_root=None, artifacts_dir=tmp_path / "a")
    with pytest.raises(AppError) as e:
        Catalog.load(s)
    assert e.value.status == 503
