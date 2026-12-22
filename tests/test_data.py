import zipfile
import pytest
from mushroom_study.data import extract_partitions


def test_extract_partitions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names = [f"{prefix}_{method}_{split}.csv"
             for prefix in ["final"] + [f"fold_{i}" for i in range(1, 6)]
             for method in ("mode", "knn") for split in ("train", "test")]
    with zipfile.ZipFile("imputed_datasets.zip", "w") as z:
        for name in names:
            z.writestr(name, "poisonous,a\ne,x\n")
    dest = extract_partitions()
    assert sorted(p.name for p in dest.iterdir()) == sorted(names)


def test_incomplete_archive_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with zipfile.ZipFile("imputed_datasets.zip", "w") as z:
        z.writestr("final_mode_train.csv", "poisonous,a\ne,x\n")
    with pytest.raises(ValueError, match="24 imputed CSVs"):
        extract_partitions()
