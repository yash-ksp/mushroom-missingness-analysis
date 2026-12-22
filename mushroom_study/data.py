"""Load UCI Mushroom data and extract the original imputed partitions."""

import zipfile
from pathlib import Path
import pandas as pd

def load_raw(raw_csv):
    if raw_csv:
        d = pd.read_csv(raw_csv, dtype=str, na_values=['?'])
        return d.drop(columns='poisonous'), d['poisonous']
    from ucimlrepo import fetch_ucirepo
    mushroom = fetch_ucirepo(id=73)
    return mushroom.data.features.copy(), mushroom.data.targets.iloc[:,0].rename('poisonous')


def extract_partitions():
    with zipfile.ZipFile("imputed_datasets.zip") as z:
        expected = {f"{prefix}_{method}_{split}.csv" for prefix in
                    ["final"] + [f"fold_{i}" for i in range(1, 6)]
                    for method in ("mode", "knn") for split in ("train", "test")}
        if not expected.issubset(z.namelist()):
            raise ValueError("Archive lacks the expected 24 imputed CSVs")
        dest=Path("imputed_datasets"); dest.mkdir(exist_ok=True)
        for name in sorted(expected):
            (dest/name).write_bytes(z.read(name))
    return dest
