import pandas as pd
import pytest
from mushroom_study.evaluation import write_heldout_intervals


def test_heldout_interval_counts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "group_results"
    out.mkdir()
    pd.DataFrame({"model": ["LASSO"] * 4, "imputation": ["mode"] * 4,
                  "actual": ["p", "p", "e", "e"], "predicted": ["p", "e", "e", "e"]
                  }).to_csv(out / "heldout_all_six_predictions.csv", index=False)
    write_heldout_intervals()
    d = pd.read_csv(out / "heldout_exact_ci.csv").set_index("metric")
    assert d.loc["accuracy", "estimate"] == pytest.approx(0.75)
    assert d.loc["sensitivity", "estimate"] == pytest.approx(0.5)
    assert d.loc["specificity", "estimate"] == pytest.approx(1.0)
    assert (d.lower <= d.estimate).all() and (d.upper >= d.estimate).all()
