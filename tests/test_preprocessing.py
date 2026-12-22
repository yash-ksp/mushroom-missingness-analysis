import numpy as np
import pandas as pd
from mushroom_study.missingness import hide_values, benchmark_mask
from mushroom_study.imputation import fit_mode, apply_mode, apply_knn, baseline_apply_knn


def test_mask_preserves_observed_values_and_existing_missingness():
    frame = pd.DataFrame({"a": ["x", "y", "x", np.nan], "b": ["z", "z", "w", "w"]})
    masked, mask = benchmark_mask(frame, np.random.default_rng(42), 0.5)
    assert mask.sum().to_dict() == {"a": 1, "b": 2}
    assert not (mask & frame.isna()).any().any()
    pd.testing.assert_frame_equal(masked, frame.mask(mask))
    other, count = hide_values(frame, np.random.default_rng(42), 0.5)
    pd.testing.assert_frame_equal(other, masked)
    assert count == 3


def test_mode_uses_training_distribution_only():
    train = pd.DataFrame({"a": ["x", "x", "y"]})
    query = pd.DataFrame({"a": ["y", "y", np.nan]}, index=[7, 8, 9])
    got = apply_mode(fit_mode(train), query)
    assert got["a"].tolist() == ["y", "y", "x"]
    assert got.index.equals(query.index)


def test_knn_matches_original_on_simple_example():
    train = pd.DataFrame({"a": ["x", "y", "y"], "b": ["red", "blue", "green"]})
    query = pd.DataFrame({"a": ["x"], "b": [np.nan]}, index=[20])
    expected = pd.DataFrame({"a": ["x"], "b": ["red"]}, index=[20])
    pd.testing.assert_frame_equal(apply_knn(train, query, k=1), expected)
    pd.testing.assert_frame_equal(baseline_apply_knn(train, query, k=1), expected)


def test_knn_falls_back_to_training_mode_when_no_overlap():
    train = pd.DataFrame({"a": ["x", "x", "y"], "b": ["red", "blue", "red"]})
    query = pd.DataFrame({"a": [np.nan], "b": [np.nan]})
    assert apply_knn(train, query).iloc[0].tolist() == ["x", "red"]


def test_knn_preserves_observed_novel_category():
    train = pd.DataFrame({"a": ["x", "y"], "b": ["red", "red"]})
    query = pd.DataFrame({"a": ["novel"], "b": [np.nan]})
    assert apply_knn(train, query, k=2).iloc[0].tolist() == ["novel", "red"]
