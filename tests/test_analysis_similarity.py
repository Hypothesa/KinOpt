"""kinopt.analysis.similarity: discrete Fréchet distance and per-site curve similarity."""
import numpy as np
import pandas as pd
import pytest

from kinopt.analysis import curve_similarity, frechet_distance

T = [0.0, 1.0, 2.0, 4.0]


def test_identical_curves_have_zero_distance():
    c = np.column_stack([np.linspace(0, 1, 5), np.sin(np.arange(5.0))])
    assert frechet_distance(c, c) == 0.0
    assert frechet_distance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


def test_shifted_curve_distance_equals_shift():
    x = np.linspace(0, 1, 6)
    y = np.array([0.0, 1.0, 0.5, 2.0, 1.5, 1.0])
    assert frechet_distance(np.column_stack([x, y]), np.column_stack([x, y + 0.3])) == pytest.approx(0.3)
    assert frechet_distance(y, y - 2.0) == pytest.approx(2.0)


def test_frechet_known_values_and_errors():
    # coupling may wait on a point: [0, 1] vs [0, 0, 1] matches exactly
    assert frechet_distance([0.0, 1.0], [0.0, 0.0, 1.0]) == 0.0
    assert frechet_distance([0.0, 0.0], [1.0, 1.0]) == 1.0
    assert np.isnan(frechet_distance([0.0, np.nan], [0.0, 1.0]))
    with pytest.raises(ValueError):
        frechet_distance(np.zeros((2, 2)), np.zeros((2, 3)))


def _sheets():
    obs = pd.DataFrame({"GeneID": ["G1", "G1", "G2"], "Psite": ["S1", "Y5", "T3"],
                        "0": [0.0, 1.0, 0.0], "1": [0.5, 2.0, np.nan], "2": [1.0, 1.0, 0.0], "4": [0.2, 0.0, 0.0]})
    est = obs.rename(columns={"GeneID": "Gene"}).copy()
    est.loc[0, ["0", "1", "2", "4"]] += 0.3
    est.loc[1, ["0", "1", "2", "4"]] += 0.1
    return obs, est


def test_curve_similarity_columns_and_values():
    obs, est = _sheets()
    res = curve_similarity(obs, est, T)
    assert list(res.columns) == ["protein", "psite", "row_index", "frechet", "has_nan", "frechet_rank",
                                 "frechet_bucket"]
    assert len(res) == 3
    np.testing.assert_allclose(res["frechet"][:2], [0.3, 0.1])
    assert np.isnan(res["frechet"][2]) and bool(res["has_nan"][2])
    assert list(res["frechet_rank"]) == [2, 1, 3]
    assert pd.isna(res["frechet_bucket"][2])
    assert res["frechet_bucket"][1] == "best_half"
    assert set(res.attrs["frechet_quantiles"]) == {"q50", "q90", "q99"}


def test_curve_similarity_aligns_on_keys():
    obs, est = _sheets()
    shuffled = est.iloc[[2, 0, 1]].reset_index(drop=True)
    by_key = curve_similarity(obs, shuffled, T)
    np.testing.assert_allclose(by_key["frechet"][:2], [0.3, 0.1])
    by_position = curve_similarity(obs, est, T, align="position")
    np.testing.assert_allclose(by_position["frechet"][:2], [0.3, 0.1])
    with pytest.raises(ValueError):
        curve_similarity(obs, est.iloc[:2], T)
