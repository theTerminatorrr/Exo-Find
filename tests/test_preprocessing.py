import numpy as np

from src.artifact_check import median_rule
from src.dip_preservation import retention
from src.features import NAMES, make_features
from src.preprocessing import preprocess


def noise(n=4, length=1000):
    return np.random.default_rng(0).normal(0, 1, (n, length)).astype("float32")


def test_shape_dtype_finite_and_input_untouched():
    X = noise()
    before = X.copy()
    out = preprocess(X)
    assert out.shape == X.shape and out.dtype == np.float32 and np.isfinite(out).all()
    assert np.array_equal(X, before)


def test_each_star_is_independent():
    X = noise()
    assert np.array_equal(preprocess(X)[:1], preprocess(X[:1]))


def test_constant_offset_and_scale_are_removed():
    X = noise()
    np.testing.assert_allclose(preprocess(X * 50 + 500), preprocess(X), atol=1e-3)


def test_flat_star_stays_finite():
    assert np.isfinite(preprocess(np.zeros((1, 500), dtype="float32"))).all()


def test_dips_survive_and_spikes_are_clipped():
    X = noise(1)
    X[0, 500] = 50
    X[0, 200:205] = -20
    out = preprocess(X)[0]
    assert out.max() < 4 and out[200:205].max() < -10


def test_short_dips_kept_long_dips_removed():
    assert retention(101, 10, n=20) > 0.9
    assert retention(101, 150, n=20) < 0.2


def test_features():
    F = make_features(preprocess(noise()))
    assert F.shape == (4, len(NAMES)) and np.isfinite(F).all()


def test_median_rule_counts():
    X = np.array([[-1, 0, 1], [1, 2, 3]], dtype="float32")
    assert median_rule(X, np.array([0, 1])) == {
        "planets_flagged": 1, "planets": 1, "others_flagged": 0, "others": 1}
