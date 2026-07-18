"""Unit tests for parameter edge cases (run: python test_model.py)."""

import numpy as np
from model import AdjustmentModel, SelectiveAccessibilityModel, anchoring_index

MU, SIG = 30.0, 12.0


def test_full_anchor_weight():
    """w = 1: the System 1 estimate equals the anchor exactly."""
    m = AdjustmentModel(anchor_weight=1.0, k_full=0)
    e = m.estimate(65.0, MU, SIG)
    assert e == 65.0, e


def test_zero_anchor_weight():
    """w = 0: no assimilation; estimate is the prior and no bias exists."""
    m = AdjustmentModel(anchor_weight=0.0)
    e = m.estimate(65.0, MU, SIG)
    assert e == MU, e


def test_zero_capacity_freezes_system1_output():
    """k = 0: no adjustment is possible; final estimate is the System 1 output."""
    m = AdjustmentModel(anchor_weight=0.8, k_full=0)
    e, path = m.estimate(65.0, MU, SIG, return_path=True)
    assert len(path) == 1
    assert e == 0.8 * 65.0 + 0.2 * MU, e


def test_anchor_equal_to_prior_is_unbiased():
    """Anchor at the prior produces zero displacement regardless of w."""
    m = AdjustmentModel(anchor_weight=0.8)
    assert m.estimate(MU, MU, SIG) == MU


def test_plausible_anchor_triggers_satisficing_stop():
    """An anchor already inside the plausible range receives no adjustment."""
    m = AdjustmentModel(anchor_weight=1.0, plaus_z=0.4, k_full=10)
    a = MU + 0.2 * SIG  # inside mu +/- 0.4 sigma
    e, path = m.estimate(a, MU, SIG, return_path=True)
    assert len(path) == 1 and e == a


def test_monotonicity_in_anchor():
    """Higher anchors produce higher median estimates."""
    m = AdjustmentModel()
    rng = np.random.default_rng(0)
    lo = np.median(m.simulate(10.0, MU, SIG, n_agents=800, rng=rng))
    hi = np.median(m.simulate(65.0, MU, SIG, n_agents=800, rng=rng))
    assert hi > lo


def test_pressure_increases_bias():
    """Reduced capacity strands the estimate closer to the anchor."""
    m = AdjustmentModel(k_full=10, k_pressure=2)
    rng = np.random.default_rng(1)
    full = np.median(m.simulate(65.0, MU, SIG, pressure=False, n_agents=800, rng=rng))
    press = np.median(m.simulate(65.0, MU, SIG, pressure=True, n_agents=800, rng=rng))
    assert press > full


def test_sa_model_is_capacity_insensitive():
    """The selective-accessibility comparison model ignores the pressure flag."""
    sa = SelectiveAccessibilityModel()
    a = np.median(sa.simulate(65.0, MU, SIG, pressure=False, n_agents=2000,
                              rng=np.random.default_rng(2)))
    b = np.median(sa.simulate(65.0, MU, SIG, pressure=True, n_agents=2000,
                              rng=np.random.default_rng(2)))
    assert abs(a - b) < 1e-9


def test_seed_reproducibility():
    """Identical seeds yield identical simulated populations."""
    m = AdjustmentModel()
    x = m.simulate(65.0, MU, SIG, n_agents=200, rng=np.random.default_rng(42))
    y = m.simulate(65.0, MU, SIG, n_agents=200, rng=np.random.default_rng(42))
    assert np.array_equal(x, y)


def test_anchoring_index_known_values():
    """AI = (median_H - median_L) / (A_H - A_L) on constructed data."""
    hi = np.array([45.0] * 5)
    lo = np.array([25.0] * 5)
    assert abs(anchoring_index(hi, lo, 65.0, 10.0) - 20.0 / 55.0) < 1e-12


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\n{len(tests)} tests passed.")
