import numpy as np

from costs import best_cost_threshold, cost_at


def test_cost_matrix():
    y, a, p = np.array([1, 1, 0, 0]), np.array([100., 7., 50., 3.]), np.array([.9, .2, .8, .1])
    assert cost_at(y, a, p, .5, 2) == 7 + 2 * 2
    assert cost_at(y, a, p, np.inf, 2) == 107


def test_best_threshold_is_optimal_and_handles_ties():
    rng = np.random.default_rng(0)
    for _ in range(50):
        y = (rng.random(60) < .2).astype(int)
        a, p, c = rng.exponential(20, 60), rng.integers(0, 12, 60) / 11, rng.choice([1, 5, 30])
        t = best_cost_threshold(y, a, p, c)
        allc = {u: cost_at(y, a, p, u, c) for u in [np.inf, *np.unique(p)]}
        low = min(allc.values())
        assert np.isclose(allc[t], low) and t == max(u for u, v in allc.items() if v <= low + 1e-9)


def test_no_fraud_in_val_means_no_alert():
    assert best_cost_threshold(np.zeros(5), np.ones(5), np.arange(5.), 1) == np.inf
