import warnings

import numpy as np
import pytest

import lear
from lear.backend import torch_available
from lear.moments import loglik, pair_stats

warnings.filterwarnings("ignore", category=RuntimeWarning)


@pytest.fixture(scope="module")
def small():
    return lear.simulate(n_traces=300, n_loci=16, n_dims=2, sigma=80, sigma_spread=0.4, detection=0.85, seed=4)


def test_broadcast_sigma_shapes():
    p = np.zeros((5, 4, 3)); p[0, 0, :] = np.nan
    assert lear.broadcast_sigma(50, p).shape == (5, 4, 3)
    s = lear.broadcast_sigma([10, 20, 30], p)
    assert s[1, 1, 2] == 30 and np.isnan(s[0, 0, 0])
    s = lear.broadcast_sigma(np.arange(1, 5), p)
    assert s[2, 3, 0] == 4
    with pytest.raises(ValueError):
        lear.broadcast_sigma(np.ones((2, 2)), p)


def test_npy_folder_roundtrip(tmp_path, small):
    obs, _ = small
    folders = [tmp_path / "X", tmp_path / "Y"]
    lear.save_npy_folder(obs, folders)
    np.save(tmp_path / "X" / "dataNoise_store0_100.npy", np.zeros(3))   # ignored like the original outputs
    back = lear.load_npy_folder(folders)
    np.testing.assert_allclose(back.positions, obs.positions, equal_nan=True)
    assert list(back.trace_ids) == list(obs.trace_ids)


def test_table_roundtrip(tmp_path, small):
    obs, _ = small
    path = tmp_path / "t.csv"
    lear.to_table(obs, path)
    back = lear.load_table(path)
    np.testing.assert_allclose(back.positions, obs.positions, equal_nan=True)
    np.testing.assert_allclose(back.sigma, obs.sigma, equal_nan=True)


def test_tau_matches_monte_carlo():
    """The analytic spread of the variance target equals the original script's 500-draw estimate."""
    rng = np.random.default_rng(0)
    n = 400
    X = np.column_stack([rng.normal(0, 150, n), rng.normal(0, 150, n)])
    S2 = np.full_like(X, 100.0 ** 2)
    st = pair_stats(X, S2, window=1, min_pairs=1)
    d = X[:, 0] - X[:, 1]
    draws = [np.var(d + rng.normal(0, 100, n)) - 100 ** 2 for _ in range(4000)]
    assert np.sqrt(st.tau2[0, 1]) == pytest.approx(np.std(draws), rel=0.08)


def test_greedy_improves_loglik_and_error(small):
    obs, truth = small
    r = lear.correct(obs, method="greedy")
    raw = lear.localization_error(obs, truth)["mae"]
    assert lear.localization_error(r.corrected, truth)["mae"] < 0.9 * raw
    X = obs.positions[:, :, 0]
    st = pair_stats(X, obs.sigma[:, :, 0] ** 2)
    assert np.all(loglik(st, r.delta[:, :, 0]) >= loglik(st, np.zeros_like(X)) - 1e-9)


@pytest.mark.skipif(not torch_available(), reason="needs torch")
@pytest.mark.parametrize("method", ["sign", "adam", "joint"])
def test_gradient_methods_reduce_error(small, method):
    obs, truth = small
    r = lear.correct(obs, method=method, device="cpu")
    e = lear.evaluate(r.corrected, truth, obs)
    assert e["mae_reduction_pct"] > 10
    assert 0.85 < e["variance_ratio"] < 1.15


def test_geb_reduces_error_and_reports_uncertainty(small):
    obs, truth = small
    r = lear.correct(obs, method="geb")
    e = lear.evaluate(r.corrected, truth, obs)
    assert e["mae_reduction_pct"] > 20
    ok = obs.observed
    assert np.all(r.sigma_after[ok] < obs.sigma[ok] + 1e-6)
    # posterior sigma is calibrated: z-scores have unit spread
    z = (r.corrected.positions - truth.positions) / r.sigma_after
    assert np.nanstd(z) == pytest.approx(1.0, abs=0.15)


def test_geb_impute_fills_missing(small):
    obs, truth = small
    r = lear.correct(obs, method="geb", impute=True)
    miss = ~obs.observed
    assert np.isfinite(r.corrected.positions[miss]).all()
    err = np.abs(r.corrected.positions[miss] - lear.simulate(n_traces=300, n_loci=16, n_dims=2, sigma=80,
                                                             sigma_spread=0.4, detection=1.0, seed=4)[1].positions[miss])
    assert np.isfinite(err).all()


def test_missing_and_sparse_loci_are_left_alone():
    obs, truth = lear.simulate(n_traces=200, n_loci=12, n_dims=1, sigma=60, seed=1)
    p = obs.positions.copy(); p[:, 5, :] = np.nan; p[:150, 7, :] = np.nan
    o2 = lear.Traces(p, 60.0)
    r = lear.correct(o2, method="greedy", min_localizations=60)
    assert np.isnan(r.corrected.positions[:, 5]).all()
    assert 7 in r.info[0]["skipped_loci"]
    np.testing.assert_allclose(r.corrected.positions[150:, 7], p[150:, 7])


def test_estimate_sigma_recovers_truth():
    obs, _ = lear.simulate(n_traces=1500, n_loci=40, n_dims=3, sigma=70, seed=3)
    s = lear.estimate_sigma(obs)
    assert np.all(np.abs(s - 70) / 70 < 0.1)
    assert np.all(lear.sigma_upper_bound(obs) > s)


def test_sigma_from_photons_monotone():
    s = lear.sigma_from_photons([500, 2000, 8000], background=10)
    assert s[0] > s[1] > s[2] > 0


def test_cli_end_to_end(tmp_path):
    from lear.cli import main
    main(["simulate", "-o", str(tmp_path), "--traces", "150", "--loci", "10", "--dims", "1", "--seed", "2"])
    main(["correct", str(tmp_path / "observed_X"), "--sigma-folder", str(tmp_path / "sigma_X"),
          "-o", str(tmp_path / "corr_X"), "-m", "greedy", "-q"])
    corr = lear.load_npy_folder(tmp_path / "corr_X")
    truth = lear.load_npy_folder(tmp_path / "truth_X")
    obs = lear.load_npy_folder(tmp_path / "observed_X")
    assert lear.localization_error(corr, truth)["mae"] < lear.localization_error(obs, truth)["mae"]


def test_example_data_loads():
    obs, truth, info = lear.load_example()
    assert obs.positions.shape == (1390, 42, 1)
    assert info["sigma"] == 100.0


def test_gebc_keeps_distance_spread(small):
    obs, truth = small
    r = lear.correct(obs, method="gebc")
    e = lear.evaluate(r.corrected, truth, obs)
    assert e["mae_reduction_pct"] > 15
    assert 0.9 < e["variance_ratio"] < 1.1
    g = lear.evaluate(lear.correct(obs, method="geb").corrected, truth, obs)
    assert e["variance_ratio"] > g["variance_ratio"]  # calibration undoes GEB's shrinkage


def test_calibrate_recovers_known_scale():
    from lear.solvers.calibrated import calibrate
    rng = np.random.default_rng(0)
    obs, truth = lear.simulate(n_traces=600, n_loci=12, n_dims=1, sigma=80, seed=2)
    X, T = obs.positions[:, :, 0], truth.positions[:, :, 0]
    S2 = obs.sigma[:, :, 0] ** 2
    exact = T - X                     # the ideal correction, offered at 0.8 of its size
    delta, info = calibrate(X, S2, 0.8 * np.nan_to_num(exact))
    # the variance target is met at a scale near 1/0.8 (or a conservative root just below it
    # when a locus's sampled noise variance exceeds its nominal sigma^2; see module doc)
    k = 0.8 * np.array(info["kappa"])
    assert np.all((k > 0.6) & (k < 1.4))
    corrected = X + delta
    assert lear.localization_error(corrected, T)["mae"] < 0.6 * lear.localization_error(X, T)["mae"]


def test_greedy_ensemble_runs(small):
    obs, truth = small
    r = lear.correct(obs, method="greedy", n_runs=2)
    assert r.info[0]["n_runs"] == 2
    e = lear.evaluate(r.corrected, truth, obs)
    assert e["mae_reduction_pct"] > 10


def test_gebm_finds_compaction_spread():
    obs, truth = lear.simulate(n_traces=500, n_loci=14, n_dims=1, sigma=60, compaction_spread=0.5,
                               detection=0.9, seed=7)
    r = lear.correct(obs, method="gebm")
    w = np.array(r.info[0]["scale_weights"])
    assert (w > 0.02).sum() >= 4            # a spread of scales, not one
    e = lear.evaluate(r.corrected, truth, obs)
    g = lear.evaluate(lear.correct(obs, method="geb").corrected, truth, obs)
    assert e["mae"] <= g["mae"] + 0.5
    z = (r.corrected.positions - truth.positions) / r.sigma_after
    assert np.nanstd(z) == pytest.approx(1.0, abs=0.2)


def test_hybrid_runs(small):
    obs, truth = small
    r = lear.correct(obs, method="hybrid")
    e = lear.evaluate(r.corrected, truth, obs)
    assert e["mae_reduction_pct"] > 15
    assert 0.85 < e["variance_ratio"] < 1.1


def test_pair_precision_matches_tau_on_diagonal():
    from lear.moments import pair_stats, pair_precision
    obs, _ = lear.simulate(n_traces=200, n_loci=10, n_dims=1, sigma=80, seed=5)
    X, S2 = obs.positions[:, :, 0], obs.sigma[:, :, 0] ** 2
    rows = np.arange(10)
    st = pair_stats(X, S2, targets=rows)
    P = pair_precision(st, S2, rows, ridge=0.0)
    i = 4; v = np.where(st.weight[i] > 0)[0]
    Sig = np.linalg.inv(P[i][np.ix_(v, v)])
    assert np.allclose(np.diag(Sig), st.tau2[i, v], rtol=1e-6)


def test_sign_with_pair_covariance_runs(small):
    obs, truth = small
    r = lear.correct(obs, method="sign", pair_covariance=True)
    assert lear.evaluate(r.corrected, truth, obs)["mae_reduction_pct"] > 10
