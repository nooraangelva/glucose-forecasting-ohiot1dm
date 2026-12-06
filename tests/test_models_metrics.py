"""
Tests for the autoregressive models and the evaluation metrics.
"""
import numpy as np
import pandas as pd
import torch

from bgforecast import metrics, models


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def test_linear_ar_recovers_a_linear_process():
    # glucose follows g[t+1] = g[t] + 0.5 * (g[t] - g[t-1]); a 2-step history suffices
    rng = np.random.default_rng(0)
    g0 = rng.normal(size=(500, 1))
    g1 = g0 + rng.normal(size=(500, 1))
    X = np.concatenate([g0, g1], axis=1)[:, :, None]
    y = np.zeros((500, 3))
    prev, cur = g0[:, 0], g1[:, 0]
    for k in range(3):
        nxt = cur + 0.5 * (cur - prev)
        y[:, k] = nxt
        prev, cur = cur, nxt
    model = models.LinearARForecaster().fit(X, y)
    pred = model.predict(X, np.zeros((500, 3, 1)), horizon=3)
    np.testing.assert_allclose(pred, y, atol=1e-6)   # the recursion reproduces all 3 steps


def test_persistence_and_trend_baselines():
    X = np.arange(10, dtype=float).reshape(1, 10, 1)
    np.testing.assert_allclose(models.persistence_forecast(X, 3), [[9, 9, 9]])
    np.testing.assert_allclose(models.linear_trend_forecast(X, 3, n_last=6), [[10, 11, 12]])


def _rollout_inputs(n_features=3, batch=4, hist=12, horizon=6):
    torch.manual_seed(0)
    return torch.randn(batch, hist, n_features), torch.randn(batch, horizon, n_features)


def test_forecaster_output_shape_for_all_backbones():
    x, fut = _rollout_inputs()
    for name in ["gru", "tcn", "transformer"]:
        model = models.Forecaster(models.make_backbone(name, 3)).eval()
        assert model(x, fut, horizon=6).shape == (4, 6)


def test_future_glucose_placeholder_is_ignored():
    # the model must use its own prediction, never the cbg column of the future covariates
    x, fut = _rollout_inputs()
    fut_other = fut.clone()
    fut_other[:, :, 0] = 999.0
    for name in ["gru", "tcn", "transformer"]:
        model = models.Forecaster(models.make_backbone(name, 3)).eval()
        with torch.no_grad():
            torch.testing.assert_close(model(x, fut, 6), model(x, fut_other, 6))


def test_first_prediction_ignores_future_covariates():
    # step t+1 only depends on the history; covariates of t+1.. enter from step t+2 onwards
    x, fut = _rollout_inputs()
    fut_other = fut + 5.0
    for name in ["gru", "tcn", "transformer"]:
        model = models.Forecaster(models.make_backbone(name, 3)).eval()
        with torch.no_grad():
            a, b = model(x, fut, 6), model(x, fut_other, 6)
        torch.testing.assert_close(a[:, 0], b[:, 0])


def test_tcn_is_causal():
    # changing the last input step must not change the features of earlier steps
    tcn = models.TCNBackbone(n_features=2).eval()
    x = torch.randn(1, 20, 2)
    x2 = x.clone()
    x2[:, -1] += 10.0
    with torch.no_grad():
        a = tcn.network(x.transpose(1, 2))
        b = tcn.network(x2.transpose(1, 2))
    torch.testing.assert_close(a[:, :, :-1], b[:, :, :-1])


def test_risk_classifier_has_two_outputs():
    x, _ = _rollout_inputs()
    clf = models.RiskClassifier(models.make_backbone("gru", 3))
    assert clf(x).shape == (4, 2)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _meta(n, subjects=("a",)):
    times = pd.date_range("2021-01-01", periods=n, freq="5min")
    subject = np.resize(np.array(subjects), n)
    return pd.DataFrame({"subject_id": subject, "time": times})


def test_horizon_errors_end_point_and_trajectory():
    y = np.zeros((2, 24))
    pred = np.zeros((2, 24))
    pred[:, 5] = 6.0                              # only the 30-min end point is wrong
    err = metrics.horizon_errors(y, pred).set_index("horizon_min")
    assert err.loc[30, "rmse_end"] == 6.0 and err.loc[30, "mae_end"] == 6.0
    np.testing.assert_allclose(err.loc[30, "rmse_traj"], np.sqrt(36 / 6))
    assert err.loc[60, "rmse_end"] == 0.0


def test_per_subject_summary_weights_subjects_equally():
    y = np.zeros((4, 24))
    pred = np.zeros((4, 24))
    pred[0, :] = 10.0                             # subject a: 1 of 3 windows wrong
    meta = pd.DataFrame({"subject_id": ["a", "a", "a", "b"],
                         "time": pd.date_range("2021-01-01", periods=4, freq="5min")})
    per_subject, summary = metrics.per_subject_summary(y, pred, meta)
    a = per_subject.query("subject_id == 'a' and horizon_min == 30")["rmse_end"].item()
    np.testing.assert_allclose(a, np.sqrt(100 / 3))
    np.testing.assert_allclose(summary.loc[30, ("rmse_end", "mean")], a / 2)


def test_alarm_episodes_merge_consecutive_alarms():
    y_true = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    alarm = np.array([1, 1, 0, 0, 1, 1, 0, 1, 0, 0])
    n_episodes, n_false, days = metrics.alarm_episodes(y_true, alarm, _meta(10))
    assert n_episodes == 3                        # [0,1], [4,5], [7]
    assert n_false == 2                           # only [4,5] is followed by an event
    np.testing.assert_allclose(days, 10 * 5 / 1440)


def test_forecast_event_scores_reproduce_the_labels():
    from bgforecast import data
    rng = np.random.default_rng(1)
    y = rng.uniform(40, 260, size=(300, 24))
    scores = metrics.forecast_event_scores(y, 12)
    labels = np.stack([data.event_labels(y, 12, 70, True), data.event_labels(y, 12, 180, False)], 1)
    np.testing.assert_array_equal(scores[:, 0] > -70, labels[:, 0] == 1)
    np.testing.assert_array_equal(scores[:, 1] > 180, labels[:, 1] == 1)


def test_bootstrap_detects_a_clearly_better_model():
    rng = np.random.default_rng(0)
    n = 288 * 6
    y = rng.normal(150, 40, size=(n, 6))
    good = y + rng.normal(0, 5, size=y.shape)
    bad = y + rng.normal(0, 20, size=y.shape)
    res = metrics.bootstrap_rmse_difference(y, good, bad, _meta(n, ("a", "b")), n_steps=6, n_boot=200)
    assert res["rmse_diff"] < 0 and res["ci_high"] < 0 and res["p_value"] < 0.01


def test_best_f1_threshold_separates_perfect_scores():
    y = np.array([0, 0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    threshold = metrics.best_f1_threshold(y, prob)
    assert 0.3 < threshold <= 0.8
