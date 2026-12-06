"""
Evaluation metrics for forecasting and glycaemic risk prediction.

Forecasting
    per_step_errors, horizon_errors     RMSE / MAE along the predicted trajectory
    per_subject_summary                 the same, averaged per subject (BGLP challenge style)
    bootstrap_rmse_difference           is model A significantly better than model B?
    time_lag                            how many minutes the forecast lags behind the real glucose
    clarke_zones, error_grid_by_range   clinical accuracy (Clarke zones A-E) per glycaemic range

Risk prediction
    best_f1_threshold                   alarm threshold chosen on validation data
    risk_metrics, alarm_episodes        recall, precision, F1, AUROC, AUPRC, false alarms / day
    expected_calibration_error          are the predicted probabilities trustworthy?
    bootstrap_metric_difference         significance for AUPRC (not a mean over windows)
    forecast_event_scores               turn a forecast into a risk score (baseline)

Shapes used throughout: N windows, H forecast steps of 5 minutes (H = 24 -> 120 min).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from .config import HORIZONS, SAMPLE_MIN


# ===========================================================================
# Forecasting
# ===========================================================================
def per_step_errors(y_true, y_pred):
    """
    RMSE and MAE for every forecast step (how the error grows along the
    predicted trajectory).

    :param y_true: (N, H) mg/dL
    :param y_pred: (N, H) mg/dL
    :return: DataFrame with columns step, minutes, rmse, mae
    """
    # y_true may be longer than the prediction (always 24 steps), so cut it to the same length
    err = y_pred - y_true[:, : y_pred.shape[1]]
    steps = np.arange(1, err.shape[1] + 1)
    # mean over the windows (axis 0) -> one RMSE / MAE value per forecast step
    return pd.DataFrame({"step": steps, "minutes": steps * SAMPLE_MIN,
                         "rmse": np.sqrt((err ** 2).mean(axis=0)),
                         "mae": np.abs(err).mean(axis=0)})


def horizon_errors(y_true, y_pred, horizons=HORIZONS):
    """
    Errors for each prediction horizon H, computed
    - over the complete predicted trajectory t+1..t+H ('traj'), and
    - only at the last point t+H ('end'), the usual number in literature.

    :return: DataFrame with one row per horizon
    """
    rows = []
    for minutes, n_steps in horizons.items():
        if y_pred.shape[1] < n_steps:
            # e.g. a model that was only rolled out for 6 steps has no 60 / 120 min error
            continue
        # errors of all steps t+1..t+H; the 'end' metrics only use the last column
        err = y_pred[:, :n_steps] - y_true[:, :n_steps]
        rows.append({"horizon_min": minutes,
                     "rmse_traj": np.sqrt((err ** 2).mean()),
                     "mae_traj": np.abs(err).mean(),
                     "rmse_end": np.sqrt((err[:, -1] ** 2).mean()),
                     "mae_end": np.abs(err[:, -1]).mean()})
    return pd.DataFrame(rows)


def bootstrap_rmse_difference(y_true, pred_a, pred_b, meta, n_steps, n_boot=1000, seed=0):
    """
    Is model A significantly better than model B?

    Neighbouring windows overlap and are strongly correlated, so a naive
    per-sample test would be far too optimistic. Instead we use a block
    bootstrap: blocks are subject-days, which are resampled with replacement.

    :param n_steps: horizon (steps) over which the trajectory RMSE is computed
    :return: dict with the observed difference RMSE_A - RMSE_B, 95 % CI and
             the bootstrap p-value of the hypothesis 'A is not better'
    """
    # mean squared error of each window over its trajectory, for both models (N,)
    se_a = ((pred_a[:, :n_steps] - y_true[:, :n_steps]) ** 2).mean(axis=1)
    se_b = ((pred_b[:, :n_steps] - y_true[:, :n_steps]) ** 2).mean(axis=1)
    # block label = subject + calendar day, e.g. '570_2021-12-20'
    block = (meta["subject_id"].astype(str) + "_" + meta["time"].dt.date.astype(str)).to_numpy()

    # Sum and count of squared errors per block -> cheap resampling
    df = pd.DataFrame({"block": block, "a": se_a, "b": se_b})
    agg = df.groupby("block").agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    a, b, n = agg["a"].to_numpy(), agg["b"].to_numpy(), agg["n"].to_numpy()

    # Each bootstrap sample draws as many blocks as there are, with replacement:
    # idx has shape (n_boot, n_blocks) and every row is one resampled data set.
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(agg), size=(n_boot, len(agg)))
    # RMSE of each resampled data set = sqrt(sum of squared errors / number of windows)
    diffs = np.sqrt(a[idx].sum(1) / n[idx].sum(1)) - np.sqrt(b[idx].sum(1) / n[idx].sum(1))
    observed = np.sqrt(a.sum() / n.sum()) - np.sqrt(b.sum() / n.sum())
    # Negative difference = A has the lower error. The p-value is the share of
    # resamples in which A is *not* better (difference >= 0).
    return {"rmse_diff": observed,
            "ci_low": np.percentile(diffs, 2.5),
            "ci_high": np.percentile(diffs, 97.5),
            "p_value": float((diffs >= 0).mean())}


# ===========================================================================
# Risk prediction
# ===========================================================================
def best_f1_threshold(y_true, prob):
    """
    Threshold that maximises F1 (chosen on validation data, then fixed).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    # clip avoids 0 / 0 where precision and recall are both zero
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # precision / recall have one more entry than thresholds (the point recall = 0),
    # so the last F1 value has no threshold and is skipped
    return float(thresholds[np.argmax(f1[:-1])])


def alarm_episodes(y_true, y_alarm, meta):
    """
    Turn per-window alarms into alarm *episodes*.

    A prediction is made every 5 minutes, so one real warning usually shows
    up in several consecutive windows. Consecutive alarms (same subject,
    5 minutes apart) are merged into one episode. An episode is a false
    alarm if none of its windows is followed by a real event.

    :return: (number of episodes, number of false episodes, monitored days)
    """
    df = meta[["subject_id", "time"]].copy()
    df["alarm"] = y_alarm.astype(bool)
    df["label"] = y_true.astype(bool)
    df = df.sort_values(["subject_id", "time"])

    # timestamps drift slightly around 5 min after rounding, so allow < 2 steps
    gap = df["time"].diff() >= pd.Timedelta(minutes=2 * SAMPLE_MIN)
    new_subject = df["subject_id"] != df["subject_id"].shift()
    # An episode starts at an alarm whose predecessor was no alarm, or that follows a
    # gap in the windows, or that belongs to the next subject.
    starts = df["alarm"] & (~df["alarm"].shift(fill_value=False) | gap | new_subject)
    # cumulative sum gives every window the number of the episode it belongs to
    df["episode"] = starts.cumsum()
    # True if at least one window of the episode was followed by a real event
    episodes = df[df["alarm"]].groupby("episode")["label"].any()

    # monitored time = one window every 5 minutes; 1440 minutes per day
    days = len(df) * SAMPLE_MIN / 1440
    return len(episodes), int((~episodes).sum()), days


def risk_metrics(y_true, prob, threshold, meta):
    """
    All metrics requested in the project for one event type.

    :param y_true: (N,) 0/1 labels
    :param prob: (N,) predicted probability (or any score for AUROC/AUPRC)
    :param threshold: alarm threshold on prob
    :param meta: window metadata (for false alarms per day)
    :return: dict
    """
    # 0/1 alarm decision per window at the fixed (validation) threshold
    y_alarm = (prob >= threshold).astype(int)
    n_episodes, n_false, days = alarm_episodes(y_true, y_alarm, meta)
    # AUROC / AUPRC are undefined if a subset has only one class (e.g. no hypos at all)
    has_both = 0 < y_true.sum() < len(y_true)
    return {"prevalence": y_true.mean(),
            "threshold": threshold,
            "recall": recall_score(y_true, y_alarm, zero_division=0),
            "precision": precision_score(y_true, y_alarm, zero_division=0),
            "f1": f1_score(y_true, y_alarm, zero_division=0),
            "auroc": roc_auc_score(y_true, prob) if has_both else np.nan,
            "auprc": average_precision_score(y_true, prob) if has_both else np.nan,
            "alarm_time_%": 100 * y_alarm.mean(),
            "alarm_episodes_per_day": n_episodes / days,
            "false_alarms_per_day": n_false / days,
            "false_alarm_ratio": n_false / max(n_episodes, 1)}


def expected_calibration_error(y_true, prob, n_bins=10):
    """
    ECE: average gap between predicted probability and observed frequency.
    """
    # 10 equally wide probability bins 0-0.1, 0.1-0.2, ...; clip puts prob = 1.0 into the last bin
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            # gap between mean predicted probability and observed event rate in the bin,
            # weighted by the share of windows that fall into the bin
            ece += mask.mean() * abs(prob[mask].mean() - y_true[mask].mean())
    return ece


def bootstrap_metric_difference(y_true, score_a, score_b, meta, metric_fn, n_boot=500, seed=0):
    """
    Block bootstrap (subject-days) of the difference metric(A) - metric(B), e.g. AUPRC.
    Used for risk metrics that are not a simple mean over windows.

    :param metric_fn: function(y_true, score) -> float, e.g. average_precision_score
    :return: dict with observed difference, 95 % CI and p-value of 'A is not better'
    """
    block = (meta["subject_id"].astype(str) + "_" + meta["time"].dt.date.astype(str)).to_numpy()
    _, block_id = np.unique(block, return_inverse=True)
    # window indices of every subject-day, so a resample can be put together block by block
    members = [np.where(block_id == b)[0] for b in range(block_id.max() + 1)]

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        # draw subject-days with replacement and collect all their windows
        idx = np.concatenate([members[b] for b in rng.integers(0, len(members), len(members))])
        # skip the (rare) resample without any event, where AUPRC is not defined
        if 0 < y_true[idx].sum() < len(idx):
            diffs.append(metric_fn(y_true[idx], score_a[idx]) - metric_fn(y_true[idx], score_b[idx]))
    diffs = np.array(diffs)
    # Positive difference = A has the higher (better) metric. p = share of resamples
    # in which A is not better.
    return {"diff": metric_fn(y_true, score_a) - metric_fn(y_true, score_b),
            "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5),
            "p_value": float((diffs <= 0).mean())}


def per_subject_summary(y_true, y_pred, meta, horizons=HORIZONS):
    """
    Metric of the OhioT1DM BGLP challenge: RMSE / MAE computed per subject and
    then averaged over subjects (mean +- sample std). Unlike the pooled RMSE,
    every subject has the same weight regardless of how many windows it has.
    (Reporting convention adopted from M. A. Benchohra, glucose-forecasting-ohiot1dm, 2026.)

    :return: (per-subject DataFrame, summary DataFrame with mean / std per horizon)
    """
    rows = []
    for subject_id in sorted(meta["subject_id"].unique()):
        # the windows of one subject only
        mask = (meta["subject_id"] == subject_id).to_numpy()
        err = horizon_errors(y_true[mask], y_pred[mask], horizons)
        err.insert(0, "subject_id", subject_id)
        rows.append(err)
    per_subject = pd.concat(rows, ignore_index=True)
    # std is the sample standard deviation over subjects (pandas default ddof = 1)
    summary = per_subject.groupby("horizon_min")[["rmse_end", "mae_end"]].agg(["mean", "std"])
    return per_subject, summary


def forecast_event_scores(pred, n_steps, min_steps=3):
    """
    Turn a forecasted trajectory into event scores, so a point forecaster can be
    used (and threshold-tuned) like a classifier.

    The score is the most extreme 15-min plateau within the first n_steps:
    - hyper score = max over k of min(G_k, G_k+1, G_k+2)   (glucose stays above it for 15 min)
    - hypo score  = -(min over k of max(G_k, G_k+1, G_k+2)) (negated, so higher = more risk)
    Thresholding at 180 / -70 reproduces the event definition on the forecast exactly.

    :return: (N, 2) array [hypo_score, hyper_score]
    """
    seg = pred[:, :n_steps]
    # all runs of 3 consecutive forecast steps: shape (N, n_steps - 2, 3)
    windows = np.lib.stride_tricks.sliding_window_view(seg, min_steps, axis=1)
    # value the forecast stays above (hyper) or below (hypo) for a full 15 minutes,
    # taken at the most extreme position within the horizon
    hyper = windows.min(axis=2).max(axis=1)
    hypo = windows.max(axis=2).min(axis=1)
    return np.stack([-hypo, hyper], axis=1)


# ===========================================================================
# Clinical evaluation of the forecasts (Lecture 4: time lag and error grid)
# ===========================================================================
def time_lag(y_true, y_pred, meta, n_steps):
    """
    Time lag of the forecast at horizon n_steps, per subject.

    The H-step forecasts are put on a time axis (target time t + H) and shifted back
    by k = 0..n_steps steps; the lag is the shift with the highest correlation
    between the shifted forecast and the real glucose. A forecast that only repeats
    the last reading (persistence) has a lag of H; a perfect forecast has a lag of 0.

    :param y_true: (N, H) mg/dL
    :param y_pred: (N, H) mg/dL
    :param meta: DataFrame with subject_id and time (of t) per window
    :param n_steps: forecast step to evaluate (6, 12 or 24)
    :return: Series of time lag in minutes per subject
    """
    target_time = meta["time"] + pd.Timedelta(minutes=n_steps * SAMPLE_MIN)
    lags = {}
    for subject, idx in meta.groupby("subject_id").groups.items():
        true = pd.Series(y_true[idx, n_steps - 1], index=target_time[idx])
        pred = pd.Series(y_pred[idx, n_steps - 1], index=target_time[idx])
        corr = []
        for k in range(n_steps + 1):
            # forecast for time tau compared with the real glucose k steps earlier
            shifted_true = true.copy()
            shifted_true.index = shifted_true.index + pd.Timedelta(minutes=k * SAMPLE_MIN)
            common = pred.index.intersection(shifted_true.index)
            corr.append(np.corrcoef(pred[common], shifted_true[common])[0, 1])
        lags[subject] = int(np.argmax(corr)) * SAMPLE_MIN
    return pd.Series(lags, name="time_lag_min")


def clarke_zones(reference, prediction):
    """
    Clarke error grid zone of every prediction (Clarke et al. 1987).

    A clinically accurate (within 20 % or both hypoglycaemic), B benign error,
    C over-correction, D failure to detect hypo- or hyperglycaemia,
    E erroneous treatment (hypo read as hyper or the other way round).

    :param reference: real glucose in mg/dL
    :param prediction: predicted glucose in mg/dL
    :return: array of zone letters 'A'-'E'
    """
    x, y = np.asarray(reference, dtype=float), np.asarray(prediction, dtype=float)
    zone = np.full(x.shape, "B", dtype="<U1")
    # the order matters: later rules overwrite earlier ones where the regions overlap
    zone[((x >= 240) & (y >= 70) & (y <= 180)) | ((x <= 175 / 3) & (y >= 70) & (y <= 180))
         | ((x >= 175 / 3) & (x <= 70) & (y >= 6 / 5 * x))] = "D"
    zone[((x >= 70) & (x <= 290) & (y >= x + 110)) | ((x >= 130) & (x <= 180) & (y <= 7 / 5 * x - 182))] = "C"
    zone[((x <= 70) & (y >= 180)) | ((x >= 180) & (y <= 70))] = "E"
    zone[((x <= 70) & (y <= 70)) | (np.abs(y - x) <= 0.2 * x)] = "A"
    return zone


def error_grid_by_range(y_true, y_pred, n_steps):
    """
    Share of Clarke zones at horizon n_steps, separately for the hypo- (<= 70 mg/dL),
    eu- (70-180 mg/dL) and hyperglycaemic (> 180 mg/dL) range of the real glucose,
    as in the CG-EGA of Lecture 4 (point accuracy only, without the rate-of-change grid).

    :param y_true: (N, H) mg/dL
    :param y_pred: (N, H) mg/dL
    :param n_steps: forecast step to evaluate (6, 12 or 24)
    :return: DataFrame, rows = range, columns = % of predictions in zones A-E and n
    """
    x, y = y_true[:, n_steps - 1], y_pred[:, n_steps - 1]
    zones = pd.Series(clarke_zones(x, y))
    ranges = pd.cut(x, [-np.inf, 70, 180, np.inf], labels=["hypo", "eu", "hyper"])
    table = pd.crosstab(ranges, zones, normalize="index").reindex(columns=list("ABCDE"), fill_value=0) * 100
    table["n"] = pd.Series(ranges).value_counts()
    return table
