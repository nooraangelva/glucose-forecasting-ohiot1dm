"""
Tests for cleaning, windowing and labelling, with a focus on the leakage rules:
nothing after the prediction time t may enter the model input.
"""
import numpy as np
import pandas as pd

from bgforecast import data
from bgforecast.config import MAX_HISTORY, MAX_HORIZON


# ---------------------------------------------------------------------------
# Gap filling
# ---------------------------------------------------------------------------
def test_short_gaps_are_interpolated_long_gaps_stay_missing():
    values = np.array([1, np.nan, np.nan, 4, 5, np.nan, np.nan, np.nan, np.nan, 10], dtype=float)
    filled = data.fill_short_gaps(values, max_gap=3, method="linear")
    np.testing.assert_allclose(filled[:5], [1, 2, 3, 4, 5])
    assert np.isnan(filled[5:9]).all()          # gap of 4 > max_gap is not filled


def test_no_imputation_keeps_all_gaps():
    values = np.array([1, np.nan, 3], dtype=float)
    assert np.isnan(data.fill_short_gaps(values, method="none")[1])


def test_forward_fill_uses_only_the_past():
    values = np.array([1, np.nan, np.nan, 7], dtype=float)
    np.testing.assert_allclose(data.fill_short_gaps(values, max_gap=6, method="ffill"), [1, 1, 1, 7])


# ---------------------------------------------------------------------------
# Insulin / carbs on board
# ---------------------------------------------------------------------------
def test_on_board_kernel_starts_at_one_and_decays():
    kernel = data.on_board_kernel(peak_min=55, duration_min=360)
    assert kernel[0] == 1.0
    assert np.all(np.diff(kernel) <= 0)
    assert kernel[-1] < 0.02


def test_causal_convolution_ignores_future_events():
    events = np.zeros(50)
    events[10] = 5.0
    base = data.causal_convolve(events, data.INSULIN_KERNEL)
    events_future = events.copy()
    events_future[30] = 8.0                       # an event in the future of t = 29
    changed = data.causal_convolve(events_future, data.INSULIN_KERNEL)
    np.testing.assert_allclose(base[:30], changed[:30])
    assert base[9] == 0.0 and base[10] == 5.0     # nothing before the event


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def test_clean_subject_fills_events_and_basal(raw_subject):
    raw_subject.loc[50, "bolus"] = 3.0
    clean = data.clean_subject(raw_subject)
    assert clean["basal"].eq(1.0).all()          # forward filled set-point
    assert clean["bolus"].sum() == 3.0 and clean["bolus"].isna().sum() == 0
    assert clean.loc[49, "iob"] == 0.0 and clean.loc[50, "iob"] == 3.0


def test_train_and_test_file_are_cleaned_as_one_series(raw_subject):
    # a bolus at the end of the training file must still be 'on board' in the test file
    raw_subject.loc[199, "bolus"] = 4.0
    clean = data.clean_subject(raw_subject)
    first_test = clean[clean["file_split"] == "test"].iloc[0]
    assert 0 < first_test["iob"] < 4.0


# ---------------------------------------------------------------------------
# Windowing and leakage rules
# ---------------------------------------------------------------------------
def _windows(raw, **kwargs):
    return data.build_windows(data.clean_all(raw), **kwargs)


def test_target_is_exactly_one_step_after_last_input(raw_subject):
    ws = _windows(raw_subject)
    # cbg = index + 100, so the last input encodes t and y[:, k] must encode t + k + 1
    t = ws.X[:, -1, 0]
    np.testing.assert_allclose(ws.y[:, 0], t + 1)
    np.testing.assert_allclose(ws.y[:, -1], t + MAX_HORIZON)
    # and no history value lies at or after the first target
    assert (ws.X[:, :, 0].max(axis=1) < ws.y[:, 0]).all()


def test_history_is_contiguous_and_ends_at_t(raw_subject):
    ws = _windows(raw_subject)
    np.testing.assert_allclose(np.diff(ws.X[:, :, 0], axis=1), 1.0)
    assert ws.X.shape[1] == MAX_HISTORY


def test_windows_do_not_cross_the_train_test_boundary(raw_subject):
    ws = _windows(raw_subject)
    boundary = 100 + 200                          # cbg value of the first test sample
    train = ws.meta["file_split"].to_numpy() == "train"
    assert (ws.y[train].max(axis=1) < boundary).all()
    assert (ws.X[~train, :, 0].min(axis=1) >= boundary).all()


def test_window_with_imputed_cgm_at_t_is_rejected(make_subject):
    cbg = np.arange(300, dtype=float) + 100
    cbg[100] = np.nan                             # single missing reading -> interpolated
    ws = _windows(make_subject(cbg=cbg))
    times_t = set(ws.meta["time"])
    t_missing = pd.Timestamp("2021-01-01") + pd.Timedelta(minutes=5 * 100)
    assert t_missing not in times_t               # interpolation at t would use t+1

    # the safeguard is what removes it: without it the leaky window appears
    ws_leaky = _windows(make_subject(cbg=cbg), require_obs_at_t=False)
    assert t_missing in set(ws_leaky.meta["time"])


def test_imputed_targets_are_never_used(make_subject):
    cbg = np.arange(300, dtype=float) + 100
    cbg[120] = np.nan
    ws = _windows(make_subject(cbg=cbg))
    assert np.isfinite(ws.y).all()
    assert not np.isclose(ws.y, 220.0).any()      # the imputed value (index 120) is never a target


def test_windows_touching_a_long_gap_are_dropped(make_subject):
    cbg = np.arange(300, dtype=float) + 100
    cbg[100:120] = np.nan                         # 100 min gap, longer than the 30 min limit
    ws = _windows(make_subject(cbg=cbg))
    assert np.isfinite(ws.X).all()
    touches = (ws.X[:, :, 0] >= 200) & (ws.X[:, :, 0] < 220)
    assert not touches.any()


def test_future_covariates_contain_no_future_events(raw_subject):
    raw_subject.loc[150, "bolus"] = 5.0
    clean = data.clean_all(raw_subject)
    ws = data.build_windows(clean)
    f = {name: i for i, name in enumerate(ws.features)}
    # window ending at t = 149 (cbg value 249) must not know about the bolus at 150
    i = int(np.where(ws.X[:, -1, 0] == 249)[0][0])
    assert ws.future[i, :, f["bolus"]].sum() == 0
    assert ws.future[i, :, f["iob"]].sum() == 0
    # window ending at t = 150 sees the bolus decaying in its future covariates
    j = int(np.where(ws.X[:, -1, 0] == 250)[0][0])
    assert ws.future[j, 0, f["iob"]] < 5.0 and ws.future[j, 0, f["iob"]] > 0
    assert np.all(np.diff(ws.future[j, :, f["iob"]]) <= 0)


# ---------------------------------------------------------------------------
# Labels, scaling, splits
# ---------------------------------------------------------------------------
def test_event_needs_three_consecutive_readings():
    y = np.full((3, 12), 120.0)
    y[0, 2:4] = 60       # only 10 min below 70 -> no event
    y[1, 2:5] = 60       # 15 min below 70 -> event
    y[2, 10:13] = 60     # starts within 60 min but only 2 readings inside the horizon
    labels = data.event_labels(y, n_steps=12, threshold=70, below=True)
    np.testing.assert_array_equal(labels, [0, 1, 0])


def test_hyper_label_and_horizon_prefix():
    y = np.full((1, 24), 150.0)
    y[0, 15:20] = 200
    assert data.event_labels(y, 12, 180, below=False)[0] == 0   # after 60 min
    assert data.event_labels(y, 24, 180, below=False)[0] == 1


def test_scaler_uses_training_statistics_only(raw_subject):
    ws = _windows(raw_subject)
    train = ws.subset((ws.meta["file_split"] == "train").to_numpy())
    test = ws.subset((ws.meta["file_split"] == "test").to_numpy())
    scaler = data.FeatureScaler().fit(train.X)
    X, F, y = scaler.transform(test)
    np.testing.assert_allclose(X[..., 0] * scaler.std_[0] + scaler.mean_[0], test.X[..., 0], rtol=1e-5)
    assert (F[:, :, 0] == 0).all()               # future glucose is a placeholder
    np.testing.assert_allclose(scaler.inverse_cbg(y), test.y, rtol=1e-5)


def test_experiment_sets_are_subject_disjoint(make_subject):
    raw = pd.concat([make_subject(subject_id=s, cohort=c)
                     for s, c in [("a", "2018"), ("b", "2018"), ("c", "2020"), ("d", "2020")]])
    ws = data.build_windows(data.clean_all(raw))
    split = {"train": ["a", "c"], "val": ["b"], "test": ["d"]}
    sets = data.make_experiment_sets(ws, split)
    assert set(sets["train"].meta["subject_id"]) == {"a", "c"}
    assert set(sets["val"].meta["subject_id"]) == {"b"}
    assert set(sets["test"].meta["subject_id"]) == {"d"}
    assert set(sets["test"].meta["file_split"]) == {"test"}
    assert set(sets["personal"].meta["file_split"]) == {"train"}
    assert set(sets["personal"].meta["subject_id"]) == {"d"}


def test_subject_split_is_stratified_and_complete(make_subject):
    raw = pd.concat([make_subject(subject_id=str(i), cohort="2018" if i < 6 else "2020") for i in range(12)])
    split = data.make_subject_split(raw)
    all_subjects = split["train"] + split["val"] + split["test"]
    assert sorted(all_subjects) == sorted(str(i) for i in range(12))
    assert len(split["test"]) == 4 and len(split["val"]) == 2
    test_cohorts = raw.drop_duplicates("subject_id").set_index("subject_id").loc[split["test"], "cohort"]
    assert test_cohorts.value_counts().to_dict() == {"2018": 2, "2020": 2}
