"""
Loading, cleaning and windowing of the OhioT1DM data.

Pipeline used by every notebook:

    load_raw()  ->  clean_subject() for each file  ->  build_windows()

The most important rule is that **no information after the prediction time t
is used as model input**. This is enforced in three places:

1. Missing CGM values are only interpolated inside the *history* and a window
   is only kept if the CGM value at time t itself is a real measurement, so
   the right end of every interpolated gap lies at or before t.
2. Insulin-on-board / carbs-on-board are causal convolutions of past events.
3. The covariates used during the autoregressive rollout (``future``) are
   computed *as known at time t*: no new boluses or meals, decayed IOB/COB,
   last basal rate and the (deterministic) time of day.
"""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .config import (RAW_DATA_DIR, PROCESSED_DIR, SAMPLE_MIN, MAX_HISTORY,
                     MAX_HORIZON, HYPO_THR, HYPER_THR, MIN_EVENT_STEPS, SEED)

# Column renames for the processed Kaggle csv files
COLUMN_NAMES = {
    "5minute_intervals_timestamp": "timestamp",
    "carbInput": "carbs",
}

# All features that are created by clean_subject(); cbg must stay first
# because the models treat feature 0 as the glucose channel.
ALL_FEATURES = ["cbg", "basal", "bolus", "carbs", "iob", "cob", "tod_sin", "tod_cos"]

# Feature sets compared in the experiments
FEATURE_SETS = {
    # Step 1 of the project: CGM history only
    "cgm": ["cbg"],
    # Step 2a: raw event signals as they are logged (sparse spikes)
    "raw_ctx": ["cbg", "basal", "bolus", "carbs", "tod_sin", "tod_cos"],
    # Step 2b: physiologically motivated, smooth versions of the same events
    "physio_ctx": ["cbg", "basal", "iob", "cob", "tod_sin", "tod_cos"],
}


# ===========================================================================
# 1. Loading
# ===========================================================================
def load_raw(data_dir=RAW_DATA_DIR):
    """
    Read all 24 processed csv files (12 subjects x train/test) into one frame.

    The timestamp column is stored in units of 5 minutes since the Unix
    epoch, so multiplying by 300 s gives a real (de-identified) date-time.
    The 2020 cohort has shifted years, but the time of day is preserved.

    :param data_dir: folder that contains Ohio2018_processed and Ohio2020_processed
    :return: long pandas DataFrame with one row per 5-minute sample
    """
    records = []
    for path in sorted(data_dir.glob("*/*/*.csv")):
        df = pd.read_csv(path).rename(columns=COLUMN_NAMES)
        # subject_id / cohort / file_split are parsed from the path and added as constant columns,
        # e.g. 'Ohio Data/Ohio2018_processed/train/559-ws-training_processed.csv'
        df["subject_id"] = path.stem.split("-")[0]
        df["cohort"] = path.parent.parent.name.replace("Ohio", "").replace("_processed", "")
        df["file_split"] = path.parent.name  # 'train' or 'test' (temporal split of Ohio)
        # 5-minute units -> seconds -> datetime; rounding removes tiny float offsets
        df["time"] = pd.to_datetime(df["timestamp"] * SAMPLE_MIN * 60, unit="s").dt.round("min")
        records.append(df)

    df_all = pd.concat(records, ignore_index=True)
    # identification columns first, measurements after them
    first_cols = ["subject_id", "cohort", "file_split", "time"]
    return df_all[first_cols + [c for c in df_all.columns if c not in first_cols]]


# ===========================================================================
# 2. Cleaning
# ===========================================================================
def nan_run_lengths(values):
    """
    For every element return the length of the NaN run it belongs to (0 for
    observed values). Used to separate short sensor dropouts from long gaps.

    :param values: 1D array-like
    :return: numpy int array of the same length
    """
    is_nan = pd.Series(np.isnan(values))
    # a new run starts wherever NaN / not-NaN changes; cumsum numbers the runs 1, 2, 3, ...
    run_id = (is_nan != is_nan.shift()).cumsum()
    # number of NaNs in each run, broadcast back to every element of that run
    run_len = is_nan.groupby(run_id).transform("sum")
    return np.where(is_nan, run_len, 0).astype(int)


def fill_short_gaps(values, max_gap=6, method="linear"):
    """
    Impute CGM gaps that are at most ``max_gap`` samples long.

    Gaps longer than that (sensor change, warm-up, device removed) stay NaN
    so every window touching them is discarded later.

    :param values: 1D numpy array with NaN for missing CGM
    :param max_gap: longest gap (in samples) that is imputed, 6 = 30 min
    :param method: 'linear' (interpolation), 'ffill' (last value carried
                   forward) or 'none' (no imputation at all)
    :return: imputed numpy array (float)
    """
    series = pd.Series(values, dtype=float)
    if method == "none" or max_gap == 0:
        return series.to_numpy()

    # First fill *every* gap, then keep the filled values only for the short gaps.
    # limit_area="inside": no extrapolation before the first / after the last reading.
    if method == "linear":
        filled = series.interpolate(method="linear", limit_area="inside")
    elif method == "ffill":
        filled = series.ffill()
    else:
        raise ValueError(f"Unknown gap filling method: {method}")

    short_gap = nan_run_lengths(values) <= max_gap
    out = series.copy()
    out[short_gap] = filled[short_gap]
    return out.to_numpy()


def on_board_kernel(peak_min, duration_min):
    """
    Fraction of a bolus / meal that is still 'on board' after t minutes.

    Uses the remaining-mass curve of a two-compartment absorption model
    (gamma distribution with shape 2): r(t) = (1 + t/T) * exp(-t/T),
    where T is the time of peak action. r(0) = 1 and r -> 0 for t >> T.

    :param peak_min: time to peak action (minutes)
    :param duration_min: length of the kernel (minutes), afterwards r = 0
    :return: numpy array, one value per 5-minute step starting at t = 0
    """
    # t = 0, 5, 10, ... duration_min minutes after the bolus / meal
    t = np.arange(0, duration_min + SAMPLE_MIN, SAMPLE_MIN, dtype=float)
    return (1.0 + t / peak_min) * np.exp(-t / peak_min)


# Time constants of insulin (55 min) and CHO (40 min) absorption from Hovorka et al. (2004)
INSULIN_KERNEL = on_board_kernel(peak_min=55, duration_min=360)
CARB_KERNEL = on_board_kernel(peak_min=40, duration_min=240)


def causal_convolve(events, kernel):
    """
    Causal convolution: out[t] = sum_{m >= 0} events[t - m] * kernel[m].
    Only past and present events contribute, nothing from the future.
    """
    # np.convolve returns len(events) + len(kernel) - 1 values; the first len(events)
    # are exactly the causal sums (the tail would be the decay after the last sample)
    return np.convolve(events, kernel)[: len(events)]


def clean_subject(df, gap_method="linear", max_gap=6):
    """
    Clean all data of one subject.

    The Ohio test file starts exactly where the training file ends, so both
    files are cleaned as one continuous series. This way the basal rate and
    insulin / carbs on board at the start of the test file correctly include
    events from the end of the training file (which lie in the past).

    Steps
    - CGM: keep a mask of real measurements, impute only short gaps
    - basal: rate in U/h, forward filled (it is a set-point). Only the very
      first rows of a recording, before any basal is logged, are back filled
    - bolus / carbs: event amounts, missing means 'no event' -> 0
    - IOB / COB: causal convolution of bolus / carbs with absorption kernels
    - time of day encoded as sin / cos so 23:55 and 00:00 are close
    - heart rate, GSR and finger sticks are kept but not used as features:
      HR exists only for the 2018 cohort and finger sticks are too sparse

    :param df: all rows of one subject from load_raw()
    :param gap_method: see fill_short_gaps()
    :param max_gap: longest gap (in samples) that is imputed
    :return: cleaned DataFrame sorted by time
    """
    # The boundary sample appears in both files -> keep the test copy ('train' sorts before 'test'
    # in descending order). The result stays sorted by time.
    df = (df.sort_values(["time", "file_split"], ascending=[True, False])
            .drop_duplicates("time", keep="last")
            .reset_index(drop=True))

    # cbg_raw / cbg_obs remember the real measurements: targets and the reading at t
    # must always be real, only the history may contain interpolated values
    df["cbg_raw"] = df["cbg"]
    df["cbg_obs"] = df["cbg"].notna()
    df["cbg"] = fill_short_gaps(df["cbg"].to_numpy(), max_gap=max_gap, method=gap_method)

    df["basal"] = df["basal"].ffill().bfill().fillna(0.0)
    df["bolus"] = df["bolus"].fillna(0.0)
    df["carbs"] = df["carbs"].fillna(0.0)

    # IOB / COB: smooth, physiologically motivated versions of the sparse event spikes
    df["iob"] = causal_convolve(df["bolus"].to_numpy(), INSULIN_KERNEL)
    df["cob"] = causal_convolve(df["carbs"].to_numpy(), CARB_KERNEL)

    # minutes since midnight mapped onto a circle (1440 minutes per day)
    minutes = df["time"].dt.hour * 60 + df["time"].dt.minute
    df["tod_sin"] = np.sin(2 * np.pi * minutes / 1440)
    df["tod_cos"] = np.cos(2 * np.pi * minutes / 1440)
    return df


def clean_all(df_raw, gap_method="linear", max_gap=6):
    """
    Apply clean_subject() to every subject and stack the results.
    """
    parts = [clean_subject(group, gap_method=gap_method, max_gap=max_gap)
             for _, group in df_raw.groupby("subject_id", sort=True)]
    return pd.concat(parts, ignore_index=True)


# ===========================================================================
# 3. Subject-wise split
# ===========================================================================
def make_subject_split(df, n_val_per_cohort=1, n_test_per_cohort=2, seed=SEED):
    """
    Draw a subject-wise train / validation / test split stratified by cohort
    (2018 and 2020 use different sensors and wristbands).

    :return: dict {'train': [...], 'val': [...], 'test': [...]}
    """
    rng = np.random.default_rng(seed)
    split = {"train": [], "val": [], "test": []}
    # per cohort (6 subjects each): 2 test, 1 validation, 3 training subjects
    for cohort, group in df.groupby("cohort"):
        # sort first so the seeded permutation does not depend on the row order
        subjects = sorted(group["subject_id"].unique())
        subjects = [str(s) for s in rng.permutation(subjects)]
        split["test"] += subjects[:n_test_per_cohort]
        split["val"] += subjects[n_test_per_cohort:n_test_per_cohort + n_val_per_cohort]
        split["train"] += subjects[n_test_per_cohort + n_val_per_cohort:]
    return {key: sorted(value) for key, value in split.items()}


def save_split(split, path=PROCESSED_DIR / "subject_split.json"):
    """Store the split so every notebook uses exactly the same subjects."""
    with open(path, "w") as f:
        json.dump(split, f, indent=2)


def load_split(path=PROCESSED_DIR / "subject_split.json"):
    """Read the split written by 02_preprocessing.ipynb."""
    with open(path) as f:
        return json.load(f)


def load_clean(path=PROCESSED_DIR / "ohio_clean.csv"):
    """
    Read the cleaned data written by 02_preprocessing.ipynb.
    """
    # read ids as strings: subject '540' must not become the integer 540
    df = pd.read_csv(path, parse_dates=["time"], dtype={"subject_id": str, "cohort": str})
    return df


# ===========================================================================
# 4. Windowing
# ===========================================================================
@dataclass
class WindowSet:
    """
    Container for supervised samples.

    X      (N, L, F)  history up to and including time t
    future (N, H, F)  covariates for t+1..t+H as known at time t
                      (column 0 = cbg is a placeholder and filled by the model)
    y      (N, H)     true CGM for t+1..t+H (always real measurements)
    meta   DataFrame  subject_id, cohort, file_split, time of t for every sample
    """
    X: np.ndarray
    future: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame
    features: list

    def __len__(self):
        return len(self.y)

    def subset(self, mask):
        """Select samples with a boolean mask (numpy array of length N)."""
        return WindowSet(self.X[mask], self.future[mask], self.y[mask],
                         self.meta[mask].reset_index(drop=True), list(self.features))

    def select(self, features, hist_len=None):
        """
        Keep only some feature columns (cbg first) and optionally only the
        last ``hist_len`` history steps.
        """
        idx = [self.features.index(f) for f in features]
        X = self.X[:, :, idx]
        if hist_len is not None:
            # keep the most recent steps, so time t stays the last element
            X = X[:, -hist_len:]
        return WindowSet(X, self.future[:, :, idx], self.y, self.meta, list(features))

    def labels(self, n_steps):
        """Hypo / hyper labels (N, 2) for a horizon of n_steps."""
        return np.stack([event_labels(self.y, n_steps, HYPO_THR, below=True),
                         event_labels(self.y, n_steps, HYPER_THR, below=False)], axis=1)


def future_covariates(df, horizon=MAX_HORIZON, features=ALL_FEATURES):
    """
    Covariates for every future step k = 1..H *as they are known at time t*.

    - cbg      : 0 placeholder (the model writes its own prediction here)
    - basal    : last basal rate at t (no knowledge of future changes)
    - bolus    : 0 (future boluses are unknown)
    - carbs    : 0 (future meals are unknown)
    - iob/cob  : decay of past boluses / meals only
    - tod      : deterministic clock time at t + k

    :return: array (n, H, F) where row t holds the covariates seen from t
    """
    n = len(df)
    # one (H, F) block per possible prediction time t; zeros = 'unknown / no event'
    out = np.zeros((n, horizon, len(features)), dtype=np.float32)
    minutes = (df["time"].dt.hour * 60 + df["time"].dt.minute).to_numpy()

    for k in range(1, horizon + 1):
        for j, feat in enumerate(features):
            if feat == "basal":
                # the basal rate set at t is assumed to continue
                out[:, k - 1, j] = df["basal"].to_numpy()
            elif feat == "iob":
                # sum_m bolus[t-m] * kernel[m + k] -> past boluses only.
                # Shifting the kernel by k gives the amount still on board k steps later;
                # the appended 0 keeps the kernel length >= 1 at the last step.
                out[:, k - 1, j] = causal_convolve(df["bolus"].to_numpy(),
                                                   np.r_[INSULIN_KERNEL[k:], 0.0])
            elif feat == "cob":
                out[:, k - 1, j] = causal_convolve(df["carbs"].to_numpy(),
                                                   np.r_[CARB_KERNEL[k:], 0.0])
            elif feat == "tod_sin":
                out[:, k - 1, j] = np.sin(2 * np.pi * (minutes + k * SAMPLE_MIN) / 1440)
            elif feat == "tod_cos":
                out[:, k - 1, j] = np.cos(2 * np.pi * (minutes + k * SAMPLE_MIN) / 1440)
            # cbg, bolus, carbs stay 0
    return out


def build_windows(df_clean, hist_len=MAX_HISTORY, horizon=MAX_HORIZON,
                  features=ALL_FEATURES, require_obs_at_t=True):
    """
    Slide over every subject file and create (history, future) samples.

    A sample at prediction time t is kept only if
    - all history features in [t-L+1, t] are available (no long gaps),
    - the CGM value at t is a real measurement (no interpolation from the
      future can leak into the history),
    - all H target values are real CGM measurements (we never evaluate or
      train on imputed targets).
    All horizons share the same samples, so results are comparable.

    :param df_clean: output of clean_all()
    :param hist_len: number of history steps L
    :param horizon: number of future steps H
    :param features: feature columns (cbg first)
    :param require_obs_at_t: see above, only disabled for ablations
    :return: WindowSet
    """
    X_list, fut_list, y_list, meta_list = [], [], [], []

    for (subject_id, file_split), group in df_clean.groupby(["subject_id", "file_split"], sort=True):
        # Windows are built per file (not per subject), so no window crosses the
        # boundary between the Ohio training and test file.
        group = group.sort_values("time").reset_index(drop=True)
        n = len(group)
        if n < hist_len + horizon:
            continue   # file too short for even one window

        values = group[features].to_numpy(dtype=np.float32)   # (n, F), may contain NaN in long gaps
        observed = group["cbg_obs"].to_numpy(dtype=bool)
        cbg_raw = group["cbg_raw"].to_numpy(dtype=np.float32)
        fut_all = future_covariates(group, horizon, features)

        # Candidate prediction times t (index of last history sample)
        t_idx = np.arange(hist_len - 1, n - horizon)

        # History windows (n_t, L, F) and target windows (n_t, H).
        # sliding_window_view creates views (no copies): row i of hist covers samples
        # i .. i+L-1, i.e. it ends at t_idx[i]. The targets start one step later ([1:]),
        # so targets[i] covers t+1 .. t+H of the same t.
        hist = sliding_window_view(values, (hist_len, len(features)))[:, 0][: len(t_idx)]
        target_obs = sliding_window_view(observed[1:], horizon)[t_idx]
        targets = sliding_window_view(cbg_raw[1:], horizon)[t_idx]

        # complete history (no long gap) and only real CGM readings as targets
        valid = np.isfinite(hist).all(axis=(1, 2)) & target_obs.all(axis=1)
        if require_obs_at_t:
            # the reading at t must be real: an interpolated value at t would have
            # been computed from the next real reading, which lies in the future
            valid &= observed[t_idx]

        X_list.append(hist[valid])
        fut_list.append(fut_all[t_idx[valid]])
        y_list.append(targets[valid])
        meta_list.append(pd.DataFrame({
            "subject_id": subject_id,
            "cohort": group["cohort"].iloc[0],
            "file_split": file_split,
            "time": group["time"].to_numpy()[t_idx[valid]],
        }))

    return WindowSet(np.concatenate(X_list).astype(np.float32),
                     np.concatenate(fut_list).astype(np.float32),
                     np.concatenate(y_list).astype(np.float32),
                     pd.concat(meta_list, ignore_index=True),
                     list(features))


# ===========================================================================
# 5. Labels and scaling
# ===========================================================================
def event_labels(y, n_steps, threshold, below=True, min_steps=MIN_EVENT_STEPS):
    """
    Binary event label: is the threshold crossed for at least ``min_steps``
    consecutive readings (= 15 minutes) within the first ``n_steps`` steps?

    :param y: (N, H) future CGM values
    :param n_steps: horizon length in steps (6, 12 or 24)
    :param threshold: 70 (hypo) or 180 (hyper) mg/dL
    :param below: True for hypo (< threshold), False for hyper (> threshold)
    :return: (N,) int array of 0 / 1
    """
    segment = y[:, :n_steps]
    # (N, n_steps) boolean: is the reading beyond the threshold at each step?
    beyond = segment < threshold if below else segment > threshold
    # all runs of min_steps consecutive readings within the horizon: (N, n_steps - min_steps + 1, min_steps);
    # an event = at least one run in which every reading is beyond the threshold
    runs = sliding_window_view(beyond, min_steps, axis=1)
    return runs.all(axis=2).any(axis=1).astype(int)


class FeatureScaler:
    """
    Standardise every feature with mean / std of the *training* data.
    The same statistics are applied to the history, the future covariates
    and the CGM targets (feature 0).
    """

    def fit(self, X):
        # all windows and time steps stacked: (N * L, F) -> one mean / std per feature
        flat = X.reshape(-1, X.shape[-1])
        self.mean_ = flat.mean(axis=0)
        # + 1e-6 avoids division by zero for a constant feature (e.g. no carbs logged)
        self.std_ = flat.std(axis=0) + 1e-6
        return self

    def transform(self, ws):
        """Return scaled copies (X, future, y) of a WindowSet."""
        # broadcasting: mean_ / std_ have shape (F,) and apply to the last axis
        X = (ws.X - self.mean_) / self.std_
        future = (ws.future - self.mean_) / self.std_
        future[:, :, 0] = 0.0  # glucose placeholder
        # targets are glucose, so they use the statistics of feature 0 (cbg)
        y = (ws.y - self.mean_[0]) / self.std_[0]
        return X.astype(np.float32), future.astype(np.float32), y.astype(np.float32)

    def inverse_cbg(self, values):
        """Scaled glucose -> mg/dL."""
        return values * self.std_[0] + self.mean_[0]


def prepare_sets(sets, features, hist_len):
    """
    Select features / history length and standardise every set with the
    statistics of the training subjects.

    :param sets: dict name -> WindowSet from make_experiment_sets() (must contain 'train')
    :param features: list of feature names with 'cbg' first, e.g. FEATURE_SETS["raw_ctx"]
    :param hist_len: number of 5-min history steps L to keep (the most recent L)
    :return: (dict set name -> scaled (X (N, L, F), future (N, H, F), y (N, H)), fitted FeatureScaler)
    """
    selected = {name: ws.select(features, hist_len=hist_len) for name, ws in sets.items()}
    # the scaler is fitted on the training subjects only and then applied to every set
    scaler = FeatureScaler().fit(selected["train"].X)
    return {name: scaler.transform(ws) for name, ws in selected.items()}, scaler


# ===========================================================================
# 6. Experiment sets
# ===========================================================================
def make_experiment_sets(ws, split):
    """
    Split windows into the sets used by all experiments.

    - train    : all data (train + test files) of the training subjects
    - val      : all data of the validation subjects (early stopping,
                 model / threshold selection)
    - test     : Ohio *test files* of the test subjects (never seen subjects)
    - personal : Ohio *training files* of the test subjects, only used for
                 personalisation in 06_personalisation.ipynb. They lie
                 strictly before the test files in time.

    :param ws: WindowSet of all subjects
    :param split: dict from load_split()
    :return: dict name -> WindowSet
    """
    subject = ws.meta["subject_id"].to_numpy()
    file_split = ws.meta["file_split"].to_numpy()
    # train / val / test are disjoint in *people*, not only in time
    is_test_subject = np.isin(subject, split["test"])
    return {
        "train": ws.subset(np.isin(subject, split["train"])),
        "val": ws.subset(np.isin(subject, split["val"])),
        "test": ws.subset(is_test_subject & (file_split == "test")),
        "personal": ws.subset(is_test_subject & (file_split == "train")),
    }
