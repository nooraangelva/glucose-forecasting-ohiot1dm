"""
Shared fixtures: small synthetic subjects in the same format as data.load_raw().

The tests never need the real OhioT1DM files (they are under a data use agreement),
so they can run anywhere, e.g. in continuous integration.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_raw_subject(subject_id="001", cohort="2018", n_train=200, n_test=100, cbg=None, seed=0):
    """
    One synthetic subject with a training and a test file on a 5-minute grid.
    CGM defaults to the sample index + 100, so every value encodes its own position in time:
    this makes it trivial to check which time step ended up where in a window.
    """
    n = n_train + n_test
    times = pd.date_range("2021-01-01 00:00", periods=n, freq="5min")
    values = np.arange(n, dtype=float) + 100.0 if cbg is None else np.asarray(cbg, dtype=float)
    df = pd.DataFrame({
        "subject_id": subject_id,
        "cohort": cohort,
        "file_split": ["train"] * n_train + ["test"] * n_test,
        "time": times,
        "cbg": values,
        "missing_cbg": np.isnan(values).astype(float),
        "finger": np.nan,
        "basal": np.nan,
        "bolus": np.nan,
        "carbs": np.nan,
        "hr": np.nan,
        "gsr": np.nan,
    })
    df.loc[0, "basal"] = 1.0
    return df


@pytest.fixture
def raw_subject():
    return make_raw_subject()


@pytest.fixture
def make_subject():
    return make_raw_subject
