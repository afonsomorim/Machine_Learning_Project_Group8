"""The temporal validation of the group's notebooks: the temporal holdout, the 90-day gap and the time folds.

It is defined here once, so that every notebook uses the same rows: notebook 01 (Business and Data Understanding) reads the split for its checks,
notebook 02 (Data Cleaning, Preparation and Feature Engineering) builds it, and notebooks 03 (Classification: Target Analysis, Feature Selection, Modeling and Interpretability) and 04 (Regression: Target Construction and Analysis, Feature Selection, Modeling and Explainability) fit and assess the models on it.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


GAP_DAYS = 90            # the target looks 90 days ahead
VALIDATION_SHARE = 0.2   # the last 20% of the purchases, in time, validate
N_SPLITS = 4             # validation blocks of the cross-validation
BLOCK_SIZE = 800         # rows in each of those blocks
SEARCH_SPLITS = 3        # inner folds of the hyperparameter tuning


def gap_in_rows(dates, days=GAP_DAYS):
    """Largest number of purchases inside any window of `days` days, for dates sorted in time.

    `TimeSeriesSplit(gap=...)` counts rows, not days, so this count is the gap that keeps at least `days` days
    between every training part and its validation part.
    """
    values = pd.to_datetime(pd.Series(dates)).to_numpy()
    # for each purchase, the position of the first purchase at most `days` days before it
    window_start = np.searchsorted(values, values - np.timedelta64(days, "D"))
    return int((np.arange(len(values)) - window_start).max())   # the most purchases any such window holds


def temporal_split(features, target, dates, *, share=VALIDATION_SHARE, gap_days=GAP_DAYS):
    """Split rows sorted by date into training and validation rows, `gap_days` apart.

    The last `share` of the rows validate; the training rows end `gap_days` before the first validation date, and
    the rows in between are left out. Returns X_train, X_val, y_train, y_val.
    """
    dates = pd.to_datetime(pd.Series(dates, index=features.index))
    # the split takes the last rows as validation, so the rows must be in time order
    if not dates.is_monotonic_increasing:
        raise ValueError("sort the rows by date before splitting")
    validation_start = dates.iloc[int(len(dates) * (1 - share))]   # the date of the first validation row
    in_validation = dates >= validation_start
    # training rows end gap_days before validation; the rows in the gap are in neither part
    in_train = dates < validation_start - pd.Timedelta(days=gap_days)
    return features[in_train], features[in_validation], target[in_train], target[in_validation]


def time_folds(train_dates, *, gap_days=GAP_DAYS):
    """The cross-validation folds and the inner folds of the hyperparameter tuning.

    `folds` holds N_SPLITS validation blocks of BLOCK_SIZE rows; `search_folds` has no fixed block size, so it also
    fits inside the smaller training parts of nested cross-validation. Both keep `gap_days` between training and
    validation. Returns folds, search_folds, gap_rows.
    """
    gap_rows = gap_in_rows(train_dates, gap_days)   # the gap in days, turned into rows
    # the cross-validation folds: fixed validation blocks after a growing training part
    folds = TimeSeriesSplit(n_splits=N_SPLITS, test_size=BLOCK_SIZE, gap=gap_rows)
    # the inner folds of the tuning, with no fixed block size
    search_folds = TimeSeriesSplit(n_splits=SEARCH_SPLITS, gap=gap_rows)
    return folds, search_folds, gap_rows
