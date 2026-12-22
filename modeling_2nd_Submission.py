"""The learned steps of notebooks 03 (Classification: Target Analysis, Feature Selection, Modeling and Interpretability) and 04 (Regression: Target Construction and Analysis, Feature Selection, Modeling and Explainability): the spend target, the preparation pipeline, its checks, and feature selection.

Preparation: steps 6a-6h of notebook 01 (Business and Data Understanding), Section 7.1, fitted on the training part
of each fold. Feature selection and `paired_delta`: relevance filters, wrappers, embedded methods and their votes.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, f_oneway, pearsonr, pointbiserialr
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import RFE
from sklearn.impute import KNNImputer
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler,
                                   TargetEncoder)
from sklearn.utils.parallel import Parallel, delayed

from data_understanding_2nd_Submission import TOL, cramers_v, rule_checks   # the same checks as notebook 01 (Business and Data Understanding)

TARGET = "repeat_purchase_90d"   # the target of notebook 03 (Classification: Target Analysis, Feature Selection, Modeling and Interpretability)
SPEND = "spend_next_90d"      # the target of notebook 04 (Regression: Target Construction and Analysis, Feature Selection, Modeling and Explainability)
MONEY = "Total a Pagar"       # the amount paid, with tax, the column the history columns add up
HORIZON = 90   # the days ahead the spend target looks, (date, date + 90]
NOT_FEATURES = [TARGET, SPEND, "customer_id", "purchase_date"]   # the two targets, an identifier and the date
NEW_FEATURES = ["recency_ratio", "gap_cv", "value_vs_usual", "value_per_line", "margin", "years_before_data",
                "discount_rate", "spend_trend_90", "purchase_weekday", "purchase_month"]   # notebook 02 (Data Cleaning, Preparation and Feature Engineering), Section 6
# log1p, a fixed list (notebook 01 (Business and Data Understanding), Sections 4.3.1 and 7): the 27 skewed columns and five new features (notebook 02 (Data Cleaning, Preparation and Feature Engineering), Section 6)
LOG1P = ["Total Desc_ Global", "Total Portes", "prior_mean_gap_days", "prior_std_gap_days",
         "days_since_previous_purchase", "invoice_count_current_purchase", "Total Desc_ Linha",
         "prior_min_purchase_value", "spend_30d", "Total Imp_", "Custo", "Total Bruto", "Total a Pagar",
         "Total Liquido", "prior_max_purchase_value", "spend_90d", "prior_purchase_count", "purchase_count_90d",
         "purchase_count_30d", "purchase_count_180d", "purchase_count_365d", "spend_180d", "prior_total_spend",
         "N_ Detalhes", "spend_365d", "prior_mean_purchase_value", "prior_std_purchase_value",
         "recency_ratio", "value_vs_usual", "value_per_line", "years_before_data", "discount_rate"]
ROLLING_SPEND = ["spend_30d", "spend_90d", "spend_180d", "spend_365d"]
ROLLING_COUNT = ["purchase_count_30d", "purchase_count_90d", "purchase_count_180d", "purchase_count_365d"]
COST_FLAG = "cost_was_zero"   # 1 where notebook 02 (Data Cleaning, Preparation and Feature Engineering) set a cost of 0 to missing (notebook 01 (Business and Data Understanding), Section 4.2.4)
FIRST_FLAG = "first_purchase"   # 1 where the customer has no earlier purchase (prior_purchase_count = 0)
REDUNDANT = 0.70              # above this, a pair of columns is one fact recorded twice
ERRORS = {"MAE": mean_absolute_error}   # metrics where lower is better
METRICS = {"F1": f1_score, **ERRORS}
FOLD_JOBS = 4                # the folds run in parallel; every result is the same as in sequence
SCALERS = {"robust": RobustScaler, "standard": StandardScaler, "min-max": MinMaxScaler}
ENCODER_SEED = 33            # the shuffle of the target encoder's internal folds, fixed for reproducible numbers


def feature_columns(frame, with_new=True):
    """The candidate numeric and categorical columns, with or without the new features of notebook 02 (Data Cleaning, Preparation and Feature Engineering)."""
    columns = [c for c in frame.columns if c not in NOT_FEATURES and (with_new or c not in NEW_FEATURES)]
    categorical = [c for c in columns if not pd.api.types.is_numeric_dtype(frame[c])]
    return [c for c in columns if c not in categorical], categorical


def negative_mae_if_finite(estimator, X, y):
    """The search score of notebook 04 (Regression: Target Construction and Analysis, Feature Selection, Modeling and Explainability): minus the MAE, or minus infinity when a prediction is not finite.

    Taken from the course file svm_scoring.py: a candidate on the logarithm of the spend whose prediction overflows
    when turned back into euros scores minus infinity, so the search can never choose it.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        prediction = estimator.predict(X)
    if not np.all(np.isfinite(prediction)):
        return -np.inf
    return -mean_absolute_error(y, prediction)


def previous_purchase_window(frame):
    """Rule 10: the smallest rolling window that counts a purchase holds the previous one."""
    return pd.Series(np.select([frame[c] >= 1 for c in ROLLING_COUNT], ["30", "90", "180", "365"], "over 365"),
                     index=frame.index)


# -- The spend target of notebook 04 (Regression: Target Construction and Analysis, Feature Selection, Modeling and Explainability) ---------------------------------------------------------------------------------

def missing_purchases(data):
    """The purchases absent from the file between two rows of the same customer, one purchase apart.

    The next row counts two purchases more than the current one in `prior_purchase_count`: the missing purchase is
    dated by the next row's date minus its `days_since_previous_purchase`, and its amount is the rise of
    `prior_total_spend` that the current purchase does not explain.
    """
    ordered = data.sort_values(["customer_id", "purchase_date"], kind="stable")
    following = ordered.groupby("customer_id")[["purchase_date", "prior_purchase_count", "prior_total_spend",
                                                "days_since_previous_purchase"]].shift(-1)
    gap = following["prior_purchase_count"] - ordered["prior_purchase_count"] == 2
    return pd.DataFrame({
        "customer_id": ordered.loc[gap, "customer_id"],
        "purchase_date": following.loc[gap, "purchase_date"]
        - pd.to_timedelta(following.loc[gap, "days_since_previous_purchase"], unit="D"),
        MONEY: following.loc[gap, "prior_total_spend"] - ordered.loc[gap, "prior_total_spend"]
        - ordered.loc[gap, MONEY]}).reset_index(drop=True)


def spend_target(data, recovered):
    """`spend_next_90d`: what the customer pays in the purchases of the next HORIZON days, (date, date + HORIZON].

    Returns the spend, how many recovered purchases the window holds, and whether it ends inside the file.
    """
    purchases = pd.concat([data[["customer_id", "purchase_date", MONEY]].assign(recovered=False),
                           recovered.assign(recovered=True)], ignore_index=True)
    by_customer = dict(tuple(purchases.groupby("customer_id")))
    rows = []
    for purchase_id, row in data[["customer_id", "purchase_date"]].iterrows():
        later = by_customer[row["customer_id"]]
        days = (later["purchase_date"] - row["purchase_date"]).dt.days
        inside = (days > 0) & (days <= HORIZON)
        rows.append({"ID": purchase_id, SPEND: later.loc[inside, MONEY].sum(),
                     "recovered in window": int((inside & later["recovered"]).sum())})
    target = pd.DataFrame(rows).set_index("ID")
    target["complete window"] = data["purchase_date"] + pd.Timedelta(days=HORIZON) <= data["purchase_date"].max()
    return target


class SubsetFolds:
    """The folds of a splitter kept to a subset of the rows: positions in the subset, the same periods in time."""

    def __init__(self, folds, keep):
        """Keep the rows where `keep` is True in every fold of `folds`, renumbered as positions in the subset."""
        # the position of each kept row inside the subset
        position = np.cumsum(np.asarray(keep, dtype=bool)) - 1
        kept = np.asarray(keep, dtype=bool)
        # each fold, without the rows that are not kept
        self.splits = [(position[fit_at[kept[fit_at]]], position[score_at[kept[score_at]]])
                       for fit_at, score_at in folds.split(np.zeros(len(kept)))]

    def split(self, X=None, y=None, groups=None):
        """Yield the training and validation positions of each fold, as a scikit-learn splitter does."""
        yield from self.splits

    def get_n_splits(self, X=None, y=None, groups=None):
        """The number of folds."""
        return len(self.splits)


class Preparation(TransformerMixin, BaseEstimator):
    """Steps 6a-6h, learned on the rows it is fitted on.

    The defaults are the decisions of notebook 01 (Business and Data Understanding); `fill`, `outliers`, `scaler` and `encoder` give the variants of
    the additional preprocessing (encoder: "one-hot", "ordinal" or "target"), `cost_flag` adds a 0/1 column for the former costs of 0, `first_flag` a 0/1
    column for the purchases with no earlier purchase, and `log1p_columns` replaces the list of step 6f (None:
    LOG1P; notebook 04 (Regression: Target Construction and Analysis, Feature Selection, Modeling and Explainability) passes the list of its own rows).
    """

    def __init__(self, numeric, categorical, fill="median", outliers="log1p", scaler="robust", encoder="one-hot",
                 cost_flag=False, first_flag=False, log1p_columns=None):
        """Store the settings; scikit-learn reads them back as the parameters of the step."""
        self.numeric = numeric
        self.categorical = categorical
        self.fill = fill
        self.outliers = outliers
        self.scaler = scaler
        self.encoder = encoder
        self.cost_flag = cost_flag
        self.first_flag = first_flag
        self.log1p_columns = log1p_columns

    def _rule_fills(self, X):
        """Steps 6a-6d, in their fixed order, on the raw values."""
        X = X.copy()
        n, tenure, total = X["prior_purchase_count"], X["customer_tenure_days"], X["prior_total_spend"]
        if self.cost_flag:
            X[COST_FLAG] = X["Custo"].isna().astype(float)
        if self.first_flag:
            X[FIRST_FLAG] = (n == 0).astype(float)
        # 6a: rule 2, then rule 1, then the training median, so that every row of test.csv has a Total Liquido
        from_discounts = X["Total Bruto"] - X["Total Desc_ Linha"] - X["Total Desc_ Global"]
        X["Total Liquido"] = (X["Total Liquido"].fillna(from_discounts).fillna(X["Total a Pagar"] - X["Total Imp_"])
                              .fillna(self.net_median_))
        # 6b: Custo from the median margin, on the raw Total Liquido
        X["Custo"] = X["Custo"].fillna(X["Total Liquido"] * (1 - self.margin_))
        # the new feature margin is recomputed from the filled Custo, so step 6e does not fill it
        if "margin" in X:
            X["margin"] = (X["Total Liquido"] - X["Custo"]) / X["Total Liquido"]
        # 6c: both day columns missing: the median days of the same window, capped, then rule 7
        both = X["days_since_previous_purchase"].isna() & X["prior_mean_gap_days"].isna() & (n >= 2)
        days = previous_purchase_window(X).map(self.days_).fillna(self.days_all_)
        days = np.minimum(days, tenure - (n - 1)).round()   # the n - 1 earlier gaps need at least one day each (rule 7)
        X.loc[both, "days_since_previous_purchase"] = days[both]
        X.loc[both, "prior_mean_gap_days"] = ((tenure - days) / (n - 1))[both]
        # 6d: the training medians, kept inside the bounds of rules 4, 11 and 12
        lowest, spread = X["prior_min_purchase_value"], X["prior_std_purchase_value"]
        spend_180, spend_365 = X["spend_180d"], X["spend_365d"]
        extra_365 = X["purchase_count_365d"] - X["purchase_count_180d"]   # purchases in spend_365d, not in spend_180d
        extra_all = n - X["purchase_count_365d"]                           # purchases in prior_total_spend, not in spend_365d
        # prior_max_purchase_value: at least the mean (rule 4), the minimum plus the spread (rule 12) and the largest
        # single purchase the rolling spends need (rule 11); at most the whole history (rule 4), or the minimum where the
        # earlier purchases are all equal (rule 12)
        bounds = [total / n, lowest + spread]
        # each step of the chain 0, spend_30d, ..., spend_365d, prior_total_spend adds purchases of at most the maximum
        spends = [pd.Series(0.0, index=X.index)] + [X[c] for c in ROLLING_SPEND] + [total]
        counts = [pd.Series(0.0, index=X.index)] + [X[c] for c in ROLLING_COUNT] + [n]
        for small, large, fewer, more in zip(spends[:-1], spends[1:], counts[:-1], counts[1:]):
            bounds.append((large - small) / (more - fewer).where(more > fewer))
        bounds.append((total - spend_180) / (extra_365 + extra_all).where(extra_365 + extra_all > 0))   # spend_365d missing
        need = pd.concat(bounds, axis=1).max(axis=1)
        cap = total.mask((spread.abs() <= TOL) & lowest.notna(), lowest)
        X["prior_max_purchase_value"] = X["prior_max_purchase_value"].fillna(
            pd.Series(self.max_value_, index=X.index).clip(need, cap))
        highest = X["prior_max_purchase_value"]
        # spend_365d: the four bounds of rule 11, against spend_180d below and prior_total_spend above
        low = np.fmax(spend_180 + extra_365 * lowest, total - extra_all * highest)
        high = np.fmin(spend_180 + extra_365 * highest, total - extra_all * lowest)
        X["spend_365d"] = spend_365.fillna(pd.Series(self.spend_365_, index=X.index).clip(low, high))
        return X

    def fit(self, X, y=None):
        """Learn the medians, the margin, the modes, the scaler and the encoder on the rows `X`."""
        n = X["prior_purchase_count"]
        self.net_median_ = X["Total Liquido"].median()
        self.margin_ = ((X["Total Liquido"] - X["Custo"]) / X["Total Liquido"]).median()
        known = (n >= 2) & X["days_since_previous_purchase"].notna()
        self.days_ = X.loc[known, "days_since_previous_purchase"].groupby(
            previous_purchase_window(X.loc[known])).median().to_dict()
        self.days_all_ = X.loc[known, "days_since_previous_purchase"].median()
        self.spend_365_ = X["spend_365d"].median()
        self.max_value_ = X["prior_max_purchase_value"].median()
        filled = self._rule_fills(X)
        self.numeric_ = (list(self.numeric) + ([COST_FLAG] if self.cost_flag else [])
                         + ([FIRST_FLAG] if self.first_flag else []))
        # 6e: the median (or a variant: the mean, or the 5 nearest purchases) for the other numeric columns, the mode
        # for the categorical ones
        if self.fill == "knn":   # the neighbors are found on standardized columns, so that no column dominates the distance
            self.standardizer_ = StandardScaler().fit(filled[self.numeric_])
            self.knn_ = KNNImputer(n_neighbors=5, keep_empty_features=True).fit(
                self.standardizer_.transform(filled[self.numeric_]))
        else:
            self.center_ = filled[self.numeric_].median() if self.fill == "median" else filled[self.numeric_].mean()
        self.modes_ = filled[self.categorical].mode().iloc[0]
        rest = self._fill_rest(filled)
        listed = LOG1P if self.log1p_columns is None else self.log1p_columns   # the list of step 6f
        self.logged_ = [c for c in listed if c in self.numeric_] if self.outliers == "log1p" else []
        if self.outliers == "winsorize":   # a variant: clip at the training 1st and 99th percentiles
            self.low_, self.high_ = rest[self.numeric_].quantile(0.01), rest[self.numeric_].quantile(0.99)
        shaped = self._shape(rest)
        self.scaler_ = SCALERS[self.scaler]().fit(shaped[self.numeric_])   # 6g
        if self.encoder == "one-hot":   # 6h: the levels under 20 purchases merged, the first level dropped as the reference
            self.encoder_ = OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist", drop="first",
                                          sparse_output=False)
        elif self.encoder == "ordinal":   # a variant: one integer per level
            self.encoder_ = OrdinalEncoder(min_frequency=20, handle_unknown="use_encoded_value", unknown_value=-1)
        else:   # a variant: the mean target of each level, shrunk towards the overall mean for the rare levels
            self.encoder_ = TargetEncoder(random_state=ENCODER_SEED)
        if self.encoder == "target":
            # the training rows get the encoding of the target encoder's internal folds, so that no row is encoded
            # with its own target; other rows get the encoding learned on all the training rows
            self.fit_index_ = X.index
            self.fit_encoded_ = self.encoder_.fit_transform(shaped[self.categorical], y)
        else:
            self.encoder_.fit(shaped[self.categorical])
        self.feature_names_out_ = list(self.encoder_.get_feature_names_out(self.categorical)) + self.numeric_
        return self

    def _fill_rest(self, filled):
        """6e: the learned median (or mean, or nearest purchases) for the numeric columns, the mode for the others."""
        filled = filled.copy()
        if self.fill == "knn":   # the 5 nearest training purchases, back in the units of each column
            standardized = self.standardizer_.transform(filled[self.numeric_])
            nearest = self.standardizer_.inverse_transform(self.knn_.transform(standardized))
            # only the missing cells take the neighbours' values; the known ones keep their exact value
            filled[self.numeric_] = filled[self.numeric_].fillna(
                pd.DataFrame(nearest, index=filled.index, columns=self.numeric_))
        else:
            filled[self.numeric_] = filled[self.numeric_].fillna(self.center_)
        filled[self.categorical] = filled[self.categorical].fillna(self.modes_)
        return filled

    def _shape(self, rest):
        """6f: log1p on the fixed list of `logged_` (or a variant: winsorize, or nothing)."""
        rest = rest.copy()
        if self.logged_:
            rest[self.logged_] = np.log1p(rest[self.logged_])
        if self.outliers == "winsorize":
            rest[self.numeric_] = rest[self.numeric_].clip(self.low_, self.high_, axis=1)
        return rest

    def after_rules(self, X):
        """The rows after the fills 6a-6d, whose fixed rules come first: what is still missing goes to step 6e."""
        return self._rule_fills(X)

    def filled(self, X):
        """The rows after the fills 6a-6e, before log1p: the values the checks of notebook 01 (Business and Data Understanding) read."""
        return self._fill_rest(self._rule_fills(X))

    def before_scaling(self, X):
        """The rows after the fills and log1p, before the scaler and the encoder: the values the relevance reads."""
        return self._shape(self.filled(X))

    def _known_levels(self, frame):
        """For one-hot encoding, a level unseen in training becomes a merged rare level, or the reference level
        when its column has none: the encoding `handle_unknown="infrequent_if_exist"` gives it, without its warning."""
        if self.encoder != "one-hot":   # the ordinal and target variants code an unseen level with no warning
            return frame
        frame = frame.copy()
        for known, rare, column in zip(self.encoder_.categories_, self.encoder_.infrequent_categories_, self.categorical):
            unseen = ~frame[column].isin(known)
            frame.loc[unseen, column] = known[0] if rare is None else rare[0]
        return frame

    def transform(self, X):
        """Steps 6a to 6h on the rows `X`: the encoded categorical columns, then the scaled numeric ones."""
        shaped = self.before_scaling(X)
        numeric = self.scaler_.transform(shaped[self.numeric_])
        if self.encoder == "target" and X.index.equals(self.fit_index_):
            encoded = self.fit_encoded_   # the training rows: their encoding from the internal folds
        else:
            encoded = self.encoder_.transform(self._known_levels(shaped[self.categorical]))
        return pd.DataFrame(np.hstack([encoded, numeric]), columns=self.feature_names_out_, index=X.index)


def preparation_checks(preparation, X_fit, X_score):
    """The checks of notebook 01 (Business and Data Understanding), Section 7.1, on both parts of a fold, after the fills and before log1p."""
    rows = []
    for part, rows_of_part in [("training", X_fit), ("validation", X_score)]:
        filled = preparation.filled(rows_of_part)
        summary, _ = rule_checks(filled, ROLLING_SPEND, ROLLING_COUNT)
        broken = summary["rows that break it"].groupby(level="rule").sum()
        rows.append({"part": part, "rows": len(filled), "missing values left": int(filled.isna().sum().sum()),
                     "Custo = 0": int((filled["Custo"] == 0).sum()),
                     **{f"rule {rule}": int(broken.get(rule, 0)) for rule in range(1, 14)}})   # rules 1 to 13
    return rows


# -- Relevance to the target (|point-biserial r| for a measurement, Cramér's V for a categorical) ----------------------

def _binary(outcome):
    """True when the outcome holds only 0 and 1, the classification target."""
    return set(np.unique(np.asarray(outcome))) <= {0, 1}


def anova_eta(column, outcome):
    """Regression: the correlation ratio eta of a categorical column, its F-test p-value, smallest group."""
    values = np.asarray(outcome, dtype=float)
    groups = [values[np.asarray(column) == level] for level in pd.unique(column)]
    if len(groups) < 2:
        return 0.0, np.nan, len(values)
    grand = values.mean()
    between = sum(len(group) * (group.mean() - grand) ** 2 for group in groups)
    return float(np.sqrt(between / ((values - grand) ** 2).sum())), f_oneway(*groups)[1], min(map(len, groups))


def typed_relevance(rows, outcome, numeric, categorical):
    """One comparable number per source column, as the prepared values are before scaling.

    A 0/1 target: |point-biserial r| and Cramér's V. A spend: |Pearson r| and the correlation ratio eta.
    """
    table = []
    if not _binary(outcome):
        for column in numeric:
            r, p = pearsonr(rows[column].to_numpy(dtype=float), outcome.to_numpy(dtype=float))
            table.append({"column": column, "type": "numeric", "index": "|Pearson r|", "relevance": abs(r),
                          "p-value": p, "smallest group": np.nan})
        for column in categorical:
            eta, p, smallest = anova_eta(rows[column].astype(str), outcome)
            table.append({"column": column, "type": "categorical", "index": "eta", "relevance": eta,
                          "p-value": p, "smallest group": smallest})
        return pd.DataFrame(table).set_index("column").sort_values("relevance", ascending=False)
    target = outcome.to_numpy(dtype=int)
    for column in numeric:
        r, p = pointbiserialr(target, rows[column].to_numpy(dtype=float))
        table.append({"column": column, "type": "numeric", "index": "|point-biserial r|", "relevance": abs(r),
                      "p-value": p, "smallest expected count": np.nan})
    for column in categorical:
        crosstab = pd.crosstab(rows[column].astype(str), outcome)
        _, p, _, expected = chi2_contingency(crosstab, correction=False)
        table.append({"column": column, "type": "categorical", "index": "Cramér's V", "relevance": cramers_v(crosstab),
                      "p-value": p, "smallest expected count": expected.min()})
    return pd.DataFrame(table).set_index("column").sort_values("relevance", ascending=False)


def encoded_effect_scores(matrix, outcome):
    """One [0, 1] effect per encoded column, Cramér's V for a 0/1 dummy and |r| for a measurement.

    Against a spend, |Pearson r| for every encoded column, the point-biserial coefficient on a 0/1 dummy.
    """
    matrix = np.asarray(matrix, dtype=float)
    if not _binary(outcome):
        outcome = np.asarray(outcome, dtype=float)
        # a column constant inside a training part has no correlation: it scores 0
        return np.array([abs(pearsonr(matrix[:, j], outcome).statistic) if np.ptp(matrix[:, j]) > 0 else 0.0
                         for j in range(matrix.shape[1])])
    target = np.asarray(outcome, dtype=int)
    scores = []
    for position in range(matrix.shape[1]):
        values = matrix[:, position]
        if np.isin(values, [0.0, 1.0]).all():
            scores.append(cramers_v(pd.crosstab(pd.Series(values), pd.Series(target))) if len(set(values)) > 1 else 0)
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                scores.append(abs(pointbiserialr(target, values).statistic))
    return np.nan_to_num(np.asarray(scores, dtype=float))


# -- Feature selection ---------------------------------------------------------------------------------------------

class CorrelationFilter:
    """Keep up to `k` columns by relevance (every column when `k` is None), skipping one that correlates above
    `redundancy` with a kept one."""

    def __init__(self, k, redundancy):
        """Store the number of columns to keep and the correlation above which a column is redundant."""
        self.k = k
        self.redundancy = redundancy

    def fit(self, frame, outcome):
        """Rank the columns by relevance and keep them in that order, skipping the redundant ones."""
        matrix = frame.to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            relevance = encoded_effect_scores(matrix, outcome)
            between = np.nan_to_num(np.abs(np.corrcoef(matrix, rowvar=False)))
        keep = []   # the positions kept, most relevant first
        for candidate in np.argsort(-relevance, kind="stable"):
            if len(keep) == self.k:
                break
            if any(between[candidate, chosen] > self.redundancy for chosen in keep):
                continue
            keep.append(int(candidate))
        self.support_ = np.zeros(matrix.shape[1], dtype=bool)
        self.support_[keep] = True
        return self

    def get_support(self):
        """True for each kept column."""
        return self.support_


def _fresh(selector):
    """An unfitted copy of a scikit-learn selector, or the group's own selector as it is."""
    return clone(selector) if hasattr(selector, "get_params") else selector


class Vote:
    """Keep the columns that at least `minimum` of the members keep."""

    def __init__(self, members, minimum):
        """Store the voting selectors, by name, and the number of votes a column needs."""
        self.members = members
        self.minimum = minimum

    def fit(self, frame, outcome):
        """Fit every member on the same columns and count its votes for each column."""
        votes = [np.asarray(_fresh(member).fit(frame, outcome).get_support(), dtype=bool)
                 for member in self.members.values()]
        self.support_ = sum(kept.astype(int) for kept in votes) >= self.minimum
        return self

    def get_support(self):
        """True for each column with enough votes."""
        return self.support_


class Sequence:
    """Apply the selectors one after another, each on the columns the previous one kept."""

    def __init__(self, stages):
        """Store the selectors, by name, in the order they run."""
        self.stages = stages

    def fit(self, frame, outcome):
        """Run each stage on the columns the stage before kept."""
        support = np.ones(frame.shape[1], dtype=bool)
        for stage in self.stages.values():
            kept = np.asarray(_fresh(stage).fit(frame.loc[:, support], outcome).get_support(), dtype=bool)
            support[np.flatnonzero(support)] = kept   # map the stage's choice back to all the columns
        self.support_ = support
        return self

    def get_support(self):
        """True for each column the last stage kept."""
        return self.support_


class CappedRFE(BaseEstimator):
    """Recursive feature elimination down to `n_features_to_select` columns, or to all of them when fewer remain."""

    def __init__(self, estimator, n_features_to_select, step=1):
        """Store the ranking model, the width to reach and the columns removed per round."""
        self.estimator = estimator
        self.n_features_to_select = n_features_to_select
        self.step = step

    def fit(self, frame, outcome):
        """Run RFE down to the width, or keep every column when there are fewer."""
        width = min(self.n_features_to_select, frame.shape[1])
        self.rfe_ = RFE(clone(self.estimator), n_features_to_select=width, step=self.step).fit(frame, outcome)
        return self

    def get_support(self):
        """True for each column RFE kept."""
        return self.rfe_.get_support()


class Select(TransformerMixin, BaseEstimator):
    """Wrap any selector with `fit` and `get_support` as a pipeline step that keeps the chosen named columns."""

    def __init__(self, selector):
        """Store the selector to wrap."""
        self.selector = selector

    def fit(self, X, y):
        """Fit the selector on the training rows and keep the names of the columns it chose."""
        self.selector_ = _fresh(self.selector).fit(X, y)
        self.kept_ = list(X.columns[np.asarray(self.selector_.get_support(), dtype=bool)])
        return self

    def transform(self, X):
        """Keep only the chosen columns."""
        return X[self.kept_]


def paired_delta(scores, reference, metric="F1"):
    """Mean split-by-split difference from `reference`, its SEM, wins and verdict at two SEM.

    F1 is better when higher; an error such as MAE is better when lower, so a negative difference is the improvement.
    """
    delta = np.asarray(scores) - np.asarray(reference)
    sem = delta.std(ddof=1) / np.sqrt(len(delta))
    better = delta < 0 if metric in ERRORS else delta > 0
    improves = delta.mean() < 0 if metric in ERRORS else delta.mean() > 0
    verdict = ("identical on every split" if not delta.any()
               else "inside the noise" if abs(delta.mean()) <= 2 * sem
               else "better" if improves else "worse")
    return {f"d{metric}": delta.mean(), "SEM": sem, "wins": f"{int(better.sum())}/{len(delta)}", "verdict": verdict}


def _rfe_run(preparation, ranker, step, X, y, fit_at, score_at):
    """One fold of rfe_curve: prepare both parts and rank every column by one RFE run down to one column."""
    prepared = clone(preparation).fit(X.iloc[fit_at], y.iloc[fit_at])
    A_fit, A_score = prepared.transform(X.iloc[fit_at]), prepared.transform(X.iloc[score_at])
    ranking = clone(ranker).set_params(n_features_to_select=1, step=step).fit(A_fit, y.iloc[fit_at]).ranking_
    return A_fit, A_score, y.iloc[fit_at], y.iloc[score_at], ranking


def rfe_curve(preparation, ranker, model, X, y, folds, step=1, metric="F1"):
    """Validation score (`metric`) of the RFE subsets of every width from 5 up in steps of 5, in every fold.

    One RFE run down to one column ranks every column; with `step=1` its first k columns are exactly the RFE subset
    of width k. With a larger step, the columns removed in one round share a rank, so a width inside a round is an
    approximation: the order inside the round follows the columns, not their importance. Widths above the
    smallest number of encoded columns in any fold are left out.
    """
    runs = Parallel(n_jobs=FOLD_JOBS)(delayed(_rfe_run)(preparation, ranker, step, X, y, fit_at, score_at)
                                      for fit_at, score_at in folds.split(X, y))
    narrowest = min(len(run[4]) for run in runs)
    rows = []
    for k in range(5, narrowest + 1, 5):
        scores = []
        for A_fit, A_score, y_fit, y_score, ranking in runs:
            keep = A_fit.columns[np.argsort(ranking, kind="stable")[:k]]
            scores.append(METRICS[metric](y_score, clone(model).fit(A_fit[keep], y_fit).predict(A_score[keep])))
        rows.append({"k": k, f"mean validation {metric}": np.mean(scores),
                     "SEM": np.std(scores, ddof=1) / np.sqrt(len(scores))})
    return pd.DataFrame(rows)


def _fold_run(model, X, y, fit_at, score_at, metric):
    """One fold of fold_scores: fit on the training part, score both parts, and record the columns kept.

    The pipeline must name its steps "prepare" and, when it selects, "select".
    """
    fitted = clone(model).fit(X.iloc[fit_at], y.iloc[fit_at])
    steps = (fitted.regressor_ if hasattr(fitted, "regressor_") else fitted).named_steps   # a log target wraps it
    select = steps.get("select")
    kept = select.kept_ if select is not None else list(steps["prepare"].feature_names_out_)
    score = METRICS[metric]
    return {f"train {metric}": score(y.iloc[fit_at], fitted.predict(X.iloc[fit_at])),
            metric: score(y.iloc[score_at], fitted.predict(X.iloc[score_at])),
            "columns": len(kept), "kept": kept}


def fold_scores(model, X, y, folds, metric="F1"):
    """Training and validation score of `model` in every fold, refitted on each training part, with what it kept."""
    return pd.DataFrame(Parallel(n_jobs=FOLD_JOBS)(delayed(_fold_run)(model, X, y, fit_at, score_at, metric)
                                                   for fit_at, score_at in folds.split(X, y)))
