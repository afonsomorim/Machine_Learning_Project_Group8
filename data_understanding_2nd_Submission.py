"""The checks of notebook 01 (Business and Data Understanding): data quality, missing values, distribution shape, outliers and categorical levels.

It also holds the constants that fixed_rules_2nd_Submission.py reuses (PLACEHOLDER, TOL, NEEDS), and INVALID_ERRORS,
which notebooks 01 and 02 use, so that every file reads them from one place. Notebook 02 (Data Cleaning, Preparation and Feature Engineering) runs `rule_checks` again after
the fixed rules, and notebook 03 (Classification: Target Analysis, Feature Selection, Modeling and Interpretability) after the fills (preparation_checks, modeling_2nd_Submission.py), so that every
consistency rule is checked by the same code.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from scipy.stats.contingency import association


PLACEHOLDER = 10**9   # the code for a missing value, notebook 01 (Business and Data Understanding), Section 4.2.4
TOL = 0.01            # one cent, the tolerance for money of notebook 01 (Business and Data Understanding), Section 4.2.5
NEEDS = {             # earlier purchases a history column needs to exist (notebook 01 (Business and Data Understanding), Section 4.2.3)
    "prior_mean_purchase_value": 1, "prior_min_purchase_value": 1, "prior_max_purchase_value": 1,
    "days_since_previous_purchase": 1, "prior_std_purchase_value": 2, "prior_mean_gap_days": 2,
    "prior_std_gap_days": 3,
}
INVALID_ERRORS = {    # the impossible values of notebook 01 (Business and Data Understanding), Section 4.2.4, one rule per column
    "prior_mean_purchase_value": lambda values: (values >= PLACEHOLDER) | (values < 0),
    "spend_365d": lambda values: (values >= PLACEHOLDER) | (values < 0),
    "days_since_previous_purchase": lambda values: values < 0,
    "prior_mean_gap_days": lambda values: values < 0,
}


def domain_flags(frame, columns, errors):
    """One boolean column per rule, True where that column's value is impossible.

    `errors` maps each column to a rule that returns True for an impossible value.
    """
    return pd.concat([errors[column](frame[column]) for column in columns], axis=1)


def rule_checks(frame, rolling_spend, rolling_frequency, tol=TOL):
    """The consistency rules of Section 4.2.5 (rules 1 to 13): a summary and the rows that break each check.

    Money to `tol`, days to half a day, counts exactly; a row with a missing input is not counted.
    Returns (summary, breaks): one line per check with the rows that break it and the smallest breaking difference,
    and one boolean column per check, True in the rows that break it.
    """
    n, tenure, total = frame["prior_purchase_count"], frame["customer_tenure_days"], frame["prior_total_spend"]
    days, lowest = frame["days_since_previous_purchase"], frame["prior_min_purchase_value"]
    mean_from_total = total / n.replace(0, np.nan)   # NaN avoids division by zero
    mean_gap = frame["prior_mean_gap_days"].where(n > 1, 0)   # no gap with one earlier purchase
    spend_chain = rolling_spend + ["prior_total_spend"]   # each window must be <= the next one
    count_chain = rolling_frequency + ["prior_purchase_count"]
    rules = [   # (rule, check, how far each row is from meeting it, tolerance)
        (1, "Total a Pagar = Total Liquido + Total Imp_",
         (frame["Total a Pagar"] - frame["Total Liquido"] - frame["Total Imp_"]).abs(), tol),
        (2, "Total Liquido = Total Bruto − Total Desc_ Linha − Total Desc_ Global",
         (frame["Total Liquido"] - frame["Total Bruto"] + frame["Total Desc_ Linha"] + frame["Total Desc_ Global"]).abs(), tol),
        (3, "prior_mean_purchase_value = prior_total_spend ÷ n", (frame["prior_mean_purchase_value"] - mean_from_total).abs(), tol),
        # rule 4: min <= mean <= max <= total; a positive difference breaks it
        (4, "prior_min_purchase_value ≤ prior_total_spend ÷ n", lowest - mean_from_total, tol),
        (4, "prior_total_spend ÷ n ≤ prior_max_purchase_value", mean_from_total - frame["prior_max_purchase_value"], tol),
        (4, "prior_max_purchase_value ≤ prior_total_spend", frame["prior_max_purchase_value"] - total, tol),
        # rules 5 and 6: consecutive windows compared pairwise (counts are integers, so tolerance 0)
        *[(5, f"{smaller} ≤ {larger}", frame[smaller] - frame[larger], tol) for smaller, larger in zip(spend_chain, spend_chain[1:])],
        *[(6, f"{smaller} ≤ {larger}", frame[smaller] - frame[larger], 0) for smaller, larger in zip(count_chain, count_chain[1:])],
        (7, "days_since_previous_purchase = customer_tenure_days − (n − 1) × prior_mean_gap_days",
         (days - (tenure - (n - 1) * mean_gap)).abs(), 0.5),   # half a day tolerance
    ]
    for window in [30, 90, 180, 365]:   # rule 8: a history shorter than the window falls inside it
        inside = tenure < window   # rows outside this condition get NaN and are not counted
        rules += [(8, f"purchase_count_{window}d = n", (frame[f"purchase_count_{window}d"] - n).abs().where(inside), 0),
                  (8, f"spend_{window}d = prior_total_spend", (frame[f"spend_{window}d"] - total).abs().where(inside), tol)]
    rules.append((9, "Custo ≤ Total Liquido", frame["Custo"] - frame["Total Liquido"], tol))
    for window in [30, 90, 180, 365]:   # rule 10: the previous purchase is inside a window only if the window counts one
        count = frame[f"purchase_count_{window}d"]
        since = days.where(n > 0)   # a first purchase has no previous purchase
        outside = (window + 1 - since).where(count == 0)   # no purchase in the window: more than `window` days
        inside = (since - window).where(count > 0)          # a purchase in the window: at most `window` days
        rules.append((10, f"days_since_previous_purchase and purchase_count_{window}d", outside.fillna(inside), 0.5))
    # rule 11: the spend of a window follows its count
    rules.append((11, "spend_30d = 0 where purchase_count_30d = 0",
                  frame["spend_30d"].abs().where(frame["purchase_count_30d"] == 0), tol))
    for (spend_small, spend_large), (count_small, count_large) in zip(zip(spend_chain, spend_chain[1:]),
                                                                      zip(count_chain, count_chain[1:])):
        extra = frame[count_large] - frame[count_small]   # purchases in the larger window only
        too_low = frame[spend_small] + extra * lowest - frame[spend_large]   # each extra purchase adds at least the minimum
        too_high = frame[spend_large] - frame[spend_small] - extra * frame["prior_max_purchase_value"]   # at most the maximum each
        not_equal = (frame[spend_large] - frame[spend_small]).abs().where(extra == 0)   # no extra purchase, no extra spend
        rules.append((11, f"{spend_large} from {spend_small} and the counts",
                      np.fmax(np.fmax(too_low, too_high), not_equal), tol))
    # rule 12: the spread of the earlier purchases follows their range
    spread, value_range = frame["prior_std_purchase_value"], frame["prior_max_purchase_value"] - lowest
    rules += [(12, "prior_std_purchase_value = 0 exactly where min = max",
               ((spread <= tol) != (value_range <= tol)).astype(float).where(spread.notna() & value_range.notna()), 0),
              (12, "prior_std_purchase_value ≤ max − min", spread - value_range, tol)]
    # rule 13: a first purchase has no history
    first = n == 0
    rules += [(13, "customer_tenure_days = 0 where n = 0", tenure.abs().where(first), 0.5),
              (13, "prior_total_spend = 0 where n = 0", total.abs().where(first), tol)]
    breaks = pd.DataFrame({(rule, check): distance > limit for rule, check, distance, limit in rules})
    summary = pd.DataFrame([{"rule": rule, "check": check, "rows that break it": (distance > limit).sum(),
                             "smallest difference": distance[distance > limit].min()}
                            for rule, check, distance, limit in rules]).set_index(["rule", "check"])
    return summary, breaks


def missing_split(frame, needs):
    """Per history column: missing values, structural ones (too few earlier purchases), other ones, and real zeros."""
    split = {}
    for column, needed in needs.items():
        too_few = frame["prior_purchase_count"] < needed   # the value cannot exist in these rows
        is_missing = frame[column].isna()
        split[column] = {"needs": needed, "missing": is_missing.sum(), "structural": (is_missing & too_few).sum(),
                         "other missing": (is_missing & ~too_few).sum(),
                         "real zeros": (~is_missing & ~too_few & (frame[column] == 0)).sum()}
    return pd.DataFrame(split).T   # one row per column


def nesting_breaks(frame, hierarchy, ignore=()):
    """Per (finer, coarser) pair: the levels of the finer column and how many lie in more than one coarser level.

    Levels in `ignore`, such as a level that stands for an unknown value, are left out.
    """
    rows = []
    for finer, coarser in hierarchy:
        known = frame[~frame[finer].isin(ignore)]   # leave out the levels that stand for an unknown value
        # a finer level breaks the nesting when its rows fall in more than one coarser level
        rows.append({"rule": f"each {finer} lies in one {coarser}", "levels": known[finer].nunique(),
                     "levels in more than one": int((known.groupby(finer)[coarser].nunique() > 1).sum())})
    return pd.DataFrame(rows).set_index("rule")


def cramers_v(table):
    """Cramér's V of a contingency table, from the chi-square without Yates' correction (one function for every notebook)."""
    return float(association(table, method="cramer", correction=False))


def test_missing_flags(frame, flags, categorical):
    """Chi-square test of each row flag against each categorical column, on the raw levels.

    One row per flag and column: levels, chi2, p, Cramér's V, the minimum expected count, whether it is below 5
    (too thin to trust), the threshold 0.05 divided by the number of columns tested, and whether p is below it.
    """
    rows = []
    for name, flag in flags.items():
        for column in categorical:
            table = pd.crosstab(flag, frame[column])          # missing levels are left out
            chi2, p, _, expected = chi2_contingency(table, correction=False)   # as cramers_v, without Yates' correction
            rows.append({"flag": name, "column": column, "levels": table.shape[1], "chi2": chi2, "p": p,
                         "Cramér's V": cramers_v(table), "min expected count": expected.min()})
    result = pd.DataFrame(rows).set_index(["flag", "column"])
    result["too thin to trust"] = result["min expected count"] < 5
    result["threshold"] = 0.05 / len(categorical)
    result["passes"] = result["p"] < result["threshold"]
    return result


def flag_rate_by_level(flag, column):
    """Rows, flagged rows and the flagged share per level of a column."""
    return flag.groupby(column).agg(rows="size", flagged="sum", rate="mean")


def fence_flags(frame, columns, rule="iqr", k=1.5):
    """True for each value of `columns` beyond its fences; a missing value counts as inside.

    `rule="iqr"` draws the fences k IQRs beyond the quartiles, `rule="zscore"` k standard deviations (population,
    ddof=0) from the mean.
    """
    values = frame[columns]
    if rule == "iqr":
        # fences k IQRs below the first quartile and above the third
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        low, high = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    else:
        # fences k standard deviations from the mean
        mean, sd = values.mean(), values.std(ddof=0)
        low, high = mean - k * sd, mean + k * sd
    return values.lt(low) | values.gt(high)   # a missing value compares False, so it counts as inside


def outside_fences(frame, columns, rule="iqr", k=1.5):
    """True for the rows with at least one value of `columns` beyond its fences, as drawn by `fence_flags`."""
    return fence_flags(frame, columns, rule, k).any(axis=1)


def skewed_columns(frame, columns, threshold=1):
    """The columns with a skew above `threshold` and no negative value, in the order of `columns`."""
    skew = frame[columns].skew()
    return [column for column in columns if skew[column] > threshold and frame[column].min() >= 0]


def rare_levels(frame, columns, min_rows):
    """Per categorical column: its levels, the levels with fewer than `min_rows` rows, their rows and % of all rows."""
    counts = {column: frame[column].value_counts() for column in columns}   # rows per level; missing values left out
    table = pd.DataFrame({
        "levels": [len(level_rows) for level_rows in counts.values()],
        "levels below the threshold": [(level_rows < min_rows).sum() for level_rows in counts.values()],
        "rows in these levels": [level_rows[level_rows < min_rows].sum() for level_rows in counts.values()],
    }, index=columns)
    table["% of the rows"] = (100 * table["rows in these levels"] / len(frame)).round(1)
    return table


def spelling_variants(frame, columns, code_pattern):
    """Per text column: its levels, the levels left after stripping the spaces and lowering the case (fewer would mean
    spelling variants), the distinct codes that `code_pattern` extracts, the levels without a code, and the distinct
    texts left once the code is removed.
    """
    rows = {}
    for column in columns:
        levels = pd.Series(frame[column].dropna().unique())   # the distinct texts of the column
        codes = levels.str.extract(code_pattern)[0]           # the code inside each text, missing where there is none
        rows[column] = {"levels": len(levels), "after strip/lower": levels.str.strip().str.lower().nunique(),
                        "distinct codes": codes.nunique(), "levels without a code": int(codes.isna().sum()),
                        "distinct texts without the code": levels.str.replace(code_pattern, "", regex=True).nunique()}
    return pd.DataFrame(rows).T
