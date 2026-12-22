"""The fixed rules of notebook 02 (Data Cleaning, Preparation and Feature Engineering): the cleaning steps and new columns that learn nothing from the purchases or the target.

Notebook 02 (Data Cleaning, Preparation and Feature Engineering) applies them to `train.csv`; notebook 05 (Deployment) applies the same functions to `test.csv`, without dropping rows.
Every rule and every number comes from notebook 01 (Business and Data Understanding), Sections 4.1.6, 4.2.3 to 4.2.5, 5.2.3, 5.2.4, 6 and 7; the new
features are defined in notebook 02 (Data Cleaning, Preparation and Feature Engineering), Section 6.
"""

import pandas as pd

from data_understanding_2nd_Submission import NEEDS, PLACEHOLDER, TOL   # one definition for both notebooks

CUSTOMER_ATTRIBUTES = ["country_or_region", "commercial_region", "island", "customer_since_year"]   # joined to each purchase


def flip_signs(frame):
    """Notebook 01 (Business and Data Understanding), Section 4.2.4: a negative `spend_365d` is the right value with its sign flipped.

    `prior_mean_purchase_value` needs no flip: recover_by_formula recomputes it in every row (rule 3).
    """
    frame = frame.copy()   # leave the caller's table unchanged
    frame["spend_365d"] = frame["spend_365d"].abs()   # a positive value stays as it is
    return frame


def set_wrong_to_missing(frame, tol=TOL):
    """Notebook 01 (Business and Data Understanding), Sections 4.2.4 and 4.2.5: the impossible values, the breaks of rules 4, 5 and 11 and the costs of 0.

    `prior_mean_purchase_value` is left as it is: recover_by_formula recomputes it in every row (rule 3).
    """
    frame = frame.copy()
    total, n = frame["prior_total_spend"], frame["prior_purchase_count"]
    # the code 10⁹ of spend_365d (and a negative value, if not flipped first)
    frame["spend_365d"] = frame["spend_365d"].mask((frame["spend_365d"] < 0) | (frame["spend_365d"] >= PLACEHOLDER))
    for column in ["days_since_previous_purchase", "prior_mean_gap_days"]:   # a negative number of days is impossible
        frame[column] = frame[column].mask(frame[column] < 0)
    # rule 11, on the values as stored: spend_365d must lie within what the counts allow, against spend_180d below it
    # and prior_total_spend above it (each extra purchase adds between the minimum and the maximum purchase value)
    spend, lowest = frame["spend_365d"], frame["prior_min_purchase_value"]
    # no purchase is larger than the whole history, so the bound holds even where the stored maximum breaks rule 4
    highest = frame["prior_max_purchase_value"].clip(upper=total)
    breaks_11 = pd.Series(False, index=frame.index)
    for smaller, larger, extra in [(frame["spend_180d"], spend, frame["purchase_count_365d"] - frame["purchase_count_180d"]),
                                   (spend, total, n - frame["purchase_count_365d"])]:
        too_low = smaller + extra * lowest - larger > tol       # less than the minimum per extra purchase
        too_high = larger - smaller - extra * highest > tol     # more than the maximum per extra purchase
        not_equal = (extra == 0) & ((larger - smaller).abs() > tol)   # no extra purchase, yet a different spend
        breaks_11 |= too_low | too_high | not_equal
    # rule 4: a largest purchase above the whole history is wrong
    frame["prior_max_purchase_value"] = frame["prior_max_purchase_value"].mask(frame["prior_max_purchase_value"] > total + tol)
    frame["spend_365d"] = spend.mask((spend > total + tol) | breaks_11)   # rules 5 and 11
    frame["Custo"] = frame["Custo"].mask(frame["Custo"] == 0)   # a sold product has a cost above 0
    return frame


def recover_by_formula(frame):
    """Notebook 01 (Business and Data Understanding), Section 4.2.5: rules 2 and 1, 3, 4, 7, 8 and 11, also where the value is missing."""
    frame = frame.copy()
    # rules 2 and 1: a missing Total Liquido from the discounts, else from the tax
    from_discounts = frame["Total Bruto"] - frame["Total Desc_ Linha"] - frame["Total Desc_ Global"]
    from_tax = frame["Total a Pagar"] - frame["Total Imp_"]
    frame["Total Liquido"] = frame["Total Liquido"].fillna(from_discounts).fillna(from_tax)
    n, tenure, total = frame["prior_purchase_count"], frame["customer_tenure_days"], frame["prior_total_spend"]
    # rule 3: the mean from its definition, wherever there is an earlier purchase
    frame["prior_mean_purchase_value"] = (total / n).where(n > 0)
    # rule 4: with one earlier purchase, the largest purchase is the whole history
    frame.loc[n == 1, "prior_max_purchase_value"] = total[n == 1]
    # rule 7: each day column from the other one; with one earlier purchase the days equal the tenure
    days, gap = frame["days_since_previous_purchase"], frame["prior_mean_gap_days"]
    one = days.isna() & (n == 1)
    from_gap = days.isna() & (n >= 2) & gap.notna()
    from_days = gap.isna() & (n >= 2) & days.notna()
    frame.loc[one, "days_since_previous_purchase"] = tenure[one]
    frame.loc[from_gap, "days_since_previous_purchase"] = (tenure - (n - 1) * gap)[from_gap].round()   # whole days
    frame.loc[from_days, "prior_mean_gap_days"] = ((tenure - days) / (n - 1))[from_days]
    # rule 8: less than 365 days of history fall inside the last 365 days
    frame.loc[tenure < 365, "spend_365d"] = total[tenure < 365]
    # rule 11: where the counts fix it, a missing spend_365d equals another spend
    missing = frame["spend_365d"].isna()
    same_as_180 = missing & (frame["purchase_count_365d"] == frame["purchase_count_180d"])
    same_as_total = missing & ~same_as_180 & (frame["purchase_count_365d"] == n)
    frame.loc[same_as_180, "spend_365d"] = frame.loc[same_as_180, "spend_180d"]
    frame.loc[same_as_total, "spend_365d"] = total[same_as_total]
    return frame


def fill_structural(frame):
    """Notebook 01 (Business and Data Understanding), Section 4.2.3: a history column that cannot exist yet is set to 0."""
    frame = frame.copy()
    # NEEDS: the earlier purchases each history column needs before it can exist
    for column, needed in NEEDS.items():
        # missing because the customer has too few earlier purchases, not because it was not recorded
        structural = frame[column].isna() & (frame["prior_purchase_count"] < needed)
        frame.loc[structural, column] = 0.0
    return frame


def complete_clientes(clientes):
    """Notebook 01 (Business and Data Understanding), Sections 5.2.3 and 5.2.4: region from the postal area or code, then the island levels."""
    clientes = clientes.copy()
    known = clientes.dropna(subset=["commercial_region"])   # the customers whose region is given
    missing = clientes["commercial_region"].isna()
    # the region of the other customers of the same postal area or postal code (one region each, Section 5.2.4)
    by_area = clientes.loc[missing, "postal_area"].map(known.groupby("postal_area")["commercial_region"].first())
    by_code = clientes.loc[missing, "postal_code"].map(known.groupby("postal_code")["commercial_region"].first())
    clientes.loc[missing, "commercial_region"] = by_area.fillna(by_code)   # the postal area first, else the code
    no_region = clientes["commercial_region"].isna()   # neither the postal area nor the code gives a region
    in_ct10 = clientes["country_or_region"].str.startswith("Country CT10:")
    # a known region without island has no island; without a region, the island is known only outside CT10
    clientes.loc[~no_region & clientes["island"].isna(), "island"] = "no island"
    clientes.loc[no_region & in_ct10, "island"] = "unknown"
    clientes.loc[no_region & ~in_ct10, "island"] = "no island"
    clientes.loc[no_region, "commercial_region"] = "unknown"
    return clientes


def add_customer_attributes(frame, clientes):
    """Notebook 01 (Business and Data Understanding), Section 6: left join of the four customer attributes; each purchase is kept once."""
    return frame.join(clientes[CUSTOMER_ATTRIBUTES], on="customer_id", how="left", validate="many_to_one")


def add_row_features(frame):
    """Notebook 02 (Data Cleaning, Preparation and Feature Engineering), Section 6 (step 4 of notebook 01 (Business and Data Understanding), Section 7.1): the ten new features, each from one row only.

    Where the value cannot exist yet (too few earlier purchases) it is a structural 0, as in fill_structural.
    Where an input is still missing (filled later, inside the folds) the result stays missing.
    """
    frame = frame.copy()
    n = frame["prior_purchase_count"]
    days, gap = frame["days_since_previous_purchase"], frame["prior_mean_gap_days"]
    # days since the last purchase, in units of the customer's usual gap (needs a gap: n >= 2)
    frame["recency_ratio"] = (days / gap).where(n >= 2, 0.0)
    # how regular the gaps are: their standard deviation over their mean (needs a standard deviation: n >= 3)
    frame["gap_cv"] = (frame["prior_std_gap_days"] / gap).where(n >= 3, 0.0)
    # this purchase against the customer's usual purchase (the history is built on Total a Pagar; needs n >= 1)
    frame["value_vs_usual"] = (frame["Total a Pagar"] / frame["prior_mean_purchase_value"]).where(n >= 1, 0.0)
    frame["value_per_line"] = frame["Total Liquido"] / frame["N_ Detalhes"]   # the net amount per invoice line
    frame["margin"] = (frame["Total Liquido"] - frame["Custo"]) / frame["Total Liquido"]   # missing where Custo is missing
    # years between customer_since_year and the year of the customer's first purchase in the data
    first_purchase = frame["purchase_date"] - pd.to_timedelta(frame["customer_tenure_days"], unit="D")
    frame["years_before_data"] = first_purchase.dt.year - frame["customer_since_year"]
    # the share of the gross amount given as discounts
    frame["discount_rate"] = (frame["Total Desc_ Linha"] + frame["Total Desc_ Global"]) / frame["Total Bruto"]
    # spend of the last 90 days minus the spend of the 90 days before them
    frame["spend_trend_90"] = frame["spend_90d"] - (frame["spend_180d"] - frame["spend_90d"])
    # the dates are shifted by a constant number of days: the position in the week and the month are kept, not their names
    # whole numbers even where a date is missing, so the labels are "day 2", not "day 2.0"; no label without a date
    day = (frame["purchase_date"].dt.dayofweek + 1).astype("Int64")
    month = frame["purchase_date"].dt.month.astype("Int64")
    frame["purchase_weekday"] = ("day " + day.astype(str)).where(day.notna())
    frame["purchase_month"] = ("month " + month.astype(str)).where(month.notna())
    return frame


def apply_fixed_rules(frame, clientes):
    """Every fixed rule and the new columns, in their order, for rows that are all kept, such as the rows of test.csv."""
    # the rules of notebook 01 (Business and Data Understanding), Section 7.1, step 1, in their order: sign flip, wrong values to missing, formulas, structural 0
    frame = fill_structural(recover_by_formula(set_wrong_to_missing(flip_signs(frame))))
    # step 2 and 3, the completed clientes.csv joined, then step 4, the new features
    return add_row_features(add_customer_attributes(frame, complete_clientes(clientes)))
