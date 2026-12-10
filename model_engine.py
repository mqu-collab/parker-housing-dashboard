"""
Parker Household Housing & Personal Finance Engine (Revision 5 Parity)
Reads household_inputs.csv dynamically and reproduces Revision 5 Excel schedules to $0.00.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


STRATEGY_META = [
    {"key": "P1", "label": "Buy Jan 2027", "purchase_month": 1, "color": "#7C6FA6"},
    {"key": "P2", "label": "Buy Jan 2029", "purchase_month": 25, "color": "#4A7C9B"},
    {"key": "P3", "label": "Buy Jan 2031", "purchase_month": 49, "color": "#4E8C74"},
    {"key": "P4", "label": "Rent through 2031", "purchase_month": 0, "color": "#C8963E"},
]

JOB_STABILITY_MONTHS = {
    "Stable dual income": 3.0,
    "Stable single income": 6.0,
    "Variable or commission income": 9.0,
}

BASE_SCENARIOS = {
    "Base": {
        "income_cut": 0.0,
        "shock_year": 2028,
        "shock_ret_return": None,
        "mortgage_addon": 0.0,
        "job_loss_months": 0,
        "job_loss_start": 13,
    },
    "Less Favorable": {
        "income_cut": 0.15,
        "shock_year": 2028,
        "shock_ret_return": 0.0,
        "mortgage_addon": 0.015,
        "job_loss_months": 0,
        "job_loss_start": 13,
    },
    "Custom Stress": {
        "income_cut": 0.15,
        "shock_year": 2028,
        "shock_ret_return": 0.0,
        "mortgage_addon": 0.015,
        "job_loss_months": 3,
        "job_loss_start": 13,
    },
}


def load_csv_defaults(csv_path: str = "household_inputs.csv") -> dict:
    df = pd.read_csv(csv_path)
    m = dict(zip(df["input"].str.strip(), df["value"]))
    return {
        "starting_year": int(m["Starting year"]),
        "starting_liquid_savings": float(m["Starting liquid savings"]),
        "starting_retirement_balance": float(m["Starting retirement balance"]),
        "monthly_take_home": float(m["Monthly take home income"]),
        "monthly_ret_contrib": float(m["Monthly retirement contribution"]),
        "monthly_nonhousing": float(m["Monthly nonhousing expenses excluding debt"]),
        "monthly_rent": float(m["Monthly rent"]),
        "monthly_sl_payment": float(m["Monthly student loan payment"]),
        "sl_balance": float(m["Student loan balance"]),
        "sl_rate": float(m["Student loan note rate"]),
        "income_growth": float(m["Annual income growth"]),
        "expense_growth": float(m["Annual expense and rent growth"]),
        "rent_growth": float(m["Annual expense and rent growth"]),
        "savings_yield": float(m["Savings yield"]),
        "retirement_return": float(m["Retirement return"]),
        "home_price_start": float(m["Home price January 2027"]),
        "home_price_growth": float(m["Annual home price growth"]),
        "down_payment_rate": float(m["Down payment rate"]),
        "closing_costs_rate": float(m["Closing costs rate"]),
        "mortgage_rate": float(m["Mortgage note rate"]),
        "mortgage_years": int(m["Mortgage years"]),
        "property_tax_rate": float(m["Annual property tax rate"]),
        "monthly_insurance": float(m["Monthly insurance"]),
        "maintenance_rate": float(m["Annual maintenance rate"]),
        "required_reserve_flat": float(m["Required liquid reserve after purchase"]),
    }


def build_profile_params(profile: str = "Case Study", csv_path: str = "household_inputs.csv") -> dict:
    base = load_csv_defaults(csv_path)
    # Neutral defaults keep Case Study mode 100% aligned with the assignment brief
    ext = {
        "prepaid_escrow_months": 0,
        "inspection_fees": 0.0,
        "move_in_buffer": 0.0,
        "moving_cost": 0.0,
        "reserve_method": "Flat dollars",  # Flat dollars | Months of spending | Emergency fund target
        "months_of_spending": 3.0,
        "prop_tax_growth": 0.0,
        "insurance_growth": 0.0,
        "maint_hoa_growth": 0.0,
        "monthly_hoa": 0.0,
        "monthly_renters_ins": 0.0,
        "pmi_lt5": 0.0050,
        "pmi_5_10": 0.0050,
        "pmi_10_15": 0.0050,
        "pmi_15_20": 0.0050,
        "pmi_drop_ltv": 0.80,
        "mortgage_rate_drift": 0.0,
        "selling_friction": 0.07,
        "planned_stay_years": 7,
        "ret_contrib_method": "Flat",  # Flat | Grows with income
        "extra_sl_payment": 0.0,
        "bucket1_cap": 1_000_000.0,
        "bucket2_yield": base["savings_yield"],
        "raise_overrides": {},
        "annual_bonus": 0.0,
        "bonus_month": 3,
        "annual_tax_refund": 0.0,
        "refund_month": 3,
        "employer_match_rate": 0.0,
        "employer_match_cap": 0.0,
        "ret_contrib_type": "Traditional (pre-tax)",  # Traditional (pre-tax) | Roth (after-tax)
        "ret_withdrawal_tax": 0.15,
        "include_itemize_tax_saving": False,
        "standard_deduction": 16100.0,  # IRS 2026 Single ($32,200 MFJ / $24,150 HOH)
        "salt_cap": 40400.0,            # IRS 2026 SALT cap
        "state_income_tax": 0.0,
        "other_itemized": 0.0,
        "marginal_tax_rate": 0.22,
        "effective_tax_rate": 0.22,
        "gross_salary_override": 0.0,
        "dti_front_limit": 0.28,
        "dti_back_limit": 0.36,
        "target_savings_rate": 0.20,
        "essential_share": 0.70,
        "min_cash_months": 3.0,
        "invested_haircut": 0.20,
        "job_stability": "Stable single income",
        "ef_months": 6.0,
    }
    params = {**base, **ext}
    if profile == "My Profile":
        params.update({
            "savings_yield": 0.04,
            "down_payment_rate": 0.10,
            "prepaid_escrow_months": 3,
            "inspection_fees": 1200.0,
            "move_in_buffer": 3000.0,
            "moving_cost": 2500.0,
            "reserve_method": "Emergency fund target",
            "prop_tax_growth": 0.02,
            "insurance_growth": 0.04,
            "maint_hoa_growth": 0.03,
            "monthly_renters_ins": 15.0,
            "pmi_lt5": 0.0110,
            "pmi_5_10": 0.0085,
            "pmi_10_15": 0.0060,
            "pmi_15_20": 0.0040,
            "pmi_drop_ltv": 0.78,
            "ret_contrib_method": "Grows with income",
            "bucket1_cap": 30000.0,
            "bucket2_yield": 0.045,
            "raise_overrides": {2: 0.05},
            "annual_bonus": 2000.0,
            "annual_tax_refund": 1500.0,
            "employer_match_rate": 0.50,
            "employer_match_cap": 0.06,
            "include_itemize_tax_saving": True,
            "state_income_tax": 3000.0,
            "marginal_tax_rate": 0.24,
        })
    return params


def get_pmi_rate(p: dict) -> float:
    dp = p["down_payment_rate"]
    if dp >= 0.20 - 1e-9:
        return 0.0
    if dp < 0.05:
        return p["pmi_lt5"]
    if dp < 0.10:
        return p["pmi_5_10"]
    if dp < 0.15:
        return p["pmi_10_15"]
    return p["pmi_15_20"]


def get_income_index(p: dict, n_years: int = 12) -> list[float]:
    idx = [1.0]
    overrides = p.get("raise_overrides", {})
    for y in range(1, n_years):
        r = overrides.get(y, overrides.get(str(y), p["income_growth"]))
        idx.append(idx[-1] * (1.0 + float(r)))
    return idx


def pmt(rate_m: float, nper: int, pv: float) -> float:
    if pv <= 0:
        return 0.0
    if rate_m == 0:
        return pv / nper
    return pv * (rate_m * (1.0 + rate_m) ** nper) / ((1.0 + rate_m) ** nper - 1.0)


def month_num_to_label(month_num: int, start_year: int = 2027) -> str:
    if month_num <= 0:
        return "Keep Renting"
    dt = pd.Timestamp(year=start_year, month=1, day=1) + pd.DateOffset(months=month_num - 1)
    return dt.strftime("%b %Y")


def simulate_plan(
    p: dict,
    scen: dict,
    purchase_month: int = 0,
    n_months: int = 120,
    rent_nw_series: pd.Series | None = None,
    actuals_cash: dict[int, float] | None = None,
) -> tuple[pd.DataFrame, dict]:
    inc_idx = get_income_index(p, 12)
    gross_annual_0 = (
        p["gross_salary_override"]
        if p["gross_salary_override"] > 0
        else (p["monthly_take_home"] + p["monthly_ret_contrib"]) * 12.0 / (1.0 - p["effective_tax_rate"])
    )
    pmi_rate = get_pmi_rate(p)

    if purchase_month > 0:
        purchase_price = p["home_price_start"] * ((1.0 + p["home_price_growth"]) ** ((purchase_month - 1) / 12.0))
        loan_amt = purchase_price * (1.0 - p["down_payment_rate"])
        mort_rate = p["mortgage_rate"] + scen["mortgage_addon"] + p["mortgage_rate_drift"] * ((purchase_month - 1) / 12.0)
        mort_pmt = pmt(mort_rate / 12.0, p["mortgage_years"] * 12, loan_amt)
        prop_tax_m0 = purchase_price * p["property_tax_rate"] / 12.0
        ins_m0 = p["monthly_insurance"]
        maint_hoa_m0 = purchase_price * p["maintenance_rate"] / 12.0 + p["monthly_hoa"]
        prepaid_escrow = p["prepaid_escrow_months"] * (prop_tax_m0 + ins_m0)
        down_pmt_amt = purchase_price * p["down_payment_rate"]
        closing_amt = purchase_price * p["closing_costs_rate"]
        cash_to_close = (
            down_pmt_amt + closing_amt + prepaid_escrow
            + p["inspection_fees"] + p["move_in_buffer"] + p["moving_cost"]
        )
    else:
        purchase_price = loan_amt = mort_rate = mort_pmt = 0.0
        prop_tax_m0 = ins_m0 = maint_hoa_m0 = prepaid_escrow = 0.0
        down_pmt_amt = closing_amt = cash_to_close = 0.0

    # Pre-compute mortgage amortization so year-of-ownership interest is exact for itemizing
    mort_open = np.zeros(n_months + 1)
    mort_int = np.zeros(n_months + 1)
    mort_prin = np.zeros(n_months + 1)
    mort_bal = np.zeros(n_months + 1)
    years_owned_arr = np.zeros(n_months + 1, dtype=int)

    for m in range(1, n_months + 1):
        if purchase_month > 0 and m >= purchase_month:
            years_owned_arr[m] = (m - purchase_month) // 12
            mo = loan_amt if m == purchase_month else mort_bal[m - 1]
            mi = mo * mort_rate / 12.0
            mp = min(mort_pmt - mi, mo) if mo > 0 else 0.0
            mb = mo - mp
            mort_open[m], mort_int[m], mort_prin[m], mort_bal[m] = mo, mi, mp, mb

    annual_mort_int = {}
    if purchase_month > 0:
        for yo in range(12):
            mask = (np.arange(n_months + 1) >= purchase_month) & (years_owned_arr == yo)
            annual_mort_int[yo] = float(mort_int[mask].sum())

    r_b1 = (1.0 + p["savings_yield"]) ** (1.0 / 12.0) - 1.0
    r_b2 = (1.0 + p["bucket2_yield"]) ** (1.0 / 12.0) - 1.0

    cash_prev = p["starting_liquid_savings"]
    ret_prev = p["starting_retirement_balance"]
    sl_prev = p["sl_balance"]

    rows = []
    sl_payoff_month = None
    for m in range(1, n_months + 1):
        year = p["starting_year"] + (m - 1) // 12
        mo_of_yr = (m - 1) % 12 + 1
        yrs_since = year - p["starting_year"]
        i_idx = inc_idx[yrs_since]

        take_home = p["monthly_take_home"] * i_idx
        if scen["income_cut"] > 0 and year == scen["shock_year"]:
            take_home *= (1.0 - scen["income_cut"])
        if scen["job_loss_months"] > 0 and scen["job_loss_start"] <= m < scen["job_loss_start"] + scen["job_loss_months"]:
            take_home = 0.0

        nonhousing = p["monthly_nonhousing"] * ((1.0 + p["expense_growth"]) ** yrs_since)
        rent_cost = p["monthly_rent"] * ((1.0 + p["rent_growth"]) ** yrs_since) + p["monthly_renters_ins"]
        ctc = cash_to_close if (purchase_month > 0 and m == purchase_month) else 0.0
        cash_after_purch = cash_prev - ctc

        sav_int = (
            min(max(cash_after_purch, 0.0), p["bucket1_cap"]) * r_b1
            + max(cash_after_purch - p["bucket1_cap"], 0.0) * r_b2
        )

        sl_int = sl_prev * p["sl_rate"] / 12.0
        sl_pmt = min(p["monthly_sl_payment"] + p["extra_sl_payment"], sl_prev + sl_int)
        sl_bal = sl_prev + sl_int - sl_pmt
        if sl_payoff_month is None and sl_prev > 0 and sl_bal <= 1e-6:
            sl_payoff_month = m

        owned = (purchase_month > 0 and m >= purchase_month)
        yo = years_owned_arr[m] if owned else 0
        pmi_m = (
            loan_amt * pmi_rate / 12.0
            if (owned and mort_open[m] > p["pmi_drop_ltv"] * purchase_price + 0.005)
            else 0.0
        )

        if owned:
            pt_m = prop_tax_m0 * ((1.0 + p["prop_tax_growth"]) ** yo)
            in_m = ins_m0 * ((1.0 + p["insurance_growth"]) ** yo)
            mh_m = maint_hoa_m0 * ((1.0 + p["maint_hoa_growth"]) ** yo)
            escrow_credit = (pt_m + in_m) if (m - purchase_month < p["prepaid_escrow_months"]) else 0.0
            housing_paid = mort_pmt + pt_m + in_m + mh_m + pmi_m - escrow_credit
            home_val = purchase_price * ((1.0 + p["home_price_growth"]) ** ((m - (purchase_month - 1)) / 12.0))
        else:
            pt_m = in_m = mh_m = escrow_credit = 0.0
            housing_paid = rent_cost
            home_val = 0.0

        extra_inflow = 0.0
        if mo_of_yr == p["bonus_month"]:
            extra_inflow += p["annual_bonus"] * i_idx
        if mo_of_yr == p["refund_month"]:
            extra_inflow += p["annual_tax_refund"]
        if owned and p["include_itemize_tax_saving"]:
            salt = min(pt_m * 12.0 + p["state_income_tax"], p["salt_cap"])
            itemized = annual_mort_int[yo] + salt + p["other_itemized"]
            extra_inflow += max(0.0, itemized - p["standard_deduction"]) * p["marginal_tax_rate"] / 12.0

        net_cf = take_home + extra_inflow - nonhousing - housing_paid - sl_pmt
        cash_end = cash_after_purch + sav_int + net_cf
        if actuals_cash and (purchase_month == 0 or m < purchase_month) and m in actuals_cash:
            cash_end = float(actuals_cash[m])

        ret_ann = (
            scen["shock_ret_return"]
            if (year == scen["shock_year"] and scen["shock_ret_return"] is not None)
            else p["retirement_return"]
        )
        ret_growth = ret_prev * ((1.0 + ret_ann) ** (1.0 / 12.0) - 1.0)
        emp_contrib = p["monthly_ret_contrib"] * (i_idx if p["ret_contrib_method"] == "Grows with income" else 1.0)
        emp_match = p["employer_match_rate"] * min(emp_contrib, p["employer_match_cap"] * (gross_annual_0 / 12.0) * i_idx)
        ret_end = ret_prev + ret_growth + emp_contrib + emp_match

        net_worth = cash_end + ret_end + home_val - mort_bal[m] - sl_bal
        liq_nw = cash_end + ret_end + home_val * (1.0 - p["selling_friction"]) - mort_bal[m] - sl_bal

        if p["reserve_method"] == "Flat dollars":
            req_res = p["required_reserve_flat"]
        elif p["reserve_method"] == "Months of spending":
            req_res = p["months_of_spending"] * (nonhousing + housing_paid + escrow_credit + sl_pmt)
        else:
            maint_only = (
                purchase_price * p["maintenance_rate"] / 12.0 * ((1.0 + p["maint_hoa_growth"]) ** yo)
                if owned else 0.0
            )
            req_res = p["ef_months"] * (p["essential_share"] * nonhousing + sl_pmt + housing_paid + escrow_credit - maint_only)

        active_check = (purchase_month == 0) or (m >= purchase_month)
        min_cash_m = min(cash_after_purch, cash_end) if active_check else np.nan
        res_gap = (req_res - min_cash_m) if active_check else np.nan

        rows.append({
            "month_num": m,
            "date": pd.Timestamp(year=year, month=mo_of_yr, day=1),
            "date_str": pd.Timestamp(year=year, month=mo_of_yr, day=1).strftime("%b %Y"),
            "year": year,
            "month": mo_of_yr,
            "take_home": take_home,
            "nonhousing": nonhousing,
            "rent_cost": rent_cost,
            "cash_to_close": ctc,
            "cash_after_purchase": cash_after_purch,
            "sav_interest": sav_int,
            "sl_payment": sl_pmt,
            "sl_balance": sl_bal,
            "pmi": pmi_m,
            "housing_paid": housing_paid,
            "net_cf": net_cf,
            "cash_end": cash_end,
            "ret_balance": ret_end,
            "mort_interest": mort_int[m],
            "mort_principal": mort_prin[m],
            "mort_balance": mort_bal[m],
            "total_debt": mort_bal[m] + sl_bal,
            "home_value": home_val,
            "net_worth": net_worth,
            "liq_nw": liq_nw,
            "req_reserve": req_res,
            "min_cash_month": min_cash_m,
            "reserve_gap": res_gap,
            "reserve_breach": bool(active_check and res_gap > 1e-6),
        })
        cash_prev, ret_prev, sl_prev = cash_end, ret_end, sl_bal

    df = pd.DataFrame(rows)
    breakeven_months = None
    nw_crossover_month = None
    if rent_nw_series is not None:
        df["nw_vs_rent"] = df["net_worth"] - rent_nw_series.values
        df["liq_vs_rent"] = df["liq_nw"] - rent_nw_series.values
        if purchase_month > 0:
            be = df[(df["month_num"] >= purchase_month) & (df["liq_vs_rent"] >= 0)]
            if len(be) > 0:
                breakeven_months = int(be["month_num"].iloc[0] - purchase_month + 1)
            # Permanent NW crossover (stays >= 0 through month 120)
            neg_after = df[(df["month_num"] >= purchase_month) & (df["nw_vs_rent"] < 0)]
            if len(neg_after) == 0:
                nw_crossover_month = purchase_month
            elif neg_after["month_num"].iloc[-1] < n_months:
                nw_crossover_month = int(neg_after["month_num"].iloc[-1] + 1)

    m60, m120 = df.iloc[59], df.iloc[119]
    df60 = df.iloc[:60]
    lowest_cash_60 = float(df60["min_cash_month"].min())
    max_shortfall_60 = float(max(0.0, df60["reserve_gap"].max()))
    lowest_cash_all = float(df["min_cash_month"].min())
    max_shortfall_all = float(max(0.0, df["reserve_gap"].max()))

    if purchase_month > 0:
        gross_m_purch = (gross_annual_0 / 12.0) * inc_idx[(purchase_month - 1) // 12]
        pmi_0 = (loan_amt * pmi_rate / 12.0) if p["down_payment_rate"] < 0.20 else 0.0
        front_dti = (mort_pmt + prop_tax_m0 + ins_m0 + p["monthly_hoa"] + pmi_0) / gross_m_purch
        sl_at_purch = float(df.loc[df["month_num"] == purchase_month, "sl_payment"].iloc[0])
        back_dti = front_dti + sl_at_purch / gross_m_purch
        cash_before_purch = (
            p["starting_liquid_savings"]
            if purchase_month == 1
            else float(df.loc[df["month_num"] == purchase_month - 1, "cash_end"].iloc[0])
        )
        cash_after_close = cash_before_purch - cash_to_close
        req_res_at_close = float(df.loc[df["month_num"] == purchase_month, "req_reserve"].iloc[0])
        yr1_int = annual_mort_int.get(0, 0.0)
        yr1_salt = min(prop_tax_m0 * 12.0 + p["state_income_tax"], p["salt_cap"])
        yr1_itemized = yr1_int + yr1_salt + p["other_itemized"]
        yr1_tax_saving = max(0.0, yr1_itemized - p["standard_deduction"]) * p["marginal_tax_rate"]
        opp_cost_5yr = cash_to_close * ((1.0 + p["savings_yield"]) ** 5 - 1.0)
        ess_at_start = (
            mort_pmt + pmi_0 + prop_tax_m0 + ins_m0 + p["monthly_hoa"]
            + sl_at_purch + p["essential_share"] * float(df.loc[df["month_num"] == purchase_month, "nonhousing"].iloc[0])
        )
        loan_pmts_at_start = mort_pmt + pmi_0 + sl_at_purch
    else:
        front_dti = back_dti = cash_before_purch = cash_after_close = np.nan
        req_res_at_close = float(df.iloc[0]["req_reserve"])
        yr1_int = yr1_salt = yr1_itemized = yr1_tax_saving = opp_cost_5yr = 0.0
        ess_at_start = (
            float(df.iloc[0]["rent_cost"]) + float(df.iloc[0]["sl_payment"])
            + p["essential_share"] * float(df.iloc[0]["nonhousing"])
        )
        loan_pmts_at_start = float(df.iloc[0]["sl_payment"])
        cash_after_close = p["starting_liquid_savings"]

    ret_after_tax_y5 = (
        float(m60["ret_balance"])
        if p["ret_contrib_type"].startswith("Roth")
        else float(m60["ret_balance"]) * (1.0 - p["ret_withdrawal_tax"])
    )
    emp_match_m0 = p["employer_match_rate"] * min(
        p["monthly_ret_contrib"], p["employer_match_cap"] * (gross_annual_0 / 12.0)
    )

    summary = {
        "purchase_month": purchase_month,
        "purchase_label": month_num_to_label(purchase_month, p["starting_year"]),
        "purchase_price": purchase_price,
        "down_pmt_amt": down_pmt_amt,
        "closing_amt": closing_amt,
        "prepaid_escrow": prepaid_escrow,
        "inspection_fees": p["inspection_fees"] if purchase_month > 0 else 0.0,
        "move_in_buffer": p["move_in_buffer"] if purchase_month > 0 else 0.0,
        "moving_cost": p["moving_cost"] if purchase_month > 0 else 0.0,
        "cash_to_close": cash_to_close,
        "loan_amt": loan_amt,
        "mort_rate": mort_rate,
        "mort_pmt": mort_pmt,
        "cash_y5": float(m60["cash_end"]),
        "ret_y5": float(m60["ret_balance"]),
        "ret_after_tax_y5": ret_after_tax_y5,
        "emp_match_m0": emp_match_m0,
        "home_y5": float(m60["home_value"]),
        "debt_y5": float(m60["total_debt"]),
        "nw_y5": float(m60["net_worth"]),
        "liq_nw_y5": float(m60["liq_nw"]),
        "nw_y10": float(m120["net_worth"]),
        "liq_nw_y10": float(m120["liq_nw"]),
        "lowest_cash_y5": lowest_cash_60,
        "max_shortfall_y5": max_shortfall_60,
        "lowest_cash_all": lowest_cash_all,
        "max_shortfall_all": max_shortfall_all,
        "meets_reserve_y5": max_shortfall_60 <= 1e-6,
        "meets_reserve_all": max_shortfall_all <= 1e-6,
        "front_dti": front_dti,
        "back_dti": back_dti,
        "cash_before_purch": cash_before_purch,
        "cash_after_close": cash_after_close,
        "req_res_at_close": req_res_at_close,
        "opp_cost_5yr": opp_cost_5yr,
        "yr1_int": yr1_int,
        "yr1_salt": yr1_salt,
        "yr1_itemized": yr1_itemized,
        "yr1_tax_saving": yr1_tax_saving,
        "breakeven_months": breakeven_months,
        "nw_crossover_month": nw_crossover_month,
        "sl_payoff_month": sl_payoff_month,
        "ess_at_start": ess_at_start,
        "loan_pmts_at_start": loan_pmts_at_start,
        "ef_target_start": p["ef_months"] * ess_at_start,
    }
    return df, summary


def run_all_strategies(p: dict, scen: dict, actuals_cash: dict[int, float] | None = None) -> tuple[dict, dict]:
    df_rent, s_rent = simulate_plan(p, scen, purchase_month=0, actuals_cash=actuals_cash)
    dfs = {"Rent through 2031": df_rent}
    sums = {"Rent through 2031": s_rent}
    for st in STRATEGY_META:
        if st["purchase_month"] == 0:
            continue
        d, s = simulate_plan(
            p, scen, purchase_month=st["purchase_month"],
            rent_nw_series=df_rent["net_worth"], actuals_cash=actuals_cash,
        )
        dfs[st["label"]] = d
        sums[st["label"]] = s
    return dfs, sums


def find_earliest_safe_month(
    p: dict, scen: dict, actuals_cash: dict[int, float] | None = None, max_month: int = 72
) -> tuple[int | None, dict | None]:
    df_rent, _ = simulate_plan(p, scen, purchase_month=0, actuals_cash=actuals_cash)
    for m in range(1, max_month + 1):
        _, s = simulate_plan(
            p, scen, purchase_month=m, rent_nw_series=df_rent["net_worth"], actuals_cash=actuals_cash
        )
        funded = s["cash_before_purch"] >= s["cash_to_close"] - 1e-6
        res_ok = s["meets_reserve_all"]
        dti_ok = s["back_dti"] <= p["dti_back_limit"] + 1e-9
        if funded and res_ok and dti_ok:
            return m, s
    return None, None


def compute_budget_optimizer(p: dict, scen: dict, df_rent: pd.DataFrame) -> pd.DataFrame:
    inc_idx = get_income_index(p, 12)
    pmi_rate = get_pmi_rate(p)
    day1_scale = p["down_payment_rate"] + p["closing_costs_rate"] + p["prepaid_escrow_months"] * p["property_tax_rate"] / 12.0
    day1_fixed = (
        p["inspection_fees"] + p["move_in_buffer"] + p["moving_cost"]
        + p["prepaid_escrow_months"] * p["monthly_insurance"]
    )
    fixed_owner = p["monthly_insurance"] + p["monthly_hoa"]

    rows = []
    for yr_off in range(5):
        yr = p["starting_year"] + yr_off
        m_num = yr_off * 12 + 1
        r_row = df_rent.iloc[m_num - 1]
        take_home = float(r_row["take_home"])
        gross_m = (
            p["gross_salary_override"] / 12.0 * inc_idx[yr_off]
            if p["gross_salary_override"] > 0
            else (take_home + p["monthly_ret_contrib"]) / (1.0 - p["effective_tax_rate"])
        )
        nonh = float(r_row["nonhousing"])
        sl_p = float(r_row["sl_payment"])
        cash_before = p["starting_liquid_savings"] if m_num == 1 else float(df_rent.iloc[m_num - 2]["cash_end"])
        m_rate = p["mortgage_rate"] + scen["mortgage_addon"] + p["mortgage_rate_drift"] * yr_off
        pmt_per_d = pmt(m_rate / 12.0, p["mortgage_years"] * 12, 1.0)
        cost_per_d = (
            (1.0 - p["down_payment_rate"]) * pmt_per_d
            + ((1.0 - p["down_payment_rate"]) * pmi_rate / 12.0 if p["down_payment_rate"] < 0.20 else 0.0)
            + (p["property_tax_rate"] + p["maintenance_rate"]) / 12.0
        )
        ess_per_d = cost_per_d - p["maintenance_rate"] / 12.0

        max_fe = max(0.0, (p["dti_front_limit"] * gross_m - fixed_owner) / cost_per_d)
        max_be = max(0.0, (p["dti_back_limit"] * gross_m - sl_p - fixed_owner) / cost_per_d)
        max_cf = max(0.0, (take_home - nonh - sl_p - p["target_savings_rate"] * take_home - fixed_owner) / cost_per_d)
        max_ef = max(0.0, (cash_before - day1_fixed - p["ef_months"] * (p["essential_share"] * nonh + sl_p + fixed_owner)) / (day1_scale + p["ef_months"] * ess_per_d))
        max_flat = max(0.0, (cash_before - day1_fixed - p["required_reserve_flat"]) / day1_scale)

        rules = {
            "Front-end DTI": max_fe,
            "Back-end DTI": max_be,
            "Savings target": max_cf,
            "Emergency-fund cash": max_ef,
            "Flat reserve": max_flat,
        }
        binding = min(rules, key=rules.get)
        rec_max = rules[binding]
        model_price = p["home_price_start"] * ((1.0 + p["home_price_growth"]) ** yr_off)
        rows.append({
            "year": yr,
            "model_price": model_price,
            "rec_max_price": rec_max,
            "binding_rule": binding,
            "Front-end DTI": max_fe,
            "Back-end DTI": max_be,
            "Savings target": max_cf,
            "Emergency-fund cash": max_ef,
            "Flat reserve": max_flat,
            "headroom": rec_max - model_price,
            "within_budget": rec_max >= model_price,
        })
    return pd.DataFrame(rows)


def compute_rate_sensitivity(p: dict, scen: dict, df_rent: pd.DataFrame, target_year: int = 2029) -> pd.DataFrame:
    yr_off = max(0, min(4, target_year - p["starting_year"]))
    m_num = yr_off * 12 + 1
    inc_idx = get_income_index(p, 12)
    pmi_rate = get_pmi_rate(p)
    day1_scale = p["down_payment_rate"] + p["closing_costs_rate"] + p["prepaid_escrow_months"] * p["property_tax_rate"] / 12.0
    day1_fixed = p["inspection_fees"] + p["move_in_buffer"] + p["moving_cost"] + p["prepaid_escrow_months"] * p["monthly_insurance"]
    fixed_owner = p["monthly_insurance"] + p["monthly_hoa"]

    r_row = df_rent.iloc[m_num - 1]
    take_home = float(r_row["take_home"])
    gross_m = (
        p["gross_salary_override"] / 12.0 * inc_idx[yr_off]
        if p["gross_salary_override"] > 0
        else (take_home + p["monthly_ret_contrib"]) / (1.0 - p["effective_tax_rate"])
    )
    nonh, sl_p = float(r_row["nonhousing"]), float(r_row["sl_payment"])
    cash_before = p["starting_liquid_savings"] if m_num == 1 else float(df_rent.iloc[m_num - 2]["cash_end"])

    rows = []
    for rate in [0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09]:
        pmt_d = pmt(rate / 12.0, p["mortgage_years"] * 12, 1.0)
        cost_d = (1 - p["down_payment_rate"]) * pmt_d + ((1 - p["down_payment_rate"]) * pmi_rate / 12.0 if p["down_payment_rate"] < 0.20 else 0.0) + (p["property_tax_rate"] + p["maintenance_rate"]) / 12.0
        ess_d = cost_d - p["maintenance_rate"] / 12.0
        caps = [
            max(0.0, (p["dti_front_limit"] * gross_m - fixed_owner) / cost_d),
            max(0.0, (p["dti_back_limit"] * gross_m - sl_p - fixed_owner) / cost_d),
            max(0.0, (take_home - nonh - sl_p - p["target_savings_rate"] * take_home - fixed_owner) / cost_d),
            max(0.0, (cash_before - day1_fixed - p["ef_months"] * (p["essential_share"] * nonh + sl_p + fixed_owner)) / (day1_scale + p["ef_months"] * ess_d)),
            max(0.0, (cash_before - day1_fixed - p["required_reserve_flat"]) / day1_scale),
        ]
        rec = min(caps)
        rows.append({
            "rate": rate,
            "rate_label": f"{rate*100:.1f}%",
            "rec_max_price": rec,
            "monthly_pi": rec * (1 - p["down_payment_rate"]) * pmt_d,
        })
    return pd.DataFrame(rows)


def compute_appreciation_table(p: dict, sums: dict, horizon_years: int = 5) -> tuple[pd.DataFrame, dict]:
    rent_nw = sums["Rent through 2031"]["nw_y5" if horizon_years == 5 else "nw_y10"]
    rates = [0.0, 0.01, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06]
    plan_labels = ["Buy Jan 2027", "Buy Jan 2029", "Buy Jan 2031"]
    pm_map = {"Buy Jan 2027": 1, "Buy Jan 2029": 25, "Buy Jan 2031": 49}

    # Precompute non-home wealth at horizon
    non_home = {}
    yrs_owned = {}
    for lbl in plan_labels:
        s = sums[lbl]
        total_nw = s["nw_y5" if horizon_years == 5 else "nw_y10"]
        yrs = horizon_years - (pm_map[lbl] - 1) / 12.0
        hv_base = s["purchase_price"] * ((1.0 + p["home_price_growth"]) ** yrs)
        non_home[lbl] = total_nw - hv_base
        yrs_owned[lbl] = yrs

    rows = []
    for g in rates:
        r = {"Growth": f"{g*100:.1f}%", "Rent": rent_nw}
        for lbl in plan_labels:
            hv = sums[lbl]["purchase_price"] * ((1.0 + g) ** yrs_owned[lbl])
            nw = non_home[lbl] + hv
            r[lbl] = nw
            r[f"{lbl} vs Rent"] = nw - rent_nw
        rows.append(r)

    breakevens = {}
    for lbl in plan_labels:
        pp = sums[lbl]["purchase_price"]
        yrs = yrs_owned[lbl]
        ratio_no_fric = (rent_nw - non_home[lbl]) / pp
        ratio_fric = (rent_nw - non_home[lbl]) / (pp * (1.0 - p["selling_friction"]))
        breakevens[lbl] = {
            "no_friction": (ratio_no_fric ** (1.0 / yrs) - 1.0) if ratio_no_fric > 0 else np.nan,
            "with_friction": (ratio_fric ** (1.0 / yrs) - 1.0) if ratio_fric > 0 else np.nan,
        }
    return pd.DataFrame(rows), breakevens