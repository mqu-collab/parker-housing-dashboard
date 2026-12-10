"""
Tab 6 — US Location, SALT Tax Favorability & Live Macro Explorer
Integrates directly with model_engine.py and loads credible baseline data from
us_state_housing_tax_data.csv (with live FRED & Zillow Research refresh).

Credible Data Sources:
  - Effective Property Tax Rates : Tax Foundation, Facts & Figures 2026 (Table 33)
  - State Income Tax Brackets    : Tax Foundation 2026 (Married Filing Jointly, Jan 1, 2026)
  - Typical Home Values & Rents  : Zillow Research ZHVI (live CSV + 2026 snapshot) & ZORI
  - Homeowners Insurance         : NerdWallet 2026 State Averages ($400k dwelling, scaled)
  - Live 30-Yr Mortgage Rate     : Freddie Mac PMMS via FRED (MORTGAGE30US; Dec 3, 2026 = 7.21%)
  - Market Rate Projections      : Fannie Mae ESR (Nov 12, 2026: 7.2%) & MBA (Oct/Nov 2026: 7.0%–7.3%)
"""

from __future__ import annotations

import io
import os
import statistics
import urllib.request

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import html, dcc, Input, Output, State, ctx, no_update
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
import dash_ag_grid as dag

from model_engine import simulate_plan

# ---------------------------------------------------------------------------
# Palette (Matched to Main Binghamton Executive Theme)
# ---------------------------------------------------------------------------
FOREST_DARK = "#003B2C"
GREEN = "#005A43"          # Feasible / Pass
BLUE = "#2B6CB0"           # Stretch (Over DTI)
RED = "#9B2C2C"            # Not Feasible
DARK = "#1E293B"
SLATE_GRAY = "#475569"
GRID = "#E2E8F0"
MINT_SOFT = "#EAF3EF"
MINT_BORDER = "#C0D9CE"
FAIL_TINT = "#FDF2F2"
WHITE = "#FFFFFF"

STATUS_COLORS = {
    "Feasible": GREEN,
    "Stretch (Over DTI)": BLUE,
    "Not Feasible": RED,
}

# ---------------------------------------------------------------------------
# Live Market Data & Credible Forecasts (Dec 2026 Baseline)
# ---------------------------------------------------------------------------
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US"
ZHVI_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zhvi/"
    "State_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
)

SNAPSHOT_RATE, SNAPSHOT_RATE_DATE = 7.21, "Dec 3, 2026"
SNAPSHOT_HISTORY = [
    ("2025-12-04", 6.19),
    ("2026-03-05", 6.65),
    ("2026-06-04", 6.89),
    ("2026-09-03", 7.12),
    ("2026-10-15", 7.33),
    ("2026-11-19", 7.28),
    ("2026-11-25", 7.21),
    ("2026-12-03", 7.21),
]
FORECASTS = {
    "Fannie Mae (Nov 2026)": (
        ["2026-11-15", "2027-02-15", "2027-05-15", "2027-08-15", "2027-11-15",
         "2028-02-15", "2028-05-15", "2028-08-15", "2028-11-15"],
        [7.2] * 9,
    ),
    "MBA (Oct/Nov 2026)": (
        ["2026-11-15", "2027-02-15", "2027-05-15", "2027-08-15", "2027-11-15", "2028-11-15"],
        [7.3, 7.2, 7.2, 7.2, 7.1, 7.0],
    ),
}
FORECAST_RATE = 7.20

# US Economic State / Macro Regime Presets
ECONOMIC_REGIMES = {
    "market_consensus": {
        "label": "Current US Market (Fannie Mae / MBA Consensus)",
        "rate_mode": "live",
        "rate_delta": 0.0,
        "home_growth": 0.025,
        "income_growth": 0.030,
        "expense_rent_growth": 0.025,
        "income_cut_2028": 0.0,
        "ret_2028": None,
        "summary": "Uses live Freddie Mac 30-yr average (~7.21%) aligned with Fannie Mae & MBA 2027–2028 consensus (~7.2%), steady 2.5% home & rent growth, and 3.0% wage growth.",
    },
    "soft_landing": {
        "label": "Fed Easing / Soft Landing (Lower Rates)",
        "rate_mode": "live",
        "rate_delta": -0.75,
        "home_growth": 0.038,
        "income_growth": 0.035,
        "expense_rent_growth": 0.022,
        "income_cut_2028": 0.0,
        "ret_2028": None,
        "summary": "Assumes inflation cools and Fed cuts pull 30-yr mortgages ~0.75 pts below today's average (~6.46%), lifting home appreciation to 3.8%/yr and wages to 3.5%/yr.",
    },
    "sticky_inflation": {
        "label": "Sticky Inflation / Higher-for-Longer",
        "rate_mode": "live",
        "rate_delta": +0.55,
        "home_growth": 0.020,
        "income_growth": 0.030,
        "expense_rent_growth": 0.040,
        "income_cut_2028": 0.0,
        "ret_2028": None,
        "summary": "Persistent inflation keeps 30-yr mortgages ~0.55 pts above live levels (~7.76%) while accelerating rent and living-cost inflation to 4.0%/yr.",
    },
    "us_recession": {
        "label": "US Recession / Credit Stress (2028 Shock)",
        "rate_mode": "live",
        "rate_delta": +0.80,
        "home_growth": 0.005,
        "income_growth": 0.025,
        "expense_rent_growth": 0.025,
        "income_cut_2028": 0.15,
        "ret_2028": 0.0,
        "summary": "Stress-tests a 2028 downturn: -15% take-home pay in 2028, 0% 2028 retirement return, wider mortgage spreads (+0.80 pts), and flat 0.5%/yr home appreciation.",
    },
    "case_baseline": {
        "label": "Case Study Baseline (6.50% / CSV Inputs)",
        "rate_mode": "case",
        "rate_delta": 0.0,
        "home_growth": None,
        "income_growth": None,
        "expense_rent_growth": None,
        "income_cut_2028": None,
        "ret_2028": None,
        "summary": "Applies your exact Case Study / Drawer inputs (6.50% base mortgage rate, 2.5% home & rent growth) to isolate state-by-state price and tax differences.",
    },
}

# 2026 Married Filing Jointly State Income Tax Brackets (Tax Foundation 2026)
# abbr: (brackets [(rate %, threshold)], deduction + exemption, credit). Missing = no wage income tax.
INCOME_TAX = {
    "AL": ([(2, 0), (4, 1000), (5, 6000)], 11500, 0), "AZ": ([(2.5, 0)], 16700, 0),
    "AR": ([(2, 0), (3.9, 4600)], 4940, 58),
    "CA": ([(1, 0), (2, 22158), (4, 52528), (6, 82904), (8, 115084), (9.3, 145448)], 11080, 306),
    "CO": ([(4.4, 0)], 32200, 0), "CT": ([(2, 0), (4.5, 20000), (5.5, 100000), (6, 200000)], 0, 0),
    "DE": ([(2.2, 2000), (3.9, 5000), (4.8, 10000), (5.2, 20000), (5.55, 25000), (6.6, 60000)], 6500, 220),
    "GA": ([(5.19, 0)], 24000, 0),
    "HI": ([(1.4, 0), (3.2, 19200), (5.5, 28800), (6.4, 38400), (6.8, 48000), (7.2, 72000), (7.6, 96000), (7.9, 250000)], 11088, 0),
    "ID": ([(5.3, 9622)], 32200, 0), "IL": ([(4.95, 0)], 5850, 0), "IN": ([(2.95, 0)], 2000, 0),
    "IA": ([(3.8, 0)], 32200, 80), "KS": ([(5.2, 0), (5.58, 46000)], 26560, 0),
    "KY": ([(3.5, 0)], 3360, 0), "LA": ([(3, 0)], 25750, 0),
    "ME": ([(5.8, 0), (6.75, 54849), (7.15, 129749)], 27300, 0),
    "MD": ([(2, 0), (3, 1000), (4, 2000), (4.75, 3000), (5, 150000), (5.25, 175000)], 13100, 0),
    "MA": ([(5, 0), (9, 1083150)], 8800, 0), "MI": ([(4.25, 0)], 11800, 0),
    "MN": ([(5.35, 0), (6.8, 48700), (7.85, 193480)], 30600, 0), "MS": ([(4, 10000)], 16600, 0),
    "MO": ([(2, 1348), (2.5, 2696), (3, 4044), (3.5, 5392), (4, 6740), (4.5, 8088), (4.7, 9436)], 32200, 0),
    "MT": ([(4.7, 0), (5.65, 95000)], 32200, 0), "NE": ([(2.46, 0), (3.51, 8250), (4.55, 49530)], 17700, 352),
    "NJ": ([(1.4, 0), (1.75, 20000), (2.45, 50000), (3.5, 70000), (5.53, 80000), (6.37, 150000)], 2000, 0),
    "NM": ([(1.5, 0), (3.2, 8000), (4.3, 25000), (4.7, 50000), (4.9, 100000)], 32200, 0),
    "NY": ([(3.9, 0), (4.4, 17150), (5.15, 23600), (5.4, 27900), (5.9, 161550)], 16050, 0),
    "NC": ([(3.99, 0)], 25500, 0), "ND": ([(1.95, 80975), (2.5, 298075)], 32200, 0),
    "OH": ([(2.75, 26050)], 4800, 0), "OK": ([(2.5, 7500), (3.5, 9800), (4.5, 14400)], 14700, 0),
    "OR": ([(4.75, 0), (6.75, 9100), (8.75, 22800), (9.9, 250000)], 5820, 512),
    "PA": ([(3.07, 0)], 0, 0), "RI": ([(3.75, 0), (4.75, 82050), (5.99, 186450)], 32900, 0),
    "SC": ([(0, 0), (3, 3640), (6, 18230)], 16700, 0), "UT": ([(4.5, 0)], 0, 0),
    "VT": ([(3.35, 0), (6.6, 82500), (7.6, 199450)], 25900, 0),
    "VA": ([(2, 0), (3, 3000), (5, 5000), (5.75, 17000)], 19360, 0),
    "WV": ([(2.22, 0), (2.96, 10000), (3.33, 25000), (4.44, 40000), (4.82, 60000)], 4000, 0),
    "WI": ([(3.5, 0), (4.4, 20150), (5.3, 69260), (7.65, 443630)], 27240, 0),
    "DC": ([(4, 0), (6, 10000), (6.5, 40000), (8.5, 60000), (9.25, 250000)], 32200, 0),
}

# Fallback state dict in case us_state_housing_tax_data.csv is moved
_FALLBACK_STATES = {
    "AK": ("Alaska", "West", 0.94, 402190, 1912, 1385),
    "AL": ("Alabama", "South", 0.37, 241009, 1437, 4285),
    "AR": ("Arkansas", "South", 0.56, 225822, 1284, 4955),
    "AZ": ("Arizona", "West", 0.48, 421381, 1754, 3415),
    "CA": ("California", "West", 0.70, 773735, 2718, 1820),
    "CO": ("Colorado", "West", 0.50, 538932, 1992, 3910),
    "CT": ("Connecticut", "Northeast", 1.54, 453319, 2084, 2135),
    "DC": ("District of Columbia", "South", 0.60, 566813, 2528, 1645),
    "DE": ("Delaware", "South", 0.54, 410192, 2081, 1365),
    "FL": ("Florida", "South", 0.78, 378167, 2152, 2845),
    "GA": ("Georgia", "South", 0.79, 334119, 1748, 3225),
    "HI": ("Hawaii", "West", 0.29, 833877, 2929, 900),
    "IA": ("Iowa", "Midwest", 1.33, 240435, 1254, 3765),
    "ID": ("Idaho", "West", 0.50, 481825, 1702, 2195),
    "IL": ("Illinois", "Midwest", 1.88, 299900, 2032, 3240),
    "IN": ("Indiana", "Midwest", 0.76, 260808, 1298, 2985),
    "KS": ("Kansas", "Midwest", 1.21, 250918, 1310, 5455),
    "KY": ("Kentucky", "South", 0.74, 234510, 1226, 3795),
    "LA": ("Louisiana", "South", 0.55, 217092, 1414, 2020),
    "MA": ("Massachusetts", "Northeast", 1.00, 669053, 2642, 1645),
    "MD": ("Maryland", "South", 0.92, 433112, 1916, 2375),
    "ME": ("Maine", "Northeast", 0.98, 421966, 2040, 1525),
    "MI": ("Michigan", "Midwest", 1.19, 269576, 1480, 2415),
    "MN": ("Minnesota", "Midwest", 1.00, 356066, 1687, 3615),
    "MO": ("Missouri", "Midwest", 0.89, 268420, 1467, 3805),
    "MS": ("Mississippi", "South", 0.58, 196333, 1514, 4445),
    "MT": ("Montana", "West", 0.61, 475191, 1486, 3765),
    "NC": ("North Carolina", "South", 0.66, 338359, 1646, 3025),
    "ND": ("North Dakota", "Midwest", 0.92, 293741, 1234, 3510),
    "NE": ("Nebraska", "Midwest", 1.44, 282767, 1330, 6015),
    "NH": ("New Hampshire", "Northeast", 1.50, 521177, 2271, 1500),
    "NJ": ("New Jersey", "Northeast", 1.88, 584072, 2536, 1480),
    "NM": ("New Mexico", "West", 0.63, 320106, 1473, 2800),
    "NV": ("Nevada", "West", 0.50, 447473, 1898, 1635),
    "NY": ("New York", "Northeast", 1.30, 527312, 2017, 1710),
    "OH": ("Ohio", "Midwest", 1.36, 249941, 1312, 2080),
    "OK": ("Oklahoma", "South", 0.79, 223612, 1290, 7255),
    "OR": ("Oregon", "West", 0.81, 502156, 1746, 1705),
    "PA": ("Pennsylvania", "Northeast", 1.26, 290552, 1504, 1720),
    "RI": ("Rhode Island", "Northeast", 1.12, 515289, 2267, 2230),
    "SC": ("South Carolina", "South", 0.49, 307777, 1667, 3205),
    "SD": ("South Dakota", "Midwest", 1.00, 324891, 1313, 3965),
    "TN": ("Tennessee", "South", 0.52, 336508, 1678, 4220),
    "TX": ("Texas", "South", 1.40, 301806, 1574, 4915),
    "UT": ("Utah", "West", 0.48, 539949, 1702, 1810),
    "VA": ("Virginia", "South", 0.78, 418375, 2080, 2265),
    "VT": ("Vermont", "Northeast", 1.51, 405980, 1818, 1170),
    "WA": ("Washington", "West", 0.75, 601545, 1991, 1880),
    "WI": ("Wisconsin", "Midwest", 1.32, 343798, 1334, 2175),
    "WV": ("West Virginia", "South", 0.51, 178702, 1233, 2465),
    "WY": ("Wyoming", "West", 0.53, 371685, 1389, 1805),
}


def load_state_dataset(csv_path: str = "us_state_housing_tax_data.csv") -> dict[str, dict]:
    """Loads state housing/tax/insurance data from external CSV with safe fallback."""
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        out = {}
        for _, r in df.iterrows():
            out[str(r["abbr"]).strip()] = {
                "state": str(r["state"]).strip(),
                "region": str(r["region"]).strip(),
                "prop_tax_rate_pct": float(r["prop_tax_rate_pct"]),
                "typical_home_value": float(r["typical_home_value"]),
                "typical_monthly_rent": float(r["typical_monthly_rent"]),
                "annual_insurance_400k": float(r["annual_insurance_400k"]),
            }
        if len(out) >= 50:
            return out
    return {
        a: {
            "state": v[0], "region": v[1], "prop_tax_rate_pct": v[2],
            "typical_home_value": v[3], "typical_monthly_rent": v[4],
            "annual_insurance_400k": v[5],
        }
        for a, v in _FALLBACK_STATES.items()
    }


STATES = load_state_dataset()


def state_income_tax(abbr: str, wages: float) -> float:
    if abbr not in INCOME_TAX:
        return 0.0
    brackets, deduction, credit = INCOME_TAX[abbr]
    taxable = max(0.0, wages - deduction)
    tax = 0.0
    for i, (rate, lo) in enumerate(brackets):
        hi = brackets[i + 1][1] if i + 1 < len(brackets) else float("inf")
        tax += max(0.0, min(taxable, hi) - lo) * rate / 100.0
    return max(0.0, tax - credit)


# ---------------------------------------------------------------------------
# Live Data Fetcher (Cached; Graceful Offline Fallback)
# ---------------------------------------------------------------------------
_live_cache: dict = {}


def _download_csv(url: str) -> pd.DataFrame:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        return pd.read_csv(io.BytesIO(resp.read()))


def get_live(refresh: bool = False) -> dict:
    if _live_cache and not refresh:
        return _live_cache
    live = {
        "rate": SNAPSHOT_RATE,
        "rate_label": f"Freddie Mac snapshot ({SNAPSHOT_RATE_DATE})",
        "history": SNAPSHOT_HISTORY,
        "values": {a: s["typical_home_value"] for a, s in STATES.items()},
        "value_label": "Zillow ZHVI 2026 (us_state_housing_tax_data.csv)",
        "is_live_rate": False,
    }
    try:
        df = _download_csv(FRED_URL)
        df.columns = ["date", "rate"]
        df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
        df = df.dropna()
        df = df[pd.to_datetime(df["date"]) >= "2023-01-01"]
        last = df.iloc[-1]
        live["rate"] = float(last["rate"])
        live["rate_label"] = f"Live FRED PMMS (week of {pd.to_datetime(last['date']):%b %d, %Y})"
        live["history"] = list(zip(df["date"].astype(str), df["rate"].astype(float)))
        live["is_live_rate"] = True
    except Exception as exc:
        print(f"[location_tool] Live FRED mortgage rate unavailable (using snapshot): {exc}")
    try:
        df = _download_csv(ZHVI_URL)
        month = df.columns[-1]
        by_name = dict(zip(df["RegionName"], df[month]))
        found = {a: float(by_name[s["state"]]) for a, s in STATES.items() if pd.notna(by_name.get(s["state"]))}
        if len(found) >= 50:
            live["values"].update(found)
            live["value_label"] = f"Live Zillow Research ZHVI ({pd.to_datetime(month):%b %Y})"
    except Exception as exc:
        print(f"[location_tool] Live Zillow ZHVI unavailable (using CSV snapshot): {exc}")

    _live_cache.clear()
    _live_cache.update(live)
    return _live_cache


# ---------------------------------------------------------------------------
# 51-State Simulation Engine (Reuses Exact model_engine.simulate_plan)
# ---------------------------------------------------------------------------
def evaluate_states(
    p: dict,
    scen: dict,
    purchase_month: int,
    rate_pct: float,
    price_basis: str,
    values: dict,
    regime_key: str,
    use_state_insurance: bool,
) -> pd.DataFrame:
    reg = ECONOMIC_REGIMES[regime_key]
    scen_run = dict(scen)
    if reg["income_cut_2028"] is not None:
        scen_run["income_cut"] = reg["income_cut_2028"]
    if reg["ret_2028"] is not None:
        scen_run["shock_ret_return"] = reg["ret_2028"]
    if regime_key != "case_baseline":
        scen_run["mortgage_addon"] = 0.0

    gross = (
        p["gross_salary_override"]
        if p["gross_salary_override"] > 0
        else (p["monthly_take_home"] + p["monthly_ret_contrib"]) * 12.0 / (1.0 - p["effective_tax_rate"])
    )
    wages = gross - (p["monthly_ret_contrib"] * 12.0 if p["ret_contrib_type"].startswith("Traditional") else 0.0)
    taxes = {a: state_income_tax(a, wages) for a in STATES}
    median_tax = statistics.median(taxes.values())

    rows = []
    for abbr, info in STATES.items():
        q = dict(p)
        q["gross_salary_override"] = gross
        q["monthly_take_home"] = p["monthly_take_home"] - (taxes[abbr] - median_tax) / 12.0
        q["property_tax_rate"] = info["prop_tax_rate_pct"] / 100.0
        q["state_income_tax"] = taxes[abbr]
        q["include_itemize_tax_saving"] = True
        q["mortgage_rate"] = rate_pct / 100.0

        if reg["home_growth"] is not None:
            q["home_price_growth"] = reg["home_growth"]
        if reg["income_growth"] is not None:
            q["income_growth"] = reg["income_growth"]
        if reg["expense_rent_growth"] is not None:
            q["expense_growth"] = reg["expense_rent_growth"]
            q["rent_growth"] = reg["expense_rent_growth"]

        if price_basis == "typical":
            q["home_price_start"] = values[abbr]
            q["monthly_rent"] = float(info["typical_monthly_rent"])

        if use_state_insurance:
            scale = max(0.55, min(2.2, q["home_price_start"] / 400000.0))
            ann_ins = info["annual_insurance_400k"] * scale
            q["monthly_insurance"] = ann_ins / 12.0
        else:
            ann_ins = q["monthly_insurance"] * 12.0

        df_rent, s_rent = simulate_plan(q, scen_run, purchase_month=0)
        _, s = simulate_plan(q, scen_run, purchase_month=purchase_month, rent_nw_series=df_rent["net_worth"])

        funded = s["cash_before_purch"] >= s["cash_to_close"] - 1e-6
        reserve_ok = funded and s["meets_reserve_y5"]
        dti_ok = (s["front_dti"] <= q["dti_front_limit"] + 1e-9) and (s["back_dti"] <= q["dti_back_limit"] + 1e-9)
        status = "Not Feasible" if not reserve_ok else ("Feasible" if dti_ok else "Stretch (Over DTI)")
        why = (
            "Short on cash to close" if not funded
            else "Cash dips below reserve" if not reserve_ok
            else "Passes cash, reserve & DTI" if dti_ok
            else "Exceeds lender DTI limit"
        )
        prop_tax = s["purchase_price"] * info["prop_tax_rate_pct"] / 100.0
        total_tax = prop_tax + taxes[abbr]
        salt_cap = q["salt_cap"]
        salt_headroom = max(0.0, salt_cap - total_tax)
        net_tax_after_fed = max(0.0, total_tax - s["yr1_tax_saving"])

        slug = info["state"].lower().replace(" ", "-")
        zillow_url = f"https://www.zillow.com/{slug}/"

        rows.append({
            "abbr": abbr,
            "state": info["state"],
            "region": info["region"],
            "status": status,
            "why": why,
            "home_price": s["purchase_price"],
            "rent": q["monthly_rent"],
            "prop_tax_rate": info["prop_tax_rate_pct"],
            "prop_tax": prop_tax,
            "income_tax": taxes[abbr],
            "total_tax": total_tax,
            "net_tax": net_tax_after_fed,
            "salt_deductible": s["yr1_salt"],
            "salt_headroom": salt_headroom,
            "tax_saving": s["yr1_tax_saving"],
            "annual_insurance": ann_ins,
            "monthly_cost": s["mort_pmt"] + prop_tax / 12.0 + q["monthly_insurance"] + q["monthly_hoa"],
            "cash_to_close": s["cash_to_close"],
            "cash_after_close": s["cash_after_close"],
            "front_dti": s["front_dti"] * 100.0,
            "back_dti": s["back_dti"] * 100.0,
            "advantage": s["liq_nw_y5"] - s_rent["liq_nw_y5"],
            "gross_advantage": s["nw_y5"] - s_rent["nw_y5"],
            "zillow_url": zillow_url,
            "zillow": f"[Browse Zillow]({zillow_url})",
        })

    df = pd.DataFrame(rows)
    net_min, net_max = df["net_tax"].min(), df["net_tax"].max()
    pt_min, pt_max = df["prop_tax_rate"].min(), df["prop_tax_rate"].max()
    norm_net = 1.0 - (df["net_tax"] - net_min) / max(1.0, net_max - net_min)
    norm_pt = 1.0 - (df["prop_tax_rate"] - pt_min) / max(0.01, pt_max - pt_min)
    df["tax_score"] = (0.65 * norm_net + 0.35 * norm_pt) * 100.0
    return df


_eval_cache: dict = {}


def evaluate_states_cached(*args) -> pd.DataFrame:
    key = repr(args)
    if key not in _eval_cache:
        if len(_eval_cache) >= 32:
            _eval_cache.clear()
        _eval_cache[key] = evaluate_states(*args)
    return _eval_cache[key]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
METRICS = {
    "status": ("Feasibility (Pass / Stretch / Not Feasible)", None),
    "tax_score": ("Tax Favorability Score (0–100, Higher = Better)", "pts"),
    "advantage": ("Buy vs. Rent Net Worth Advantage (Dec 2031, After Cost)", "$"),
    "total_tax": ("Year-1 Combined Tax (Property + State Income)", "$"),
    "salt_deductible": ("Year-1 Deductible SALT ($40.4k Cap)", "$"),
    "prop_tax_rate": ("Effective Property Tax Rate (%)", "%"),
    "income_tax": ("State Income Tax ($/yr)", "$"),
    "annual_insurance": ("Est. Homeowners Insurance ($/yr)", "$"),
    "monthly_cost": ("All-In Monthly Housing Payment ($)", "$"),
    "home_price": ("Typical Home Price ($)", "$"),
}


def _style_loc_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=14, r=14, t=38, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=DARK, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
    )
    return fig


def build_map(df: pd.DataFrame, metric: str) -> go.Figure:
    _, unit = METRICS[metric]
    hover = (
        "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
        "Home Price: $%{customdata[2]:,.0f} · Monthly: $%{customdata[3]:,.0f}<br>"
        "Prop + Income Tax: $%{customdata[4]:,.0f}/yr (Tax Score: %{customdata[5]:.0f}/100)<br>"
        "Deductible SALT: $%{customdata[6]:,.0f} · Buy vs. Rent: $%{customdata[7]:+,.0f}<extra></extra>"
    )
    cols = ["state", "status", "home_price", "monthly_cost", "total_tax", "tax_score", "salt_deductible", "advantage"]
    fig = go.Figure()
    if metric == "status":
        for status, color in STATUS_COLORS.items():
            d = df[df["status"] == status]
            fig.add_trace(go.Choropleth(
                locations=d["abbr"], z=[1] * len(d), locationmode="USA-states", name=status,
                colorscale=[[0, color], [1, color]], showscale=False, showlegend=True,
                customdata=d[cols].values, hovertemplate=hover, marker_line_color="white",
            ))
    else:
        if metric == "advantage":
            scale = dict(colorscale=[[0, RED], [0.5, "#F1F5F9"], [1, GREEN]], zmid=0)
        elif metric == "tax_score":
            scale = dict(colorscale=[[0, "#FDF2F2"], [0.45, "#CBD5E1"], [1, GREEN]])
        else:
            scale = dict(colorscale=[[0, MINT_SOFT], [1, FOREST_DARK]])
        fig.add_trace(go.Choropleth(
            locations=df["abbr"], z=df[metric], locationmode="USA-states",
            customdata=df[cols].values, hovertemplate=hover, marker_line_color="white",
            colorbar=dict(
                title=None,
                tickprefix="$" if unit == "$" else "",
                ticksuffix="%" if unit == "%" else ("" if unit != "pts" else ""),
                thickness=14,
            ),
            **scale,
        ))
    fig.update_geos(scope="usa", bgcolor="rgba(0,0,0,0)", showlakes=False)
    return _style_loc_fig(fig, 420)


def build_scatter(df: pd.DataFrame, scatter_mode: str = "payoff") -> go.Figure:
    fig = go.Figure()
    if scatter_mode == "payoff":
        med_tax = float(df["total_tax"].median())
        for status, color in STATUS_COLORS.items():
            d = df[df["status"] == status]
            sizes = np.clip(d["home_price"] / 35000.0, 8, 22)
            fig.add_trace(go.Scatter(
                x=d["total_tax"], y=d["advantage"], mode="markers+text", name=status,
                text=d["abbr"], textposition="top center", textfont=dict(size=9, color=DARK),
                marker=dict(color=color, size=sizes, opacity=0.88, line=dict(color=WHITE, width=1)),
                customdata=d[["state", "home_price", "tax_score", "salt_deductible"]].values,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Total Tax: $%{x:,.0f}/yr (SALT: $%{customdata[3]:,.0f})<br>"
                    "Buy vs. Rent (2031): $%{y:+,.0f}<br>"
                    "Home Price: $%{customdata[1]:,.0f} · Tax Score: %{customdata[2]:.0f}/100<extra></extra>"
                ),
            ))
        fig.add_hline(y=0, line_dash="dash", line_color=FOREST_DARK, line_width=1.8)
        fig.add_vline(x=med_tax, line_dash="dot", line_color=SLATE_GRAY, line_width=1.4)
        fig.add_annotation(
            x=df["total_tax"].min(), y=df["advantage"].max(), xanchor="left", yanchor="top",
            text="<b>Low-Tax / Strong Buy Quadrant</b>", showarrow=False,
            bgcolor=MINT_SOFT, bordercolor=GREEN, borderwidth=1, borderpad=4,
            font=dict(size=10, color=FOREST_DARK),
        )
        fig.update_xaxes(title="Year-1 Combined Tax (Property + State Income)", tickformat="$,.0f", gridcolor=GRID)
        fig.update_yaxes(title="Buy Minus Rent Net Worth (Dec 2031, After Selling Cost)", tickformat="$,.0f", gridcolor=GRID)
    else:
        for status, color in STATUS_COLORS.items():
            d = df[df["status"] == status]
            fig.add_trace(go.Scatter(
                x=d["prop_tax_rate"], y=d["income_tax"], mode="markers+text", name=status,
                text=d["abbr"], textposition="top center", textfont=dict(size=9, color=DARK),
                marker=dict(color=color, size=10, opacity=0.9, line=dict(color=WHITE, width=1)),
                customdata=d[["state", "total_tax", "salt_deductible", "tax_score"]].values,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Property Tax Rate: %{x:.2f}% · Income Tax: $%{y:,.0f}/yr<br>"
                    "Combined Tax: $%{customdata[1]:,.0f}/yr · Tax Score: %{customdata[3]:.0f}/100<extra></extra>"
                ),
            ))
        fig.add_annotation(
            x=0.32, y=200, xanchor="left", yanchor="bottom",
            text="<b>Zero Income Tax / Low Property Tax Havens</b>", showarrow=False,
            bgcolor=MINT_SOFT, bordercolor=GREEN, borderwidth=1, borderpad=4,
            font=dict(size=10, color=FOREST_DARK),
        )
        fig.update_xaxes(title="Effective Property Tax Rate (%)", ticksuffix="%", gridcolor=GRID)
        fig.update_yaxes(title="Est. Annual State Wage Income Tax ($)", tickformat="$,.0f", gridcolor=GRID)
    return _style_loc_fig(fig, 410)


def build_rate_chart(live: dict, active_rate: float, case_rate: float) -> go.Figure:
    fig = go.Figure()
    x, y = zip(*live["history"])
    mode = "lines" if len(x) > 10 else "lines+markers"
    fig.add_trace(go.Scatter(
        x=list(x), y=list(y), name="Freddie Mac 30-Yr PMMS (Actual)", mode=mode,
        line=dict(color=DARK, width=2.4), marker=dict(color=DARK, size=7),
        hovertemplate="<b>Freddie Mac 30-Yr</b><br>%{x}: %{y:.2f}%<extra></extra>",
    ))
    for (name, (fx, fy)), color, dash in zip(FORECASTS.items(), [GREEN, BLUE], ["dash", "dot"]):
        fig.add_trace(go.Scatter(
            x=fx, y=fy, name=name, mode="lines",
            line=dict(color=color, dash=dash, width=2.6),
            hovertemplate=f"<b>{name}</b><br>%{{x}}: %{{y:.2f}}%<extra></extra>",
        ))
    fig.add_hline(
        y=active_rate, line_color=GREEN, line_width=1.8, line_dash="dashdot",
        annotation_text=f"Active Tab Rate: {active_rate:.2f}%",
        annotation_position="top left", annotation_bgcolor=MINT_SOFT,
        annotation_font=dict(size=10, color=FOREST_DARK),
    )
    fig.add_hline(
        y=case_rate, line_color=RED, line_width=1.4, line_dash="dot",
        annotation_text=f"Case Study Input: {case_rate:.2f}%",
        annotation_position="bottom left", annotation_bgcolor=FAIL_TINT,
        annotation_font=dict(size=10, color=RED),
    )
    fig.update_yaxes(ticksuffix="%", gridcolor=GRID)
    fig.update_xaxes(showgrid=False)
    return _style_loc_fig(fig, 310)


# ---------------------------------------------------------------------------
# UI Helpers & Tab 6 Layout
# ---------------------------------------------------------------------------
def _kpi_mini(title: str, value: str, sub: str, pill_txt: str, pill_cls: str, icon: str):
    return dbc.Card(
        dbc.CardBody([
            html.Div([
                html.Span(title, className="kpi-label"),
                html.Div(html.I(className=f"bi {icon}"), className="kpi-icon-badge"),
            ], className="d-flex justify-content-between align-items-start mb-1"),
            html.Div(value, className="kpi-value"),
            html.Div([
                html.Span(pill_txt, className=pill_cls),
                html.Span(sub, className="kpi-sub ms-1"),
            ], className="d-flex align-items-center flex-wrap gap-1 mt-2"),
        ], className="p-3"),
        className="border-0 shadow-sm rounded-3 h-100 bg-white kpi-accent-top",
    )


def _money(field: str, header: str, signed: bool = False) -> dict:
    fn = (
        "(params.value >= 0 ? '+$' : '-$') + d3.format(',.0f')(Math.abs(params.value))"
        if signed else "'$' + d3.format(',.0f')(params.value)"
    )
    return {"field": field, "headerName": header, "valueFormatter": {"function": fn}, "type": "numericColumn"}


def _pct(field: str, header: str, places: int = 1) -> dict:
    return {
        "field": field, "headerName": header, "type": "numericColumn",
        "valueFormatter": {"function": f"d3.format('.{places}f')(params.value) + '%'"},
    }


def location_tab():
    columns = [
        {"field": "state", "headerName": "State", "pinned": "left", "width": 155},
        {"field": "region", "headerName": "Region", "width": 105},
        {"field": "status", "headerName": "Feasibility", "width": 165},
        {"field": "why", "headerName": "Reason", "width": 200},
        {"field": "tax_score", "headerName": "Tax Score", "type": "numericColumn", "valueFormatter": {"function": "d3.format('.0f')(params.value) + '/100'"}, "width": 110},
        _money("advantage", "Buy vs Rent '31", signed=True),
        _money("home_price", "Home Price"),
        _money("cash_to_close", "Cash to Close"),
        _money("monthly_cost", "Monthly Pmt"),
        _money("rent", "Rent / mo"),
        _pct("front_dti", "Housing DTI"),
        _pct("back_dti", "Total DTI"),
        _pct("prop_tax_rate", "Prop Tax %", 2),
        _money("prop_tax", "Prop Tax / yr"),
        _money("income_tax", "Income Tax / yr"),
        _money("salt_deductible", "SALT Deduct."),
        _money("tax_saving", "Fed Tax Save"),
        _money("annual_insurance", "Insurance / yr"),
        {"field": "zillow", "headerName": "Zillow", "cellRenderer": "markdown", "width": 120},
    ]

    def ctrl(label, comp, md):
        return dbc.Col([html.Label(label, className="small fw-semibold mb-1 text-charcoal"), comp], md=md, className="mb-2")

    return dbc.Tab(
        label="6. US Location & Market Explorer",
        tab_id="tab-location",
        children=[
            html.Div(className="mt-3", children=[
                dbc.Card(
                    dbc.CardBody([
                        html.Div([
                            html.Div([
                                html.H6("National Feasibility, SALT Tax & US Economic Regime Controls", className="fw-bold mb-0 text-charcoal"),
                                html.Small("Runs the exact Parker model across all 50 states + DC using live FRED rates, Zillow home values, Tax Foundation 2026 taxes & NerdWallet insurance", className="text-muted"),
                            ]),
                            html.Div([
                                dbc.Button(
                                    [html.I(className="bi bi-arrow-repeat me-1"), "Refresh Live FRED & Zillow"],
                                    id="loc-refresh", size="sm", className="btn-bing-outline me-2",
                                ),
                                dbc.Button(
                                    [html.I(className="bi bi-download me-1"), "Export 51-State CSV"],
                                    id="loc-export-csv", size="sm", className="btn-bing-primary",
                                ),
                            ], className="d-flex align-items-center flex-wrap gap-1"),
                        ], className="d-flex justify-content-between align-items-start flex-wrap gap-2 mb-3"),
                        dbc.Row([
                            ctrl("US Economic State (Macro Preset)", dcc.Dropdown(
                                id="loc-regime", clearable=False, value="market_consensus",
                                options=[{"label": v["label"], "value": k} for k, v in ECONOMIC_REGIMES.items()],
                            ), 4),
                            ctrl("Target Purchase Date", dcc.Dropdown(
                                id="loc-month", clearable=False, value=25,
                                options=[
                                    {"label": "Jan 2027", "value": 1},
                                    {"label": "Jan 2029", "value": 25},
                                    {"label": "Jan 2031", "value": 49},
                                ],
                            ), 2),
                            ctrl("Home Price & Rent Basis", dcc.Dropdown(
                                id="loc-basis", clearable=False, value="typical",
                                options=[
                                    {"label": "Each state's typical Zillow price & rent", "value": "typical"},
                                    {"label": "Parker price & rent everywhere (tax effect only)", "value": "same"},
                                ],
                            ), 3),
                            ctrl("US Map Heatmap Metric", dcc.Dropdown(
                                id="loc-metric", clearable=False, value="status",
                                options=[{"label": v[0], "value": k} for k, v in METRICS.items()],
                            ), 3),
                        ]),
                        dbc.Row([
                            dbc.Col([
                                html.Label("Fine-Tune 30-Yr Mortgage Rate Offset (vs. Regime Rate)", className="small fw-semibold mb-1 text-charcoal"),
                                dcc.Slider(
                                    id="loc-rate-offset", min=-2.0, max=2.0, step=0.25, value=0.0,
                                    marks={-2: "-2.0%", -1: "-1.0%", 0: "0% (Preset)", 1: "+1.0%", 2: "+2.0%"},
                                    tooltip={"placement": "bottom", "always_visible": False},
                                ),
                            ], md=6, className="mb-1"),
                            dbc.Col([
                                html.Label("State-Specific Realism Options", className="small fw-semibold mb-1 text-charcoal d-block"),
                                dbc.Switch(
                                    id="loc-state-ins",
                                    label="Use state-specific homeowners insurance (NerdWallet 2026)",
                                    value=True,
                                    className="small mt-1",
                                ),
                            ], md=6, className="mb-1"),
                        ], className="align-items-center mt-1"),
                        html.Div(id="loc-regime-banner", className="mt-2"),
                        html.Small(id="loc-data-status", className="text-muted d-block mt-1"),
                    ], className="p-3"),
                    className="border-0 shadow-sm rounded-3 bg-white mb-3",
                ),

                dcc.Loading(html.Div(id="loc-kpi-row", className="mb-3")),

                dbc.Row([
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody([
                                html.H6("United States Viability & Tax Favorability Map", className="fw-bold mb-0 text-charcoal"),
                                html.Small("Click any state on the map (or table row below) to inspect SALT taxes, cash-to-close, and live Zillow listings", className="text-muted d-block mb-2"),
                                dcc.Loading(dcc.Graph(id="loc-map", config={"displayModeBar": False})),
                            ], className="p-3"),
                            className="border-0 shadow-sm rounded-3 bg-white h-100",
                        ),
                        lg=7, className="mb-3",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody([
                                html.Div([
                                    html.H6("Selected State Deep Dive & SALT Profile", className="fw-bold mb-0 text-charcoal"),
                                    dcc.Dropdown(
                                        id="loc-state", clearable=False, value="NY",
                                        options=[{"label": f"{s['state']} ({a})", "value": a} for a, s in sorted(STATES.items(), key=lambda kv: kv[1]["state"])],
                                        style={"width": "210px"},
                                    ),
                                ], className="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-2"),
                                html.Div(id="loc-detail"),
                            ], className="p-3"),
                            className="border-0 shadow-sm rounded-3 bg-white h-100",
                        ),
                        lg=5, className="mb-3",
                    ),
                ]),

                dbc.Row([
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody([
                                html.Div([
                                    html.Div([
                                        html.H6("Tax Conditions & Buying Feasibility Scatter", className="fw-bold mb-0 text-charcoal"),
                                        html.Small("Bubble size = typical home value; switch modes to inspect SALT tax structure directly", className="text-muted"),
                                    ]),
                                    dbc.RadioItems(
                                        id="loc-scatter-mode",
                                        options=[
                                            {"label": "Taxes vs. Payoff", "value": "payoff"},
                                            {"label": "Property vs. Income Tax (SALT)", "value": "salt"},
                                        ],
                                        value="payoff", inline=True, className="small fw-semibold",
                                    ),
                                ], className="d-flex justify-content-between align-items-start flex-wrap gap-2 mb-2"),
                                dcc.Loading(dcc.Graph(id="loc-scatter", config={"displayModeBar": False})),
                            ], className="p-3"),
                            className="border-0 shadow-sm rounded-3 bg-white h-100",
                        ),
                        lg=7, className="mb-3",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody([
                                html.H6("Live 30-Yr Mortgage Rates & Market Forecasts", className="fw-bold mb-0 text-charcoal"),
                                html.Small("Freddie Mac PMMS history (FRED) paired with Fannie Mae & MBA 2027–2028 projections", className="text-muted d-block mb-2"),
                                dcc.Graph(id="loc-rate-chart", config={"displayModeBar": False}),
                                html.Div(id="loc-rate-note", className="insight-strip mt-2"),
                            ], className="p-3"),
                            className="border-0 shadow-sm rounded-3 bg-white h-100",
                        ),
                        lg=5, className="mb-3",
                    ),
                ]),

                dbc.Card(
                    dbc.CardBody([
                        html.Div([
                            html.Div([
                                html.H6("51-Jurisdiction General Feasibility & SALT Comparison Table", className="fw-bold mb-0 text-charcoal"),
                                html.Small("Click any column header to sort or filter · Click a row to focus that state above · Click 'Browse Zillow' to open live listings", className="text-muted"),
                            ]),
                        ], className="mb-2"),
                        dag.AgGrid(
                            id="loc-grid",
                            columnDefs=columns,
                            defaultColDef={"sortable": True, "filter": True, "resizable": True, "width": 135},
                            getRowStyle={
                                "styleConditions": [
                                    {"condition": "params.data.status === 'Not Feasible'", "style": {"backgroundColor": FAIL_TINT, "color": RED}},
                                    {"condition": "params.data.status === 'Feasible'", "style": {"backgroundColor": "#F7FBF9"}},
                                ]
                            },
                            dashGridOptions={"animateRows": False, "rowSelection": "single", "pagination": True, "paginationPageSize": 15},
                            csvExportParams={"fileName": "parker_51_state_feasibility_salt.csv"},
                            style={"height": "500px", "width": "100%"},
                            className="ag-theme-alpine",
                        ),
                    ], className="p-3"),
                    className="border-0 shadow-sm rounded-3 bg-white mb-3",
                ),

                html.Small(
                    "Screening tool powered by us_state_housing_tax_data.csv & live feeds (not tax advice). "
                    "State income tax models 2026 Married Filing Jointly wage brackets (Tax Foundation 2026) and shifts take-home pay relative to the median state; "
                    "SALT itemizing applies the IRS 2026 $40,400 cap. Effective property taxes from Tax Foundation Facts & Figures 2026 (Table 33); "
                    "home values & rents from Zillow Research ZHVI/ZORI; homeowners insurance from NerdWallet 2026 state averages scaled to dwelling value; "
                    "mortgage rates from Freddie Mac PMMS via FRED (MORTGAGE30US), Fannie Mae ESR (Nov 2026), and MBA (Oct/Nov 2026).",
                    className="text-muted d-block mb-3",
                ),
            ]),
        ],
    )


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
def register_location_callbacks(app, param_inputs, build_active_params, build_active_scenario):
    @app.callback(
        Output("loc-map", "figure"),
        Output("loc-scatter", "figure"),
        Output("loc-grid", "rowData"),
        Output("loc-rate-chart", "figure"),
        Output("loc-kpi-row", "children"),
        Output("loc-regime-banner", "children"),
        Output("loc-data-status", "children"),
        Output("loc-detail", "children"),
        Output("loc-rate-note", "children"),
        *param_inputs,
        Input("loc-regime", "value"),
        Input("loc-month", "value"),
        Input("loc-basis", "value"),
        Input("loc-metric", "value"),
        Input("loc-rate-offset", "value"),
        Input("loc-state-ins", "value"),
        Input("loc-scatter-mode", "value"),
        Input("loc-state", "value"),
        Input("loc-refresh", "n_clicks"),
        Input("main-tabs", "active_tab"),
    )
    def update_location(*args):
        n = len(param_inputs)
        (
            profile, scen_name, start_cash, take_home, nonhousing, rent, extra_sl,
            home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
            reserve_method, job_stab, stay_yrs, sell_fric_pct, job_loss_m,
            include_tax, std_ded, marg_tax_pct, emp_match_pct, ret_type, bonus,
        ) = args[:n]
        (
            regime_key, month, basis, metric, rate_offset, use_state_ins,
            scatter_mode, selected, _clicks, active_tab,
        ) = args[n:]

        if active_tab != "tab-location":
            raise PreventUpdate

        p = build_active_params(
            profile, start_cash, take_home, nonhousing, rent, extra_sl,
            home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
            reserve_method, job_stab, stay_yrs, sell_fric_pct, include_tax, std_ded,
            marg_tax_pct, emp_match_pct, ret_type, bonus,
        )
        scen = build_active_scenario(scen_name, job_loss_m)
        live = get_live(refresh=(ctx.triggered_id == "loc-refresh"))

        reg = ECONOMIC_REGIMES[regime_key]
        case_rate = p["mortgage_rate"] * 100.0
        base_rate = case_rate if reg["rate_mode"] == "case" else live["rate"]
        active_rate = round(max(2.5, min(12.0, base_rate + reg["rate_delta"] + float(rate_offset or 0.0))), 2)

        df = evaluate_states_cached(
            p, scen, int(month), active_rate, basis, live["values"], regime_key, bool(use_state_ins)
        )
        df = df.sort_values("advantage", ascending=False).reset_index(drop=True)

        counts = df["status"].value_counts()
        n_feas = int(counts.get("Feasible", 0))
        n_stretch = int(counts.get("Stretch (Over DTI)", 0))
        n_fail = int(counts.get("Not Feasible", 0))
        feas_df = df[df["status"] == "Feasible"]

        if len(feas_df) > 0:
            top_buy = feas_df.iloc[0]
            top_buy_val = f"{top_buy['state']}"
            top_buy_pill = f"{'+' if top_buy['advantage'] >= 0 else '-'}${abs(top_buy['advantage']):,.0f}"
            top_buy_sub = "Dec '31 Buy vs. Rent"
            top_tax = feas_df.sort_values("tax_score", ascending=False).iloc[0]
            top_tax_val = f"{top_tax['state']}"
            top_tax_pill = f"Score {top_tax['tax_score']:.0f}/100"
            top_tax_sub = f"${top_tax['total_tax']:,.0f}/yr combined tax"
        else:
            top_buy_val, top_buy_pill, top_buy_sub = "None", "0 Feasible", "Try a later date or lower rate"
            top_tax_val, top_tax_pill, top_tax_sub = "None", "N/A", "No feasible states under inputs"

        kpi_row = dbc.Row([
            dbc.Col(_kpi_mini(
                "Feasible US Jurisdictions", f"{n_feas} / 51",
                f"{n_stretch} stretch · {n_fail} not feasible",
                "Pass" if n_feas > 0 else "Fail",
                "pill-compact pill-pass" if n_feas > 0 else "pill-compact pill-fail",
                "bi-geo-alt-fill",
            ), md=3, className="mb-2"),
            dbc.Col(_kpi_mini(
                "Active 30-Yr Mortgage Rate", f"{active_rate:.2f}%",
                f"Fannie Mae '27–'28: {FORECAST_RATE:.1f}%",
                "Live FRED" if live["is_live_rate"] else "Dec '26 Snapshot",
                "pill-context",
                "bi-bank2",
            ), md=3, className="mb-2"),
            dbc.Col(_kpi_mini(
                "Best Feasible Market (2031)", top_buy_val,
                top_buy_sub, top_buy_pill, "pill-metric",
                "bi-trophy-fill",
            ), md=3, className="mb-2"),
            dbc.Col(_kpi_mini(
                "Top Tax-Favorable (Feasible)", top_tax_val,
                top_tax_sub, top_tax_pill, "pill-context",
                "bi-percent",
            ), md=3, className="mb-2"),
        ])

        regime_banner = html.Div([
            html.I(className="bi bi-globe-americas me-2", style={"color": GREEN, "flexShrink": 0}),
            html.Span([html.Strong(f"{reg['label']}: "), reg["summary"]]),
        ], className="insight-strip")

        status_line = f"Mortgage feed: {live['rate']:.2f}% ({live['rate_label']}) · Home values: {live['value_label']}."

        r = df[df["abbr"] == selected].iloc[0]
        pill_cls = "pill-uniform pill-pass" if r["status"] == "Feasible" else ("pill-context" if "Stretch" in r["status"] else "pill-uniform pill-fail")
        salt_capped_note = "Capped at $40.4k" if r["total_tax"] > p["salt_cap"] else f"${r['salt_headroom']:,.0f} under $40.4k cap"
        facts = [
            ("Reason", r["why"]),
            ("Tax Favorability Score", f"{r['tax_score']:.0f} / 100 ({r['region']})"),
            ("Typical Home Price", f"${r['home_price']:,.0f}"),
            ("Cash to Close / Post-Close", f"${r['cash_to_close']:,.0f} / ${r['cash_after_close']:,.0f}"),
            ("Monthly Housing vs. Rent", f"${r['monthly_cost']:,.0f}/mo vs. ${r['rent']:,.0f}/mo"),
            ("Est. Homeowners Insurance", f"${r['annual_insurance']:,.0f}/yr (${r['annual_insurance']/12:,.0f}/mo)"),
            ("Property Tax (Effective)", f"${r['prop_tax']:,.0f}/yr ({r['prop_tax_rate']:.2f}%)"),
            ("State Wage Income Tax", f"${r['income_tax']:,.0f}/yr"),
            ("2026 Deductible SALT", f"${r['salt_deductible']:,.0f}/yr ({salt_capped_note})"),
            ("Est. Yr-1 Federal Tax Saving", f"${r['tax_saving']:,.0f}/yr"),
            ("Housing / Total DTI", f"{r['front_dti']:.1f}% / {r['back_dti']:.1f}%"),
            ("Buy vs. Rent (Dec 2031)", f"{'+' if r['advantage'] >= 0 else '-'}${abs(r['advantage']):,.0f} (after 7% sell cost)"),
        ]
        maps_q = r["state"].replace(" ", "+")
        detail = html.Div([
            html.Div([
                html.Strong(r["state"], className="fs-6 text-charcoal"),
                html.Span(r["status"], className=pill_cls),
            ], className="d-flex justify-content-between align-items-center mb-2 pb-2 border-bottom"),
            html.Table(
                html.Tbody([
                    html.Tr([
                        html.Td(k, className="text-muted pe-2 py-1"),
                        html.Td(v, className="fw-semibold text-end py-1 text-charcoal"),
                    ])
                    for k, v in facts
                ]),
                className="table table-sm table-borderless small mb-3 w-100",
            ),
            html.Div([
                html.A(
                    [html.I(className="bi bi-houses-fill me-1"), "Browse Zillow Listings"],
                    href=r["zillow_url"], target="_blank",
                    className="btn btn-sm btn-bing-primary me-2",
                ),
                html.A(
                    [html.I(className="bi bi-geo-alt me-1"), "Open in Google Maps"],
                    href=f"https://www.google.com/maps/place/{maps_q}", target="_blank",
                    className="btn btn-sm btn-bing-outline",
                ),
            ], className="d-flex flex-wrap gap-1"),
        ])

        rate_note = html.Span(
            f"Live 30-yr average ({live['rate']:.2f}%) sits {live['rate'] - case_rate:+.2f} pts vs. the Case Study 6.50% assumption. "
            f"Fannie Mae (7.2%) and MBA (7.0%–7.3%) expect rates near 7% through 2027–2028."
        )

        return (
            build_map(df, metric),
            build_scatter(df, scatter_mode),
            df.to_dict("records"),
            build_rate_chart(live, active_rate, case_rate),
            kpi_row,
            regime_banner,
            status_line,
            detail,
            rate_note,
        )

    @app.callback(
        Output("loc-state", "value"),
        Input("loc-map", "clickData"),
        Input("loc-grid", "selectedRows"),
        prevent_initial_call=True,
    )
    def pick_state(click, selected_rows):
        trig = ctx.triggered_id
        if trig == "loc-map" and click and click.get("points"):
            return click["points"][0]["location"]
        if trig == "loc-grid" and selected_rows:
            return selected_rows[0]["abbr"]
        return no_update

    @app.callback(
        Output("loc-grid", "exportDataAsCsv"),
        Input("loc-export-csv", "n_clicks"),
        prevent_initial_call=True,
    )
    def export_loc_csv(n):
        return True if n else no_update