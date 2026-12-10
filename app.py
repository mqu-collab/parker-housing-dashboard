"""
Parker Household Home-Buying & Personal Finance Dashboard
Executive-ready Plotly Dash application reconciled with household_inputs.csv
and Parker_Household_Model_Revision_5.xlsx.
"""

from __future__ import annotations
import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dash import Dash, html, dcc, Input, Output, State, ctx, no_update
import dash_bootstrap_components as dbc
import dash_ag_grid as dag

from location_tool import location_tab, register_location_callbacks, get_live

from model_engine import (
    STRATEGY_META,
    JOB_STABILITY_MONTHS,
    BASE_SCENARIOS,
    build_profile_params,
    simulate_plan,
    run_all_strategies,
    find_earliest_safe_month,
    compute_budget_optimizer,
    compute_appreciation_table,
    month_num_to_label,
    get_income_index,
    get_pmi_rate,
    pmt,
)

# ---------------------------------------------------------------------------
# High-Contrast Binghamton Executive Palette (Distinct Strategy Colors)
# ---------------------------------------------------------------------------
FOREST_DARK = "#003B2C"     # Deepest Forest Green (Header / Anchors)
PMS_342 = "#005A43"         # Primary Binghamton Deep Green (Buy Jan 2029 / Pass)
STEEL_BLUE = "#2B6CB0"      # High-Contrast Secondary Accent (Buy Jan 2031 / Stretch)
MINT_SOFT = "#EAF3EF"       # Subtle Green Surface Tint
MINT_BORDER = "#C0D9CE"     # Crisp Sage Border
SLATE_DARK = "#1E293B"      # Primary Charcoal Text (Rent through 2031)
SLATE_GRAY = "#475569"      # Readable Secondary Text (never faded)
SLATE_LIGHT = "#E2E8F0"     # Clean Gridlines
FAIL_RED = "#9B2C2C"        # Deep Crimson (Fail / Not Feasible)
FAIL_TINT = "#FDF2F2"       # Soft Rose Tint (Failed Cards)
INFEAS_GRAY = "#64748B"     # Hatched Muted Slate for Not Feasible Bars
WHITE = "#FFFFFF"

COLORS = {
    "Buy Jan 2027": FAIL_RED,
    "Buy Jan 2029": PMS_342,
    "Buy Jan 2031": STEEL_BLUE,
    "Rent through 2031": SLATE_DARK,
}
LINE_DASH = {
    "Buy Jan 2027": "dot",
    "Buy Jan 2029": "solid",
    "Buy Jan 2031": "solid",
    "Rent through 2031": "dash",
}

# ---------------------------------------------------------------------------
# App Initialization
# ---------------------------------------------------------------------------
FONT_URL = "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"
app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.ZEPHYR, dbc.icons.BOOTSTRAP, FONT_URL],
    title="Parker Household Housing & Wealth Planner",
    suppress_callback_exceptions=False,
)
server = app.server

CASE_DEFAULTS = build_profile_params("Case Study")
CASE_DEFAULTS["standard_deduction"] = 32200.0  # Married Filing Jointly default for "the Parker household"
TARGET_MONTH_OPTIONS = [
    {"label": month_num_to_label(m, CASE_DEFAULTS["starting_year"]), "value": m}
    for m in range(1, 73)
]


# ---------------------------------------------------------------------------
# Formatting & Reusable UI Helpers
# ---------------------------------------------------------------------------
def fmt_currency(val: float, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    sign = "+" if signed and val > 0 else ("-" if val < 0 else "")
    return f"{sign}${abs(val):,.0f}"


def fmt_k(val: float, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    sign = "+" if signed and val > 0 else ("-" if val < 0 else "")
    return f"{sign}${abs(val) / 1000:,.1f}k"


def pluralize(n: int | float, singular: str, plural: str | None = None) -> str:
    pl = plural or f"{singular}s"
    n_int = int(round(n))
    return f"{n_int} {singular if abs(n_int) == 1 else pl}"


def status_pill(text: str, variant: str = "pass", fixed_size: bool = True):
    """Accessible, uniform pill badges pairing color with icons ('pass', 'fail', 'infeasible', 'context', 'metric')."""
    cls_map = {
        "pass": "pill-uniform pill-pass" if fixed_size else "pill-compact pill-pass",
        "fail": "pill-uniform pill-fail" if fixed_size else "pill-compact pill-fail",
        "infeasible": "pill-uniform pill-fail" if fixed_size else "pill-compact pill-fail",
        "context": "pill-context",
        "metric": "pill-metric",
    }
    icon_map = {
        "pass": "bi-check-circle-fill",
        "fail": "bi-x-circle-fill",
        "infeasible": "bi-x-circle-fill",
    }
    icon_cls = icon_map.get(variant)
    content = [html.I(className=f"bi {icon_cls} me-1"), text] if icon_cls else text
    return html.Span(content, className=cls_map.get(variant, "pill-context"))


def insight_strip(text: str, icon: str = "bi-lightbulb-fill"):
    return html.Div([
        html.I(className=f"bi {icon} me-2", style={"color": PMS_342, "flexShrink": 0}),
        html.Span(text),
    ], className="insight-strip mt-2")


def style_figure(
    fig: go.Figure,
    y_prefix: str = "$",
    x_prefix: str = "",
    height: int = 370,
    right_margin: int = 24,
    left_margin: int = 18,
    top_margin: int = 48,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title=None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=SLATE_DARK, size=12),
        margin=dict(l=left_margin, r=right_margin, t=top_margin, b=28),
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            title_text="",
            font=dict(size=11.5, color=SLATE_DARK),
        ),
        xaxis=dict(
            showgrid=False,
            linecolor="#CBD5E1",
            tickprefix=x_prefix,
            tickfont=dict(color=SLATE_DARK, size=11.5),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=SLATE_LIGHT,
            zerolinecolor="#94A3B8",
            tickprefix=y_prefix,
            tickfont=dict(color=SLATE_DARK, size=11.5),
        ),
    )
    return fig


def kpi_card(title: str, value: str, subtitle: str, badge_text: str, badge_variant: str, icon: str, tip_id: str, tip_text: str):
    return dbc.Card(
        dbc.CardBody([
            html.Div([
                html.Div([
                    html.Span(title, className="kpi-label"),
                    html.I(className="bi bi-info-circle ms-1 text-muted", id=tip_id, style={"cursor": "pointer", "fontSize": "0.85rem"}),
                    dbc.Tooltip(tip_text, target=tip_id, placement="top"),
                ], className="d-flex align-items-center"),
                html.Div(html.I(className=f"bi {icon}"), className="kpi-icon-badge"),
            ], className="d-flex justify-content-between align-items-start mb-2"),
            html.Div(value, className="kpi-value"),
            html.Div([
                status_pill(badge_text, badge_variant, fixed_size=(badge_variant in ("pass", "fail", "infeasible"))),
                html.Span(subtitle, className="kpi-sub ms-1"),
            ], className="d-flex align-items-center flex-wrap gap-1 mt-2"),
        ], className="p-3"),
        className="border-0 shadow-sm rounded-3 h-100 bg-white kpi-accent-top",
    )


def chart_card(title: str, subtitle: str, graph_id: str, extra_header=None, footer_id: str | None = None):
    header_right = extra_header if extra_header is not None else html.Div()
    body = [
        html.Div([
            html.Div([
                html.H6(title, className="fw-bold mb-0 text-charcoal"),
                html.Small(subtitle, className="text-muted"),
            ]),
            header_right,
        ], className="d-flex justify-content-between align-items-start flex-wrap gap-2 mb-2"),
        dcc.Graph(id=graph_id, config={"displayModeBar": False}),
    ]
    if footer_id is not None:
        body.append(html.Div(id=footer_id))
    return dbc.Card(
        dbc.CardBody(body, className="p-3"),
        className="border-0 shadow-sm rounded-3 bg-white h-100",
    )


def build_logo():
    if os.path.exists(os.path.join("assets", "logo.png")):
        return html.Img(src=app.get_asset_url("logo.png"), height="42px", className="me-3 rounded-2")
    return html.Div(
        html.I(className="bi bi-house-heart-fill fs-4"),
        className="logo-fallback me-3 d-flex align-items-center justify-content-center",
    )


def compute_reconciled_rate_sensitivity(p: dict, scen: dict, df_rent: pd.DataFrame, target_year: int = 2029) -> pd.DataFrame:
    """Computes both Active-Rule max price (reconciled with Tab 2) and 5-Rule Stretch max price across 5%–9%."""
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
        cost_d = (
            (1.0 - p["down_payment_rate"]) * pmt_d
            + ((1.0 - p["down_payment_rate"]) * pmi_rate / 12.0 if p["down_payment_rate"] < 0.20 else 0.0)
            + (p["property_tax_rate"] + p["maintenance_rate"]) / 12.0
        )
        ess_d = cost_d - p["maintenance_rate"] / 12.0

        c_fe = max(0.0, (p["dti_front_limit"] * gross_m - fixed_owner) / cost_d)
        c_be = max(0.0, (p["dti_back_limit"] * gross_m - sl_p - fixed_owner) / cost_d)
        c_cf = max(0.0, (take_home - nonh - sl_p - p["target_savings_rate"] * take_home - fixed_owner) / cost_d)
        c_ef = max(0.0, (cash_before - day1_fixed - p["ef_months"] * (p["essential_share"] * nonh + sl_p + fixed_owner)) / (day1_scale + p["ef_months"] * ess_d))
        c_flat = max(0.0, (cash_before - day1_fixed - p["required_reserve_flat"]) / day1_scale)

        if p["reserve_method"] == "Flat dollars":
            active_max = min(c_fe, c_be, c_flat)
        elif p["reserve_method"] == "Months of spending":
            c_mos = max(0.0, (cash_before - day1_fixed - p["months_of_spending"] * (nonh + sl_p + fixed_owner)) / (day1_scale + p["months_of_spending"] * cost_d))
            active_max = min(c_fe, c_be, c_mos)
        else:
            active_max = min(c_fe, c_be, c_cf, c_ef, c_flat)

        stretch_max = min(c_fe, c_be, c_cf, c_ef, c_flat)
        rows.append({
            "rate": rate,
            "rate_label": f"{rate*100:.1f}%",
            "active_max_price": active_max,
            "stretch_max_price": stretch_max,
            "monthly_pi": active_max * (1.0 - p["down_payment_rate"]) * pmt_d,
        })
    return pd.DataFrame(rows)


def get_feasible_best_buy(sums: dict, metric_key: str = "liq_nw_y5") -> tuple[str | None, dict | None]:
    feas = {k: v for k, v in sums.items() if k != "Rent through 2031" and v["meets_reserve_y5"]}
    if not feas:
        return None, None
    best_k = max(feas, key=lambda k: feas[k][metric_key])
    return best_k, feas[best_k]


# ---------------------------------------------------------------------------
# Personalization Drawer (Offcanvas) — Real-Life Inputs
# ---------------------------------------------------------------------------
def num_input(label: str, comp_id: str, value: float, step: float = 1, min_v: float | None = 0, max_v: float | None = None, help_txt: str = ""):
    return html.Div([
        dbc.Label(label, className="fw-semibold small mb-1 text-charcoal"),
        dbc.Input(id=comp_id, type="number", value=value, step=step, min=min_v, max=max_v, size="sm", className="rounded-2"),
        html.Small(help_txt, className="text-muted d-block mt-1", style={"fontSize": "0.72rem"}) if help_txt else None,
    ], className="mb-3")


inputs_offcanvas = dbc.Offcanvas(
    id="inputs-drawer",
    title="Household & Real-Life Model Inputs",
    is_open=False,
    placement="end",
    style={"width": "430px"},
    children=[
        html.P(
            "Adjust any assumption below to test your own household. Switch back to 'Case Study' at any time to restore exact assignment numbers.",
            className="small text-muted mb-3",
        ),
        dbc.Accordion([
            dbc.AccordionItem([
                num_input("Starting Liquid Savings ($)", "in-start-cash", CASE_DEFAULTS["starting_liquid_savings"], step=1000),
                num_input("Monthly Take-Home Income ($)", "in-take-home", CASE_DEFAULTS["monthly_take_home"], step=100),
                num_input("Monthly Non-Housing Expenses ($)", "in-nonhousing", CASE_DEFAULTS["monthly_nonhousing"], step=100),
                num_input("Monthly Rent ($)", "in-rent", CASE_DEFAULTS["monthly_rent"], step=50),
                num_input("Extra Monthly Student Loan Prepayment ($)", "in-extra-sl", 0, step=50, help_txt="Prepaying a 5.5% loan beats a 3% cash yield."),
            ], title="1. Household Cash Flow & Debt"),
            dbc.AccordionItem([
                num_input("Home Price (Jan 2027, $)", "in-home-price", CASE_DEFAULTS["home_price_start"], step=5000),
                html.Div([
                    dbc.Label("Down Payment % (Auto-applies PMI if < 20%)", className="fw-semibold small mb-1"),
                    dcc.Dropdown(
                        id="in-dp-rate",
                        options=[{"label": f"{int(x*100)}%", "value": x} for x in [0.03, 0.05, 0.10, 0.15, 0.20]],
                        value=0.20,
                        clearable=False,
                    ),
                ], className="mb-3"),
                num_input("Base Mortgage Rate (%)", "in-mort-rate", 6.5, step=0.125, min_v=1.0, max_v=14.0),
                dbc.Button(
                    [html.I(className="bi bi-broadcast me-1"), "Apply Live FRED 30-Yr Rate"],
                    id="btn-apply-live-rate",
                    size="sm",
                    className="btn-bing-outline w-100 mb-3",
                ),
                num_input("Prepaid Escrow at Closing (Months)", "in-prepaid-escrow", 0, step=1, max_v=12),
                num_input("Inspection, Appraisal & Third-Party Fees ($)", "in-inspection", 0, step=250),
                num_input("Move-In Buffer & Moving Costs ($)", "in-movein", 0, step=500, help_txt="Combined move-in repairs, deposits, and movers."),
                num_input("Monthly HOA ($)", "in-hoa", 0, step=25),
            ], title="2. Home Purchase, PMI & Day-1 Costs"),
            dbc.AccordionItem([
                html.Div([
                    dbc.Label("Reserve Rule Method (Drives Pass/Fail Across All Tabs)", className="fw-semibold small mb-1"),
                    dcc.Dropdown(
                        id="in-reserve-method",
                        options=[
                            {"label": "Flat Dollars (Case Assignment: $18,000)", "value": "Flat dollars"},
                            {"label": "Emergency Fund Target (6-mo Essentials)", "value": "Emergency fund target"},
                            {"label": "Months of Total Spending (3 mo)", "value": "Months of spending"},
                        ],
                        value="Flat dollars",
                        clearable=False,
                    ),
                ], className="mb-3"),
                html.Div([
                    dbc.Label("Job Stability Profile (Emergency Fund Months)", className="fw-semibold small mb-1"),
                    dcc.Dropdown(
                        id="in-job-stability",
                        options=[
                            {"label": "Stable Dual Income (3 months)", "value": "Stable dual income"},
                            {"label": "Stable Single Income (6 months)", "value": "Stable single income"},
                            {"label": "Variable / Commission Income (9 months)", "value": "Variable or commission income"},
                        ],
                        value="Stable single income",
                        clearable=False,
                    ),
                ], className="mb-3"),
                num_input("Planned Stay in Home (Years)", "in-stay-years", 7, step=1, min_v=1, max_v=30),
                num_input("Selling Friction (% of Sale Price)", "in-sell-friction", 7.0, step=0.5, min_v=0.0, max_v=15.0),
                num_input("Custom Job-Loss Stress (Months of $0 Pay in 2028)", "in-job-loss", 0, step=1, min_v=0, max_v=12, help_txt="Active when Scenario = Custom Stress."),
            ], title="3. Emergency Fund, Horizon & Stress"),
            dbc.AccordionItem([
                html.Div([
                    dbc.Label("Include Itemizing Tax Savings in Cash Flow?", className="fw-semibold small mb-1"),
                    dbc.Switch(id="in-include-tax", label="Add federal itemizing savings monthly", value=False),
                ], className="mb-3"),
                html.Div([
                    dbc.Label("Filing Status (IRS 2026 Standard Deduction)", className="fw-semibold small mb-1"),
                    dcc.Dropdown(
                        id="in-std-ded",
                        options=[
                            {"label": "Married Filing Jointly ($32,200)", "value": 32200.0},
                            {"label": "Head of Household ($24,150)", "value": 24150.0},
                            {"label": "Single ($16,100)", "value": 16100.0},
                        ],
                        value=32200.0,
                        clearable=False,
                    ),
                ], className="mb-3"),
                num_input("Current Marginal Federal Tax Rate (%)", "in-marg-tax", 22.0, step=1.0, min_v=10.0, max_v=37.0, help_txt="Used for itemizing tax check today (retirement withdrawal rate is 15%)."),
                num_input("Employer 401(k) Match (% of Contribution)", "in-emp-match", 0.0, step=10.0, min_v=0.0, max_v=100.0),
                html.Div([
                    dbc.Label("Retirement Contribution Tax Treatment", className="fw-semibold small mb-1"),
                    dcc.Dropdown(
                        id="in-ret-type",
                        options=[
                            {"label": "Traditional (Pre-Tax)", "value": "Traditional (pre-tax)"},
                            {"label": "Roth (After-Tax)", "value": "Roth (after-tax)"},
                        ],
                        value="Traditional (pre-tax)",
                        clearable=False,
                    ),
                ], className="mb-3"),
                num_input("Annual After-Tax Bonus ($)", "in-bonus", 0.0, step=500.0),
            ], title="4. Taxes, Career & Retirement"),
        ], start_collapsed=True, always_open=False, flush=True),
        html.Hr(),
        dbc.Button(
            [html.I(className="bi bi-arrow-counterclockwise me-2"), "Reset to Active Profile Defaults"],
            id="btn-reset-inputs",
            className="w-100 fw-semibold btn-bing-outline",
        ),
    ],
)


# ---------------------------------------------------------------------------
# Main Application Layout
# ---------------------------------------------------------------------------
app.layout = dbc.Container(
    fluid=True,
    className="app-canvas px-4 py-3",
    children=[
        dcc.Store(id="actuals-store", data={}),
        inputs_offcanvas,

        # Deep Forest Green Header Bar (Aligned Single-Row Control Toolbar)
        dbc.Card(
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.Div([
                            build_logo(),
                            html.Div([
                                html.H1("Parker Household Housing & Wealth Planner", className="fs-4 fw-bold mb-0 text-white lh-sm"),
                                html.Div(
                                    "2027–2031 Buy vs. Rent Decision Dashboard · Case Study & Personal Finance Extension",
                                    style={"color": MINT_BORDER, "fontSize": "0.82rem"},
                                ),
                            ]),
                        ], className="d-flex align-items-center"),
                    ], xl=5, lg=12, className="mb-2 mb-xl-0"),
                    dbc.Col([
                        html.Div([
                            html.Div([
                                dbc.RadioItems(
                                    id="profile-switch",
                                    options=[
                                        {"label": "Case Study", "value": "Case Study"},
                                        {"label": "My Profile", "value": "My Profile"},
                                    ],
                                    value="Case Study",
                                    inline=True,
                                    className="btn-group header-seg-group",
                                    inputClassName="btn-check",
                                    labelClassName="btn btn-sm btn-header-toggle fw-semibold",
                                    labelCheckedClassName="active",
                                ),
                                html.Div(className="header-divider"),
                                html.Div(
                                    dcc.Dropdown(
                                        id="scenario-select",
                                        options=[
                                            {"label": "Base Case", "value": "Base"},
                                            {"label": "Less Favorable", "value": "Less Favorable"},
                                            {"label": "Custom Stress", "value": "Custom Stress"},
                                        ],
                                        value="Base",
                                        clearable=False,
                                        className="header-dropdown",
                                    ),
                                    style={"width": "152px", "flexShrink": 0},
                                ),
                                html.Div(className="header-divider"),
                                dbc.RadioItems(
                                    id="view-mode",
                                    options=[
                                        {"label": "Visuals", "value": "visuals"},
                                        {"label": "View Ledger", "value": "ledger"},
                                    ],
                                    value="visuals",
                                    inline=True,
                                    className="btn-group header-seg-group",
                                    inputClassName="btn-check",
                                    labelClassName="btn btn-sm btn-header-toggle fw-semibold",
                                    labelCheckedClassName="active",
                                ),
                                html.Div(className="header-divider"),
                                dbc.Button(
                                    [html.I(className="bi bi-sliders me-1"), "Edit Inputs"],
                                    id="btn-open-drawer",
                                    size="sm",
                                    className="fw-semibold px-3 btn-header-cta",
                                ),
                            ], className="header-toolbar"),
                        ], className="d-flex align-items-center justify-content-xl-end justify-content-start"),
                    ], xl=7, lg=12),
                ], className="align-items-center g-2"),
            ], className="py-3 px-4"),
            className="border-0 shadow-sm rounded-3 mb-3 header-bing",
        ),

        # Always-Visible Active Context Bar
        html.Div([
            html.Div(id="active-context-badges", className="d-flex align-items-center flex-wrap gap-2"),
            dbc.Button(
                [html.I(className="bi bi-arrow-clockwise me-1"), "Reset Filters"],
                id="btn-reset-top",
                color="link",
                size="sm",
                className="text-decoration-none fw-semibold p-0",
                style={"color": PMS_342},
            ),
        ], className="d-flex justify-content-between align-items-center px-2 mb-3 flex-wrap gap-2"),

        # Visuals Workspace (6 Executive Tabs)
        html.Div(
            id="visuals-container",
            children=[
                dbc.Tabs(
                    id="main-tabs",
                    active_tab="tab-assignment",
                    className="custom-tabs mb-3",
                    children=[
                        # =====================================================
                        # TAB 1: EXECUTIVE VERDICT & CASE STUDY FRAMEWORK
                        # =====================================================
                        dbc.Tab(
                            label="1. Assignment Verdict & Comparison",
                            tab_id="tab-assignment",
                            children=[
                                html.Div(id="assign-verdict-banner", className="mt-3 mb-3"),
                                html.Div(id="assign-kpi-row", className="mb-3"),
                                dbc.Card(
                                    dbc.CardBody([
                                        html.Div([
                                            html.Div([
                                                html.H6(id="hero-chart-title", className="fw-bold mb-0 text-charcoal"),
                                                html.Small(id="hero-chart-sub", className="text-muted"),
                                            ]),
                                            html.Div([
                                                dbc.RadioItems(
                                                    id="hero-chart-mode",
                                                    options=[
                                                        {"label": "Net Worth vs. Rent", "value": "nw"},
                                                        {"label": "Reserve Stress ($18k)", "value": "cash"},
                                                        {"label": "10-Yr Break-Even", "value": "be"},
                                                    ],
                                                    value="nw",
                                                    inline=True,
                                                    className="small fw-semibold me-3",
                                                ),
                                                dbc.RadioItems(
                                                    id="nw-basis-toggle",
                                                    options=[
                                                        {"label": "After Selling Costs (7%)", "value": "liq"},
                                                        {"label": "Gross (No Selling Cost)", "value": "gross"},
                                                    ],
                                                    value="liq",
                                                    inline=True,
                                                    className="small fw-semibold",
                                                ),
                                            ], className="d-flex align-items-center flex-wrap gap-1"),
                                        ], className="d-flex justify-content-between align-items-start flex-wrap gap-2 mb-2"),
                                        dcc.Graph(id="fig-assign-hero", config={"displayModeBar": False}),
                                        html.Div(id="hero-chart-insight"),
                                    ], className="p-3"),
                                    className="border-0 shadow-sm rounded-3 bg-white mb-3",
                                ),
                                dbc.Card(
                                    dbc.CardBody([
                                        html.Div([
                                            html.Div([
                                                html.H6("Year-5 Comparison: Base Case vs. Less Favorable (Dec 2031)", className="fw-bold mb-0 text-charcoal"),
                                                html.Small("Shows After-Selling-Cost NW (default), Gross NW (assignment rubric), Ending Cash, and Pass/Fail Feasibility", className="text-muted"),
                                            ]),
                                            dbc.RadioItems(
                                                id="assign-table-view",
                                                options=[
                                                    {"label": "Net Worth, Cash & Feasibility", "value": "core"},
                                                    {"label": "Retirement & Total Debt Breakdown", "value": "balance"},
                                                ],
                                                value="core",
                                                inline=True,
                                                className="small fw-semibold",
                                            ),
                                        ], className="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-3"),
                                        html.Div(id="assign-summary-tables"),
                                    ], className="p-3"),
                                    className="border-0 shadow-sm rounded-3 bg-white mb-3",
                                ),
                                html.Div(id="assign-assumptions-panel", className="mb-3"),
                                dbc.Accordion([
                                    dbc.AccordionItem(
                                        id="assign-extra-q-body",
                                        title="Additional Question & Infeasible Plan Disclosure (Why Buy Jan 2027 Looks Good at Year 10)",
                                    ),
                                ], start_collapsed=True, className="shadow-sm rounded-3 bg-white border-0"),
                            ],
                        ),

                        # =====================================================
                        # TAB 2: READINESS SCORECARD & DAY-1 CASH
                        # =====================================================
                        dbc.Tab(
                            label="2. Readiness Scorecard & Day-1 Cash",
                            tab_id="tab-readiness",
                            children=[
                                dbc.Card(
                                    dbc.CardBody([
                                        dbc.Row([
                                            dbc.Col([
                                                dbc.Label("Target Purchase Month (Any of 72 Months)", className="fw-bold small mb-1"),
                                                dcc.Dropdown(
                                                    id="target-month-select",
                                                    options=TARGET_MONTH_OPTIONS,
                                                    value=25,
                                                    clearable=False,
                                                ),
                                            ], md=4),
                                            dbc.Col([
                                                dbc.Label("Quick Action", className="fw-bold small mb-1 d-block"),
                                                dbc.Button(
                                                    [html.I(className="bi bi-calendar-check me-2"), "Jump to Earliest Safe Month"],
                                                    id="btn-jump-safe",
                                                    size="sm",
                                                    className="fw-semibold mt-1 btn-bing-outline",
                                                ),
                                            ], md=3),
                                            dbc.Col([
                                                html.Div(id="readiness-plain-english", className="small text-charcoal pt-2"),
                                            ], md=5),
                                        ], className="align-items-center"),
                                    ], className="p-3"),
                                    className="border-0 shadow-sm rounded-3 bg-white mt-3 mb-3",
                                ),
                                html.Div(id="readiness-4lights", className="mb-3"),
                                dbc.Row([
                                    dbc.Col(
                                        dbc.Card(
                                            dbc.CardBody([
                                                html.H6("Lender Qualification View (DTI Ratios at Closing)", className="fw-bold mb-1 text-charcoal"),
                                                html.Small(
                                                    "DTI (Debt-to-Income) = % of gross pre-tax monthly pay spent on housing & loan payments",
                                                    className="text-muted d-block mb-3",
                                                ),
                                                html.Div(id="readiness-dti-gauges"),
                                            ], className="p-3"),
                                            className="border-0 shadow-sm rounded-3 bg-white h-100",
                                        ),
                                        lg=5, className="mb-3",
                                    ),
                                    dbc.Col(
                                        chart_card(
                                            "Day-1 Cash-to-Close Breakdown vs. Cash Available",
                                            "Stacked closing costs plus active reserve requirement compared directly against liquid cash on hand",
                                            "fig-cash-to-close",
                                            footer_id="ctc-insight",
                                        ),
                                        lg=7, className="mb-3",
                                    ),
                                ]),
                            ],
                        ),

                        # =====================================================
                        # TAB 3: BUDGET OPTIMIZER & EMERGENCY FUND
                        # =====================================================
                        dbc.Tab(
                            label="3. Budget Optimizer & Emergency Fund",
                            tab_id="tab-budget",
                            children=[
                                dbc.Row([
                                    dbc.Col(
                                        chart_card(
                                            "Maximum Affordable Home Price vs. Model Home Price (2027–2031)",
                                            "Bars enforce the active Safe-to-Buy rule (matches Tab 2); dashed blue line shows optional 6-mo EF stretch guardrail",
                                            "fig-budget-max",
                                            footer_id="budget-insight",
                                        ),
                                        lg=7, className="mt-3 mb-3",
                                    ),
                                    dbc.Col(
                                        chart_card(
                                            "Mortgage Rate Sensitivity (5.0% – 9.0%)",
                                            "Line view avoids truncated-bar distortion and shows active cap vs. optional 5-rule stretch cap",
                                            "fig-rate-sens",
                                            extra_header=dcc.Dropdown(
                                                id="rate-sens-year",
                                                options=[{"label": str(y), "value": y} for y in range(2027, 2032)],
                                                value=2029,
                                                clearable=False,
                                                style={"width": "95px"},
                                            ),
                                            footer_id="rate-sens-footer",
                                        ),
                                        lg=5, className="mt-3 mb-3",
                                    ),
                                ]),
                                dbc.Card(
                                    dbc.CardBody([
                                        html.Div([
                                            html.Div([
                                                html.H6("Emergency Fund Coverage Ladder (Optional Personal-Finance Benchmark)", className="fw-bold mb-0 text-charcoal"),
                                                html.Small(id="ef-ladder-sub", className="text-muted"),
                                            ]),
                                            dcc.Dropdown(
                                                id="ef-plan-select",
                                                options=[{"label": st["label"], "value": st["label"]} for st in STRATEGY_META],
                                                value="Buy Jan 2029",
                                                clearable=False,
                                                style={"width": "210px"},
                                            ),
                                        ], className="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-3"),
                                        html.Div(id="ef-ladder-table"),
                                    ], className="p-3"),
                                    className="border-0 shadow-sm rounded-3 bg-white mb-3",
                                ),
                            ],
                        ),

                        # =====================================================
                        # TAB 4: TAXES, RETIREMENT & 10-YEAR SENSITIVITY
                        # =====================================================
                        dbc.Tab(
                            label="4. Taxes, Retirement & 10-Yr View",
                            tab_id="tab-tax-sens",
                            children=[
                                dbc.Row([
                                    dbc.Col(
                                        chart_card(
                                            "10-Year Wealth Spread vs. Renting by Milestone (Years 3, 5, 7 & 10)",
                                            "Defaults to After Selling Costs (7% friction); hatched bars flag Not Feasible plans; unpurchased years omitted",
                                            "fig-10yr-nw",
                                            extra_header=dbc.RadioItems(
                                                id="tenyr-metric-mode",
                                                options=[
                                                    {"label": "After Selling Costs (7%)", "value": "liq_vs_rent"},
                                                    {"label": "Gross (No Selling Cost)", "value": "nw_vs_rent"},
                                                ],
                                                value="liq_vs_rent",
                                                inline=True,
                                                className="small fw-semibold",
                                            ),
                                            footer_id="tenyr-crossover-strip",
                                        ),
                                        lg=7, className="mt-3 mb-3",
                                    ),
                                    dbc.Col(
                                        chart_card(
                                            "Year-1 Tax Check: Itemized vs. IRS 2026 Standard Deduction",
                                            "Informational only in Case Study (taxes excluded from cash flow); switch filing status to test Married vs. Single",
                                            "fig-tax-check",
                                            extra_header=dcc.Dropdown(
                                                id="tax-filing-quick",
                                                options=[
                                                    {"label": "Married Joint ($32.2k)", "value": 32200.0},
                                                    {"label": "Head of House ($24.2k)", "value": 24150.0},
                                                    {"label": "Single ($16.1k)", "value": 16100.0},
                                                ],
                                                value=32200.0,
                                                clearable=False,
                                                style={"width": "185px"},
                                            ),
                                            footer_id="tax-check-strip",
                                        ),
                                        lg=5, className="mt-3 mb-3",
                                    ),
                                ]),
                                dbc.Row([
                                    dbc.Col(
                                        dbc.Card(
                                            dbc.CardBody([
                                                html.Div([
                                                    html.Div([
                                                        html.H6("Home Appreciation Sensitivity & Break-Even Growth", className="fw-bold mb-0 text-charcoal"),
                                                        html.Small("Shows post-purchase annual appreciation required for feasible buying plans to beat renting", className="text-muted"),
                                                    ]),
                                                    dbc.RadioItems(
                                                        id="apprec-horizon",
                                                        options=[{"label": "5-Year (2031)", "value": 5}, {"label": "10-Year (2036)", "value": 10}],
                                                        value=5,
                                                        inline=True,
                                                        className="small fw-semibold",
                                                    ),
                                                ], className="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-3"),
                                                html.Div(id="apprec-table-container"),
                                            ], className="p-3"),
                                            className="border-0 shadow-sm rounded-3 bg-white h-100",
                                        ),
                                        lg=8, className="mb-3",
                                    ),
                                    dbc.Col(
                                        dbc.Card(
                                            dbc.CardBody([
                                                html.H6("Retirement & Employer Match Snapshot", className="fw-bold mb-1 text-charcoal"),
                                                html.Small("Year-5 pre-tax vs. after-tax retirement equivalent (15% withdrawal tax)", className="text-muted d-block mb-3"),
                                                html.Div(id="retirement-snapshot-card"),
                                            ], className="p-3"),
                                            className="border-0 shadow-sm rounded-3 bg-white h-100",
                                        ),
                                        lg=4, className="mb-3",
                                    ),
                                ]),
                            ],
                        ),

                        # =====================================================
                        # TAB 5: LIVE ACTUALS TRACKER (BONUS REAL-LIFE TOOL)
                        # =====================================================
                        dbc.Tab(
                            label="5. Actuals Tracker (Bonus Tool)",
                            tab_id="tab-actuals",
                            children=[
                                dbc.Card(
                                    dbc.CardBody(
                                        html.Div([
                                            status_pill("Bonus Real-Life Tool", "context"),
                                            html.Span(
                                                "Optional post-assignment check-in tracker: enter real month-end bank balances to recalculate the earliest safe purchase month automatically.",
                                                className="small text-charcoal ms-2",
                                            ),
                                        ], className="d-flex align-items-center flex-wrap gap-1"),
                                        className="py-2 px-3",
                                    ),
                                    className="border-0 shadow-sm rounded-3 mt-3 mb-3",
                                    style={"backgroundColor": MINT_SOFT, "borderLeft": f"4px solid {PMS_342}"},
                                ),
                                html.Div(id="actuals-kpi-row", className="mb-3"),
                                dbc.Row([
                                    dbc.Col(
                                        dbc.Card(
                                            dbc.CardBody([
                                                html.Div([
                                                    html.Div([
                                                        html.H6("Monthly Real-Life Check-In (Editable)", className="fw-bold mb-0 text-charcoal"),
                                                        html.Small("Click any tinted cell to enter actual month-end bank cash — earliest safe month updates live", className="text-muted"),
                                                    ]),
                                                    dbc.Button("Clear Actuals", id="btn-clear-actuals", size="sm", className="btn-bing-outline"),
                                                ], className="d-flex justify-content-between align-items-center mb-2"),
                                                dag.AgGrid(
                                                    id="actuals-grid",
                                                    columnDefs=[
                                                        {"field": "month_num", "headerName": "Mo #", "width": 75},
                                                        {"field": "date_str", "headerName": "Month", "width": 100},
                                                        {"field": "planned_cash", "headerName": "Planned Cash", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}, "width": 130},
                                                        {"field": "actual_cash", "headerName": "Actual Cash (Edit)", "editable": True, "type": "numericColumn", "cellStyle": {"backgroundColor": MINT_SOFT, "fontWeight": "600", "color": FOREST_DARK}, "width": 150},
                                                        {"field": "variance", "headerName": "Variance", "valueFormatter": {"function": "params.value == null ? '—' : (params.value >= 0 ? '+$' : '-$') + d3.format(',.0f')(Math.abs(params.value))"}, "width": 115},
                                                    ],
                                                    defaultColDef={"resizable": True, "sortable": False},
                                                    dashGridOptions={"singleClickEdit": True, "stopEditingWhenCellsLoseFocus": True},
                                                    style={"height": "390px", "width": "100%"},
                                                    className="ag-theme-alpine",
                                                ),
                                            ], className="p-3"),
                                            className="border-0 shadow-sm rounded-3 bg-white h-100",
                                        ),
                                        lg=6, className="mb-3",
                                    ),
                                    dbc.Col(
                                        chart_card(
                                            "Actual vs. Planned Pre-Purchase Cash Trajectory",
                                            "Tracks whether your real savings pace pulls forward or delays your earliest safe closing month",
                                            "fig-actuals-track",
                                            footer_id="actuals-insight",
                                        ),
                                        lg=6, className="mb-3",
                                    ),
                                ]),
                            ],
                        ),

                        # =====================================================
                        # TAB 6: US LOCATION, SALT TAX & LIVE MACRO EXPLORER
                        # =====================================================
                        location_tab(),
                    ],
                ),
            ],
        ),

        # Hidden-by-Default Raw Ledger View (AG Grid + CSV Export)
        html.Div(
            id="ledger-container",
            style={"display": "none"},
            children=[
                dbc.Card(
                    dbc.CardBody([
                        html.Div([
                            html.Div([
                                html.H5("120-Month Full Financial Schedule (Audit Ledger)", className="fw-bold mb-0 text-charcoal"),
                                html.Small("Crimson-tinted rows indicate months where accessible cash drops below the required reserve floor", className="text-muted"),
                            ]),
                            html.Div([
                                dcc.Dropdown(
                                    id="ledger-strategy-select",
                                    options=[{"label": st["label"], "value": st["label"]} for st in STRATEGY_META],
                                    value="Buy Jan 2029",
                                    clearable=False,
                                    style={"width": "200px"},
                                    className="me-2",
                                ),
                                dbc.Button(
                                    [html.I(className="bi bi-download me-1"), "Export CSV"],
                                    id="btn-export-csv",
                                    size="sm",
                                    className="fw-semibold btn-bing-primary",
                                ),
                            ], className="d-flex align-items-center"),
                        ], className="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-3"),
                        dag.AgGrid(
                            id="ledger-grid",
                            columnDefs=[
                                {"field": "month_num", "headerName": "Mo", "width": 70, "pinned": "left"},
                                {"field": "date_str", "headerName": "Month", "width": 100, "pinned": "left"},
                                {"field": "take_home", "headerName": "Take-Home", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}},
                                {"field": "housing_paid", "headerName": "Housing Outflow", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}},
                                {"field": "cash_to_close", "headerName": "Cash to Close", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}},
                                {"field": "cash_after_purchase", "headerName": "Post-Close Cash", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}},
                                {"field": "cash_end", "headerName": "Month-End Cash", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}},
                                {"field": "req_reserve", "headerName": "Req. Reserve", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}},
                                {"field": "ret_balance", "headerName": "Retirement", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}},
                                {"field": "home_value", "headerName": "Home Value", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}},
                                {"field": "total_debt", "headerName": "Total Debt", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}},
                                {"field": "net_worth", "headerName": "Gross Net Worth", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}},
                                {"field": "liq_nw", "headerName": "After-Cost NW", "valueFormatter": {"function": "'$' + d3.format(',.0f')(params.value)"}},
                            ],
                            defaultColDef={"sortable": True, "filter": True, "resizable": True, "minWidth": 115},
                            getRowStyle={
                                "styleConditions": [
                                    {"condition": "params.data.reserve_breach === true", "style": {"backgroundColor": FAIL_TINT, "color": FAIL_RED, "fontWeight": "600"}},
                                ]
                            },
                            dashGridOptions={"pagination": True, "paginationPageSize": 24},
                            csvExportParams={"fileName": "parker_household_120m_schedule.csv"},
                            style={"height": "600px", "width": "100%"},
                            className="ag-theme-alpine",
                        ),
                    ], className="p-3"),
                    className="border-0 shadow-sm rounded-3 bg-white",
                ),
            ],
        ),
    ],
)


# ---------------------------------------------------------------------------
# Helper: Collect Active Parameters from UI Controls
# ---------------------------------------------------------------------------
def build_active_params(
    profile, start_cash, take_home, nonhousing, rent, extra_sl,
    home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
    reserve_method, job_stab, stay_yrs, sell_fric_pct, include_tax, std_ded,
    marg_tax_pct, emp_match_pct, ret_type, bonus,
):
    p = build_profile_params(profile)
    p["starting_liquid_savings"] = float(start_cash or 0)
    p["monthly_take_home"] = float(take_home or 0)
    p["monthly_nonhousing"] = float(nonhousing or 0)
    p["monthly_rent"] = float(rent or 0)
    p["extra_sl_payment"] = float(extra_sl or 0)
    p["home_price_start"] = float(home_price or 320000)
    p["down_payment_rate"] = float(dp_rate or 0.20)
    p["mortgage_rate"] = float(mort_rate_pct or 6.5) / 100.0
    p["prepaid_escrow_months"] = int(prepaid_escrow or 0)
    p["inspection_fees"] = float(inspection or 0)
    p["move_in_buffer"] = float(movein or 0)
    p["moving_cost"] = 0.0
    p["monthly_hoa"] = float(hoa or 0)
    p["reserve_method"] = reserve_method or "Flat dollars"
    p["job_stability"] = job_stab or "Stable single income"
    p["ef_months"] = JOB_STABILITY_MONTHS.get(p["job_stability"], 6.0)
    p["planned_stay_years"] = int(stay_yrs or 7)
    p["selling_friction"] = float(sell_fric_pct or 7.0) / 100.0
    p["include_itemize_tax_saving"] = bool(include_tax)
    p["standard_deduction"] = float(std_ded or 32200.0)
    p["marginal_tax_rate"] = float(marg_tax_pct or 22.0) / 100.0
    p["employer_match_rate"] = float(emp_match_pct or 0.0) / 100.0
    if p["employer_match_rate"] > 0 and p["employer_match_cap"] == 0:
        p["employer_match_cap"] = 0.06
    p["ret_contrib_type"] = ret_type or "Traditional (pre-tax)"
    p["annual_bonus"] = float(bonus or 0.0)
    return p


def build_active_scenario(scen_name: str, job_loss_months: int | None):
    scen = dict(BASE_SCENARIOS[scen_name])
    if scen_name == "Custom Stress":
        scen["job_loss_months"] = int(job_loss_months or 0)
    return scen


# ---------------------------------------------------------------------------
# Callbacks: Drawer, View Switcher & Profile Defaults Sync
# ---------------------------------------------------------------------------
@app.callback(
    Output("inputs-drawer", "is_open"),
    Input("btn-open-drawer", "n_clicks"),
    State("inputs-drawer", "is_open"),
    prevent_initial_call=True,
)
def toggle_drawer(n, is_open):
    return not is_open


@app.callback(
    Output("visuals-container", "style"),
    Output("ledger-container", "style"),
    Input("view-mode", "value"),
)
def toggle_view_mode(mode):
    if mode == "ledger":
        return {"display": "none"}, {"display": "block"}
    return {"display": "block"}, {"display": "none"}


@app.callback(
    Output("in-start-cash", "value"),
    Output("in-take-home", "value"),
    Output("in-nonhousing", "value"),
    Output("in-rent", "value"),
    Output("in-extra-sl", "value"),
    Output("in-home-price", "value"),
    Output("in-dp-rate", "value"),
    Output("in-mort-rate", "value"),
    Output("in-prepaid-escrow", "value"),
    Output("in-inspection", "value"),
    Output("in-movein", "value"),
    Output("in-hoa", "value"),
    Output("in-reserve-method", "value"),
    Output("in-job-stability", "value"),
    Output("in-stay-years", "value"),
    Output("in-sell-friction", "value"),
    Output("in-job-loss", "value"),
    Output("in-include-tax", "value"),
    Output("in-std-ded", "value"),
    Output("tax-filing-quick", "value"),
    Output("in-marg-tax", "value"),
    Output("in-emp-match", "value"),
    Output("in-ret-type", "value"),
    Output("in-bonus", "value"),
    Input("profile-switch", "value"),
    Input("btn-reset-inputs", "n_clicks"),
    Input("btn-reset-top", "n_clicks"),
    Input("btn-apply-live-rate", "n_clicks"),
)
def sync_profile_defaults(profile, _n1, _n2, _n_live):
    if ctx.triggered_id == "btn-apply-live-rate":
        live_rate = round(get_live()["rate"], 2)
        return (
            no_update, no_update, no_update, no_update, no_update, no_update,
            no_update, live_rate, no_update, no_update, no_update, no_update,
            no_update, no_update, no_update, no_update, no_update, no_update,
            no_update, no_update, no_update, no_update, no_update, no_update,
        )
    d = build_profile_params(profile)
    std_default = 32200.0 if profile == "Case Study" else d["standard_deduction"]
    return (
        d["starting_liquid_savings"], d["monthly_take_home"], d["monthly_nonhousing"],
        d["monthly_rent"], d["extra_sl_payment"], d["home_price_start"],
        d["down_payment_rate"], round(d["mortgage_rate"] * 100, 3),
        d["prepaid_escrow_months"], d["inspection_fees"],
        d["move_in_buffer"] + d["moving_cost"], d["monthly_hoa"],
        d["reserve_method"], d["job_stability"], d["planned_stay_years"],
        round(d["selling_friction"] * 100, 2), 3 if profile == "My Profile" else 0,
        d["include_itemize_tax_saving"], std_default, std_default,
        round(d["marginal_tax_rate"] * 100, 1), round(d["employer_match_rate"] * 100, 1),
        d["ret_contrib_type"], d["annual_bonus"],
    )


@app.callback(
    Output("ledger-grid", "exportDataAsCsv"),
    Input("btn-export-csv", "n_clicks"),
    prevent_initial_call=True,
)
def export_ledger_csv(n):
    return True if n else no_update


PARAM_INPUTS = [
    Input("profile-switch", "value"),
    Input("scenario-select", "value"),
    Input("in-start-cash", "value"),
    Input("in-take-home", "value"),
    Input("in-nonhousing", "value"),
    Input("in-rent", "value"),
    Input("in-extra-sl", "value"),
    Input("in-home-price", "value"),
    Input("in-dp-rate", "value"),
    Input("in-mort-rate", "value"),
    Input("in-prepaid-escrow", "value"),
    Input("in-inspection", "value"),
    Input("in-movein", "value"),
    Input("in-hoa", "value"),
    Input("in-reserve-method", "value"),
    Input("in-job-stability", "value"),
    Input("in-stay-years", "value"),
    Input("in-sell-friction", "value"),
    Input("in-job-loss", "value"),
    Input("in-include-tax", "value"),
    Input("in-std-ded", "value"),
    Input("in-marg-tax", "value"),
    Input("in-emp-match", "value"),
    Input("in-ret-type", "value"),
    Input("in-bonus", "value"),
]


# ---------------------------------------------------------------------------
# Callback: Active Context Badges + Tab 1 (Assignment Verdict) + Ledger
# ---------------------------------------------------------------------------
@app.callback(
    Output("active-context-badges", "children"),
    Output("assign-verdict-banner", "children"),
    Output("assign-kpi-row", "children"),
    Output("hero-chart-title", "children"),
    Output("hero-chart-sub", "children"),
    Output("fig-assign-hero", "figure"),
    Output("hero-chart-insight", "children"),
    Output("assign-summary-tables", "children"),
    Output("assign-assumptions-panel", "children"),
    Output("assign-extra-q-body", "children"),
    Output("ledger-grid", "rowData"),
    *PARAM_INPUTS,
    Input("hero-chart-mode", "value"),
    Input("nw-basis-toggle", "value"),
    Input("assign-table-view", "value"),
    Input("ledger-strategy-select", "value"),
)
def update_assignment_and_ledger(*args):
    (
        profile, scen_name, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, job_loss_m,
        include_tax, std_ded, marg_tax_pct, emp_match_pct, ret_type, bonus,
        hero_mode, nw_basis, tbl_view, ledger_strat,
    ) = args

    p = build_active_params(
        profile, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, include_tax, std_ded,
        marg_tax_pct, emp_match_pct, ret_type, bonus,
    )
    scen_active = build_active_scenario(scen_name, job_loss_m)
    dfs_active, sums_active = run_all_strategies(p, scen_active)
    _, sums_base = run_all_strategies(p, BASE_SCENARIOS["Base"])
    _, sums_lf = run_all_strategies(p, BASE_SCENARIOS["Less Favorable"])

    nw_key = "liq_nw_y5" if nw_basis == "liq" else "nw_y5"
    basis_lbl = f"After {p['selling_friction']*100:.0f}% Selling Costs" if nw_basis == "liq" else "Gross (No Selling Cost)"

    badges = [
        status_pill(f"Profile: {profile}", "context"),
        status_pill(f"Scenario: {scen_name}", "context"),
        status_pill(f"Down Payment: {int(p['down_payment_rate']*100)}%", "context"),
        status_pill(f"Safe Rule: {p['reserve_method']}", "context"),
        status_pill(f"NW Basis: {basis_lbl}", "context"),
    ]

    feasible_all = {k: v for k, v in sums_active.items() if v["meets_reserve_y5"]}
    best_lbl = max(feasible_all, key=lambda k: feasible_all[k][nw_key]) if feasible_all else "Rent through 2031"
    best_s = sums_active[best_lbl]
    rent_s = sums_active["Rent through 2031"]
    best_buy_lbl, best_buy_s = get_feasible_best_buy(sums_active, nw_key)
    infeas_list = [k for k, v in sums_active.items() if not v["meets_reserve_y5"]]

    if best_lbl == "Rent through 2031" and best_buy_s is not None:
        margin_val = rent_s[nw_key] - best_buy_s[nw_key]
        margin_gross = rent_s["nw_y5"] - best_buy_s["nw_y5"]
        margin_sub = f"Lead over {best_buy_lbl} (best feasible buy)"
        margin_pill = fmt_currency(margin_val, signed=True)
    else:
        margin_val = best_s[nw_key] - rent_s[nw_key]
        margin_gross = best_s["nw_y5"] - rent_s["nw_y5"]
        margin_sub = "vs. Rent through 2031"
        margin_pill = fmt_currency(margin_val, signed=True)

    _, be5_base = compute_appreciation_table(p, sums_base, 5)
    be29_gross = be5_base["Buy Jan 2029"]["no_friction"] * 100
    be29_fric = be5_base["Buy Jan 2029"]["with_friction"] * 100

    fail_str = ", ".join(infeas_list) if infeas_list else "None"
    verdict_banner = dbc.Card(
        dbc.CardBody([
            html.Div([
                html.Div([
                    html.Span("EXECUTIVE VERDICT", className="fw-bold text-uppercase", style={"fontSize": "0.72rem", "letterSpacing": "0.06em", "color": PMS_342}),
                    html.H5(f"Recommendation ({scen_name}): {best_lbl}", className="fw-bold mb-1 text-charcoal"),
                ]),
                status_pill("Pass", "pass"),
            ], className="d-flex justify-content-between align-items-start flex-wrap gap-2 mb-2"),
            dbc.Row([
                dbc.Col([
                    html.Strong("Why it wins: ", className="small"),
                    html.Span(
                        f"Preserves liquidity well above the {fmt_currency(best_s['req_res_at_close'])} reserve floor in both Base and Less Favorable conditions while avoiding upfront closing ({p['closing_costs_rate']*100:.0f}%) and selling ({p['selling_friction']*100:.0f}%) costs over a 5-year window.",
                        className="small text-charcoal",
                    ),
                ], lg=4, className="mb-2 mb-lg-0"),
                dbc.Col([
                    html.Strong("Margin over best feasible buy: ", className="small"),
                    html.Span(
                        f"{fmt_currency(margin_val, signed=True)} ({basis_lbl}) / {fmt_currency(margin_gross, signed=True)} Gross ahead of {best_buy_lbl or 'N/A'} by Dec 2031. Not feasible: {fail_str}.",
                        className="small text-charcoal",
                    ),
                ], lg=4, className="mb-2 mb-lg-0"),
                dbc.Col([
                    html.Strong("What would flip the decision: ", className="small"),
                    html.Span(
                        f"For Buy Jan 2029 to beat renting by Dec 2031, home appreciation must exceed {be29_gross:.1f}%/yr (gross) or {be29_fric:.1f}%/yr (after {p['selling_friction']*100:.0f}% selling cost) vs. {p['home_price_growth']*100:.1f}% modeled — or holding 10+ years without selling.",
                        className="small text-charcoal",
                    ),
                ], lg=4),
            ]),
        ], className="p-3"),
        className="border-0 shadow-sm rounded-3",
        style={"backgroundColor": MINT_SOFT, "borderLeft": f"5px solid {PMS_342}"},
    )

    kpi_row = dbc.Row([
        dbc.Col(kpi_card(
            "Recommended Strategy", best_lbl,
            f"Best feasible choice ({scen_name})",
            "Pass" if best_s["meets_reserve_y5"] else "Not Feasible",
            "pass" if best_s["meets_reserve_y5"] else "fail",
            "bi-award-fill", "tip-rec", "Highest net worth strategy at Dec 2031 that passes the active cash reserve rule.",
        ), md=3, className="mb-2"),
        dbc.Col(kpi_card(
            f"Dec 2031 Net Worth ({'After Cost' if nw_basis == 'liq' else 'Gross'})",
            fmt_currency(best_s[nw_key]),
            margin_sub,
            margin_pill,
            "metric",
            "bi-graph-up-arrow", "tip-nw", "Shows recommended Dec 2031 Net Worth and its exact dollar margin over the best feasible alternative.",
        ), md=3, className="mb-2"),
        dbc.Col(kpi_card(
            "Lowest Cash Point (2027–2031)", fmt_currency(best_s["lowest_cash_y5"]),
            f"Required floor: {fmt_currency(best_s['req_res_at_close'])}",
            "Pass" if best_s["max_shortfall_y5"] == 0 else "Fail",
            "pass" if best_s["max_shortfall_y5"] == 0 else "fail",
            "bi-shield-check", "tip-cash", "Lowest accessible cash balance across all 60 months, including immediately after home purchase.",
        ), md=3, className="mb-2"),
        dbc.Col(kpi_card(
            "Dec 2031 Retirement Balance", fmt_currency(best_s["ret_y5"]),
            f"Student loan paid off: {month_num_to_label(best_s['sl_payoff_month'] or 0, p['starting_year'])}",
            f"Debt: {fmt_currency(best_s['debt_y5'])}",
            "metric",
            "bi-piggy-bank-fill", "tip-ret", "Tracked separately from take-home income ($900/mo contribution). Identical across all 4 housing options.",
        ), md=3, className="mb-2"),
    ])

    fig_hero = go.Figure()
    floor_val = p["required_reserve_flat"] if p["reserve_method"] == "Flat dollars" else sums_active["Buy Jan 2029"]["req_res_at_close"]

    if hero_mode == "nw":
        hero_title = f"Dec 2031 Net Worth Comparison — {basis_lbl} (Starts at $0)"
        hero_sub = "Base Case vs. Less Favorable across all 4 options; hatched bars flag Not Feasible plans"
        strat_labels = [st["label"] for st in STRATEGY_META]
        disp_labels = [
            f"{l}<br>(Not Feasible)" if not sums_base[l]["meets_reserve_y5"] else (
                f"{l}<br>(Fail in Less Fav.)" if not sums_lf[l]["meets_reserve_y5"] else l
            )
            for l in strat_labels
        ]
        vals_b = [sums_base[l][nw_key] for l in strat_labels]
        vals_lf = [sums_lf[l][nw_key] for l in strat_labels]
        pat_b = ["/" if not sums_base[l]["meets_reserve_y5"] else "" for l in strat_labels]
        pat_lf = ["/" if not sums_lf[l]["meets_reserve_y5"] else "" for l in strat_labels]
        col_b = [INFEAS_GRAY if not sums_base[l]["meets_reserve_y5"] else PMS_342 for l in strat_labels]
        col_lf = [FAIL_RED if not sums_lf[l]["meets_reserve_y5"] else STEEL_BLUE for l in strat_labels]

        fig_hero.add_trace(go.Bar(
            x=disp_labels, y=vals_b, name="Base Case",
            marker=dict(color=col_b, pattern=dict(shape=pat_b, solidity=0.65)),
            text=[f"<b>{fmt_k(v)}</b>" + ("<br>Not Feasible" if not sums_base[l]["meets_reserve_y5"] else "") for l, v in zip(strat_labels, vals_b)],
            textposition="outside", textfont=dict(size=10.5, color=SLATE_DARK),
            hovertemplate="<b>%{x} — Base Case</b><br>Dec 2031 NW: $%{y:,.0f}<extra></extra>",
        ))
        fig_hero.add_trace(go.Bar(
            x=disp_labels, y=vals_lf, name="Less Favorable",
            marker=dict(color=col_lf, pattern=dict(shape=pat_lf, solidity=0.65)),
            text=[f"<b>{fmt_k(v)}</b>" + ("<br>Not Feasible" if not sums_lf[l]["meets_reserve_y5"] else "") for l, v in zip(strat_labels, vals_lf)],
            textposition="outside", textfont=dict(size=10.5, color=SLATE_DARK),
            hovertemplate="<b>%{x} — Less Favorable</b><br>Dec 2031 NW: $%{y:,.0f}<extra></extra>",
        ))
        max_h = max(max(vals_b), max(vals_lf))
        style_figure(fig_hero, height=380)
        fig_hero.update_layout(barmode="group", bargap=0.26, bargroupgap=0.1)
        fig_hero.update_yaxes(range=[0, max_h * 1.24])
        hero_ins = insight_strip(
            f"Rent through 2031 leads every feasible buying option in both Base ({fmt_currency(sums_base['Rent through 2031'][nw_key])}) "
            f"and Less Favorable ({fmt_currency(sums_lf['Rent through 2031'][nw_key])}). Hatched bars indicate reserve failures (Not Feasible)."
        )

    elif hero_mode == "cash":
        hero_title = f"Liquidity Stress Test: Lowest Accessible Cash vs. {fmt_currency(floor_val)} Floor"
        hero_sub = "Horizontal comparison of each plan's worst cash balance across 2027–2031 (Base vs. Less Favorable)"
        labels_rev = [st["label"] for st in reversed(STRATEGY_META)]
        b_low = [sums_base[l]["lowest_cash_y5"] for l in labels_rev]
        lf_low = [sums_lf[l]["lowest_cash_y5"] for l in labels_rev]
        min_x = min(min(b_low), min(lf_low), 0) - 24000
        max_x = max(max(b_low), max(lf_low), floor_val) * 1.25

        fig_hero.add_vrect(x0=min_x, x1=floor_val, fillcolor=FAIL_TINT, opacity=0.85, line_width=0)
        fig_hero.add_trace(go.Bar(
            y=labels_rev, x=b_low, orientation="h", name="Base Case (Lowest Cash)",
            marker=dict(
                color=[PMS_342 if v >= floor_val else FAIL_RED for v in b_low],
                pattern=dict(shape=["" if v >= floor_val else "/" for v in b_low], solidity=0.65),
            ),
            text=[f" {fmt_currency(v)}" + (" (Not Feasible)" if v < floor_val else "") for v in b_low],
            textposition="outside", textfont=dict(size=10.5, color=SLATE_DARK), cliponaxis=False,
            hovertemplate="<b>%{y} — Base</b><br>Lowest Cash: $%{x:,.0f}<extra></extra>",
        ))
        fig_hero.add_trace(go.Bar(
            y=labels_rev, x=lf_low, orientation="h", name="Less Favorable (Lowest Cash)",
            marker=dict(
                color=[STEEL_BLUE if v >= floor_val else "#B84A4A" for v in lf_low],
                pattern=dict(shape=["" if v >= floor_val else "/" for v in lf_low], solidity=0.65),
            ),
            text=[f" {fmt_currency(v)}" + (" (Not Feasible)" if v < floor_val else "") for v in lf_low],
            textposition="outside", textfont=dict(size=10.5, color=SLATE_GRAY), cliponaxis=False,
            hovertemplate="<b>%{y} — Less Favorable</b><br>Lowest Cash: $%{x:,.0f}<extra></extra>",
        ))
        fig_hero.add_vline(
            x=floor_val, line_dash="dash", line_color=FOREST_DARK, line_width=2.2,
            annotation_text=f"Required Floor: {fmt_currency(floor_val)}",
            annotation_position="top right", annotation_bgcolor=WHITE,
            annotation_bordercolor=FOREST_DARK, annotation_borderwidth=1,
            annotation_font=dict(size=10.5, color=FOREST_DARK),
        )
        style_figure(fig_hero, y_prefix="", x_prefix="$", height=380, right_margin=95, left_margin=10)
        fig_hero.update_layout(barmode="group", bargap=0.26, bargroupgap=0.1)
        fig_hero.update_xaxes(showgrid=True, gridcolor=SLATE_LIGHT, range=[min_x, max_x])
        fig_hero.update_yaxes(showgrid=False)
        hero_ins = insight_strip(
            f"Buy Jan 2027 drops to {fmt_currency(sums_base['Buy Jan 2027']['lowest_cash_y5'])} immediately (Not Feasible in both scenarios). "
            f"Buy Jan 2029 passes Base ({fmt_currency(sums_base['Buy Jan 2029']['lowest_cash_y5'])}) but fails Less Favorable ({fmt_currency(sums_lf['Buy Jan 2029']['lowest_cash_y5'])}, {fmt_currency(sums_lf['Buy Jan 2029']['max_shortfall_y5'])} short)."
        )

    else:
        col_spread = "liq_vs_rent" if nw_basis == "liq" else "nw_vs_rent"
        hero_title = f"10-Year Break-Even Trajectory vs. Renting ({basis_lbl}, {scen_name})"
        hero_sub = "Buying minus Renting ($0 = break-even); Buy Jan 2027 shown dotted as Not Feasible"
        buy_labels = ["Buy Jan 2027", "Buy Jan 2029", "Buy Jan 2031"]
        all_d = []
        for lbl in buy_labels:
            all_d.extend(dfs_active[lbl][col_spread].tolist())
        y_lo = min(min(all_d, default=-30000), -10000) * 1.18
        y_hi = max(max(all_d, default=15000), 10000) * 1.25

        fig_hero.add_hrect(y0=0, y1=y_hi, fillcolor=MINT_SOFT, opacity=0.75, line_width=0)
        fig_hero.add_hline(y=0, line_color=SLATE_DARK, line_width=2, line_dash="dash")
        for lbl in buy_labels:
            d = dfs_active[lbl]
            is_inf = not sums_active[lbl]["meets_reserve_y5"]
            disp_name = f"{lbl} (Not Feasible)" if is_inf else lbl
            fig_hero.add_trace(go.Scatter(
                x=d["date"], y=d[col_spread], mode="lines", name=disp_name,
                line=dict(color=COLORS[lbl], width=2.2 if is_inf else 3.0, dash="dot" if is_inf else "solid"),
                hovertemplate=f"<b>{disp_name}</b><br>%{{x|%b %Y}}: $%{{y:+,.0f}}<extra></extra>",
            ))
            after_p = d[d["month_num"] >= sums_active[lbl]["purchase_month"]]
            pos_r = after_p[after_p[col_spread] >= 0]
            if len(pos_r) > 0 and not is_inf:
                xo_dt, xo_str = pos_r["date"].iloc[0], pos_r["date_str"].iloc[0]
                fig_hero.add_trace(go.Scatter(
                    x=[xo_dt], y=[0], mode="markers", showlegend=False,
                    marker=dict(symbol="diamond", size=10, color=WHITE, line=dict(color=COLORS[lbl], width=2.5)),
                    hovertemplate=f"<b>{lbl} Break-Even</b>: {xo_str}<extra></extra>",
                ))
        fig_hero.add_vline(x="2031-12-01", line_dash="dot", line_color=SLATE_GRAY)
        fig_hero.add_annotation(x="2031-12-01", y=y_hi * 0.92, text="Dec '31 (Yr 5)", showarrow=False, xanchor="left", xshift=5, font=dict(size=10, color=SLATE_GRAY))
        style_figure(fig_hero, height=380)
        fig_hero.update_layout(hovermode="x unified")
        fig_hero.update_yaxes(range=[y_lo, y_hi])
        hero_ins = insight_strip(
            "After 7% selling costs, NO buying option breaks even against renting within 10 years. Toggle to Gross (No Selling Cost) to see Buy Jan 2029 cross $0 in May 2034 (Base Case)."
            if nw_basis == "liq"
            else "On a Gross (paper) basis in Base Case, Buy Jan 2029 overtakes renting in May 2034 — but fails to break even once 7% selling costs are applied."
        )

    rows = []
    for st in STRATEGY_META:
        lbl = st["label"]
        sb, sl = sums_base[lbl], sums_lf[lbl]
        b_ok, l_ok = sb["meets_reserve_y5"], sl["meets_reserve_y5"]
        liq_delta = sl["liq_nw_y5"] - sb["liq_nw_y5"]
        gross_delta = sl["nw_y5"] - sb["nw_y5"]

        if tbl_view == "core":
            rows.append(html.Tr([
                html.Td([
                    html.Span(className="strategy-dot me-2", style={"backgroundColor": COLORS[lbl]}),
                    html.Strong(lbl),
                    html.Div(
                        "Not Feasible (0% overdraft in Excel)" if not b_ok else (
                            f"Price: {fmt_currency(sb['purchase_price'])}" if sb["purchase_price"] > 0 else "Baseline (No purchase)"
                        ),
                        className="text-muted", style={"fontSize": "0.72rem"},
                    ),
                ]),
                html.Td(html.Strong(fmt_currency(sb["liq_nw_y5"])), className="text-end"),
                html.Td(fmt_currency(sl["liq_nw_y5"]), className="text-end"),
                html.Td(fmt_currency(liq_delta, signed=True), className="text-end fw-semibold", style={"color": FAIL_RED if liq_delta < 0 else PMS_342}),
                html.Td(fmt_currency(sb["nw_y5"]), className="text-end text-muted"),
                html.Td(fmt_currency(sl["nw_y5"]), className="text-end text-muted"),
                html.Td(fmt_currency(sb["cash_y5"]), className="text-end"),
                html.Td(fmt_currency(sl["cash_y5"]), className="text-end"),
                html.Td([
                    status_pill("Pass" if b_ok else "Not Feasible", "pass" if b_ok else "fail"),
                    html.Div(f"Low: {fmt_currency(sb['lowest_cash_y5'])}", className="text-muted mt-1", style={"fontSize": "0.71rem"}),
                ], className="text-center"),
                html.Td([
                    status_pill("Pass" if l_ok else "Not Feasible", "pass" if l_ok else "fail"),
                    html.Div(f"Low: {fmt_currency(sl['lowest_cash_y5'])}", className="text-muted mt-1", style={"fontSize": "0.71rem"}),
                ], className="text-center"),
            ], style={"backgroundColor": FAIL_TINT} if not b_ok else {}))
        else:
            debt_delta = sl["debt_y5"] - sb["debt_y5"]
            rows.append(html.Tr([
                html.Td([html.Span(className="strategy-dot me-2", style={"backgroundColor": COLORS[lbl]}), html.Strong(lbl)]),
                html.Td(fmt_currency(sb["ret_y5"]), className="text-end"),
                html.Td(fmt_currency(sl["ret_y5"]), className="text-end"),
                html.Td(fmt_currency(sl["ret_y5"] - sb["ret_y5"], signed=True), className="text-end", style={"color": FAIL_RED}),
                html.Td(fmt_currency(sb["debt_y5"]), className="text-end"),
                html.Td(fmt_currency(sl["debt_y5"]), className="text-end"),
                html.Td(fmt_currency(debt_delta, signed=True), className="text-end text-muted"),
                html.Td(fmt_currency(sb["nw_y5"]), className="text-end"),
                html.Td(fmt_currency(gross_delta, signed=True), className="text-end fw-semibold", style={"color": FAIL_RED}),
            ]))

    if tbl_view == "core":
        thead = html.Thead([
            html.Tr([
                html.Th("", rowSpan=2, className="align-middle"),
                html.Th(f"After-Cost NW ({p['selling_friction']*100:.0f}% Sell Cost)", colSpan=3, className="text-center border-bottom", style={"backgroundColor": MINT_SOFT, "color": FOREST_DARK}),
                html.Th("Gross NW (Case Rubric)", colSpan=2, className="text-center border-bottom", style={"backgroundColor": "#EDF2F7", "color": SLATE_DARK}),
                html.Th("Dec '31 Cash", colSpan=2, className="text-center border-bottom", style={"backgroundColor": "#EDF2F7", "color": SLATE_DARK}),
                html.Th("Feasibility ($18k Rule)", colSpan=2, className="text-center border-bottom", style={"backgroundColor": FOREST_DARK, "color": WHITE}),
            ], className="small"),
            html.Tr([
                html.Th("Base", className="text-end"), html.Th("Less Fav.", className="text-end"), html.Th("Stress Δ", className="text-end"),
                html.Th("Base", className="text-end"), html.Th("Less Fav.", className="text-end"),
                html.Th("Base", className="text-end"), html.Th("Less Fav.", className="text-end"),
                html.Th("Base", className="text-center"), html.Th("Less Fav.", className="text-center"),
            ], className="table-light small"),
        ])
    else:
        thead = html.Thead([
            html.Tr([
                html.Th("", rowSpan=2, className="align-middle"),
                html.Th("Dec 2031 Retirement", colSpan=3, className="text-center border-bottom", style={"backgroundColor": MINT_SOFT, "color": FOREST_DARK}),
                html.Th("Dec 2031 Total Debt", colSpan=3, className="text-center border-bottom", style={"backgroundColor": "#EDF2F7", "color": SLATE_DARK}),
                html.Th("Gross NW Stress Δ", colSpan=2, className="text-center border-bottom", style={"backgroundColor": FOREST_DARK, "color": WHITE}),
            ], className="small"),
            html.Tr([
                html.Th("Base", className="text-end"), html.Th("Less Fav.", className="text-end"), html.Th("Δ", className="text-end"),
                html.Th("Base", className="text-end"), html.Th("Less Fav.", className="text-end"), html.Th("Δ", className="text-end"),
                html.Th("Base Gross NW", className="text-end"), html.Th("Stress Δ", className="text-end"),
            ], className="table-light small"),
        ])

    summary_tables = dbc.Table([thead, html.Tbody(rows, className="small align-middle")], hover=True, responsive=True, className="mb-0")

    filing_lbl = (
        "Married Filing Jointly ($32,200)" if p["standard_deduction"] >= 30000
        else ("Head of Household ($24,150)" if p["standard_deduction"] >= 20000 else "Single ($16,100)")
    )
    assumptions_panel = dbc.Row([
        dbc.Col(
            dbc.Card(
                dbc.CardBody([
                    html.H6("Key Model Assumptions (from household_inputs.csv & Revision 5)", className="fw-bold mb-2 text-charcoal"),
                    dbc.Row([
                        dbc.Col([
                            html.Div([html.Span("Income / Expense / Rent Growth: ", className="text-muted"), html.Strong(f"{p['income_growth']*100:.1f}% / {p['expense_growth']*100:.1f}% / {p['rent_growth']*100:.1f}% yr")], className="small mb-1"),
                            html.Div([html.Span("Savings Yield / Retirement Return: ", className="text-muted"), html.Strong(f"{p['savings_yield']*100:.1f}% / {p['retirement_return']*100:.1f}% eff.")], className="small mb-1"),
                            html.Div([html.Span("Home Appreciation: ", className="text-muted"), html.Strong(f"{p['home_price_growth']*100:.1f}%/yr")], className="small mb-1"),
                            html.Div([html.Span("Down Payment / Closing / Selling Cost: ", className="text-muted"), html.Strong(f"{p['down_payment_rate']*100:.0f}% / {p['closing_costs_rate']*100:.0f}% / {p['selling_friction']*100:.0f}%")], className="small mb-1"),
                        ], md=6),
                        dbc.Col([
                            html.Div([html.Span("Mortgage / Student Loan Rate: ", className="text-muted"), html.Strong(f"{p['mortgage_rate']*100:.2f}% (30 yr) / {p['sl_rate']*100:.2f}%")], className="small mb-1"),
                            html.Div([html.Span("Filing Status & SALT Cap: ", className="text-muted"), html.Strong(f"{filing_lbl}; SALT $40.4k")], className="small mb-1"),
                            html.Div([html.Span("Why 22% vs. 15% Tax Rates? ", className="text-muted"), html.Strong(f"{p['marginal_tax_rate']*100:.0f}% = current marginal/effective tax (itemizing & gross pay est.); {p['ret_withdrawal_tax']*100:.0f}% = retirement withdrawal tax on Traditional 401(k).")], className="small mb-1"),
                        ], md=6),
                    ]),
                ], className="p-3"),
                className="border-0 shadow-sm rounded-3 bg-white h-100",
            ),
            lg=8, className="mb-2",
        ),
        dbc.Col(
            dbc.Card(
                dbc.CardBody([
                    html.H6("What Changes in 'Less Favorable'?", className="fw-bold mb-2 text-charcoal"),
                    html.Ul([
                        html.Li("Take-home pay drops 15% throughout 2028, then resumes its original path in 2029.", className="mb-1"),
                        html.Li("Retirement investments earn 0% during 2028 (instead of 6.0%).", className="mb-1"),
                        html.Li(f"Mortgage rate is +1.5 percentage points higher ({(p['mortgage_rate']+0.015)*100:.1f}% vs. {p['mortgage_rate']*100:.1f}%).", className="mb-1"),
                        html.Li("Impact: Flips Buy Jan 2029 from Pass to Not Feasible ($14,427 cash vs. $18,000 floor; $3,573 shortfall for 3 months).", className="mb-0 fw-semibold", style={"color": FAIL_RED}),
                    ], className="small mb-0 ps-3"),
                ], className="p-3"),
                className="border-0 shadow-sm rounded-3 bg-white h-100",
                style={"borderLeft": f"4px solid {FAIL_RED}"},
            ),
            lg=4, className="mb-2",
        ),
    ])

    extra_q = html.Div([
        html.P([
            html.Strong("1. Why Buy Jan 2027 Is Flagged 'Not Feasible' (Shortfall Treatment Disclosure): "),
            "In Excel (A_P1 / B_P1), buying in Jan 2027 deducts $73,600 from $42,000 starting cash, dropping cash to -$31,600. "
            "Because the spreadsheet floors savings interest at $0 instead of charging overdraft/borrowing interest, Buy Jan 2027 effectively receives an interest-free 0% loan for 18 months (Base) or 29 months (Less Favorable) and remains below the $18,000 reserve for 27–39 months. "
            "That free bridge is why its Year-10 Gross Net Worth (+$26,990) appears highest even though the plan is financially impossible.",
        ], className="small mb-2"),
        html.P([
            html.Strong("2. Additional Question — Does a 10-Year Horizon Flip the Advice? "),
            f"After 7% selling costs, NO buying plan beats renting even at Year 10 (Buy Jan 2029 trails by {fmt_currency(sums_base['Buy Jan 2029']['liq_nw_y10'] - sums_base['Rent through 2031']['liq_nw_y10'])} in Base). "
            f"Only on a Gross (unsold) basis in Base Case does Buy Jan 2029 overtake renting in May 2034 (+{fmt_currency(sums_base['Buy Jan 2029']['nw_y10'] - sums_base['Rent through 2031']['nw_y10'])} by Year 10); in Less Favorable, renting still wins even on a Gross 10-year basis.",
        ], className="small mb-0"),
    ])

    ledger_rows = dfs_active[ledger_strat].to_dict("records")
    return (
        badges, verdict_banner, kpi_row,
        hero_title, hero_sub, fig_hero, hero_ins,
        summary_tables, assumptions_panel, extra_q, ledger_rows,
    )


# ---------------------------------------------------------------------------
# Callback: Jump to Earliest Safe Purchase Month Button
# ---------------------------------------------------------------------------
@app.callback(
    Output("target-month-select", "value"),
    Input("btn-jump-safe", "n_clicks"),
    *PARAM_INPUTS,
    State("actuals-store", "data"),
    prevent_initial_call=True,
)
def jump_to_safe_month(n, *args):
    if not n:
        return no_update
    (
        profile, scen_name, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, job_loss_m,
        include_tax, std_ded, marg_tax_pct, emp_match_pct, ret_type, bonus,
        actuals_data,
    ) = args
    p = build_active_params(
        profile, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, include_tax, std_ded,
        marg_tax_pct, emp_match_pct, ret_type, bonus,
    )
    scen = build_active_scenario(scen_name, job_loss_m)
    act = {int(k): float(v) for k, v in (actuals_data or {}).items()}
    m_safe, _ = find_earliest_safe_month(p, scen, actuals_cash=act)
    return m_safe if m_safe is not None else 25


# ---------------------------------------------------------------------------
# Callback: Tab 2 (Readiness Scorecard, DTI Gauges & Day-1 Cash)
# ---------------------------------------------------------------------------
@app.callback(
    Output("readiness-plain-english", "children"),
    Output("readiness-4lights", "children"),
    Output("readiness-dti-gauges", "children"),
    Output("fig-cash-to-close", "figure"),
    Output("ctc-insight", "children"),
    *PARAM_INPUTS,
    Input("target-month-select", "value"),
    Input("actuals-store", "data"),
)
def update_readiness(*args):
    (
        profile, scen_name, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, job_loss_m,
        include_tax, std_ded, marg_tax_pct, emp_match_pct, ret_type, bonus,
        target_m, actuals_data,
    ) = args

    p = build_active_params(
        profile, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, include_tax, std_ded,
        marg_tax_pct, emp_match_pct, ret_type, bonus,
    )
    scen = build_active_scenario(scen_name, job_loss_m)
    act = {int(k): float(v) for k, v in (actuals_data or {}).items()}

    df_rent, _ = simulate_plan(p, scen, purchase_month=0, actuals_cash=act)
    _, s = simulate_plan(p, scen, purchase_month=int(target_m), rent_nw_series=df_rent["net_worth"], actuals_cash=act)
    m_safe, _ = find_earliest_safe_month(p, scen, actuals_cash=act)

    c1_ok = s["cash_before_purch"] >= s["cash_to_close"] - 1e-6
    c2_ok = s["meets_reserve_all"]
    c3_ok = s["back_dti"] <= p["dti_back_limit"] + 1e-9
    c4_ok = (s["breakeven_months"] is not None) and (s["breakeven_months"] <= p["planned_stay_years"] * 12)
    failed_cnt = sum(not x for x in [c1_ok, c2_ok, c3_ok, c4_ok])

    safe_lbl = month_num_to_label(m_safe, p["starting_year"]) if m_safe else "Not within 6 yrs"
    rule_desc = "$18,000 flat reserve" if p["reserve_method"] == "Flat dollars" else f"{int(p['ef_months'])}-mo emergency fund"
    plain_english = html.Div([
        html.Strong(f"Closing in {s['purchase_label']}: "),
        f"Price {fmt_currency(s['purchase_price'])}, mortgage {fmt_currency(s['mort_pmt'])}/mo ({s['mort_rate']*100:.2f}%). ",
        f"Earliest safe month under active rule ({rule_desc} + DTI): ",
        html.Strong(f"{safe_lbl}.", style={"color": PMS_342}),
    ])

    def light_card(step_num, title, passed, detail, helper=None, tip_id=None, tip_txt=None):
        border_c = PMS_342 if passed else FAIL_RED
        bg_c = MINT_SOFT if passed else FAIL_TINT
        title_node = html.Span([
            html.Span(f"{step_num}. ", className="text-muted"),
            title,
            html.I(className="bi bi-info-circle ms-1 text-muted", id=tip_id, style={"cursor": "pointer"}) if tip_id else None,
            dbc.Tooltip(tip_txt, target=tip_id, placement="top") if tip_id else None,
        ], className="fw-bold small text-charcoal readiness-title")
        return dbc.Card(
            dbc.CardBody([
                html.Div([
                    title_node,
                    status_pill("Pass" if passed else "Fail", "pass" if passed else "fail"),
                ], className="readiness-card-header"),
                html.Div(detail, className="small text-charcoal mt-2"),
                html.Div(helper, className="text-muted mt-auto pt-2", style={"fontSize": "0.72rem"}) if helper else html.Div(className="mt-auto"),
            ], className="p-3 d-flex flex-column h-100"),
            className="border-0 shadow-sm rounded-3 h-100",
            style={"borderLeft": f"4px solid {border_c}", "backgroundColor": bg_c},
        )

    be_txt = (
        f"Breaks even after {p['selling_friction']*100:.0f}% selling cost in {pluralize(s['breakeven_months'], 'month')}"
        if s["breakeven_months"] is not None
        else f"Does not break even after {p['selling_friction']*100:.0f}% selling costs within 10 years"
    )
    four_lights = dbc.Row([
        dbc.Col(light_card(
            1, "Cash to Close", c1_ok,
            f"Have {fmt_currency(s['cash_before_purch'])} vs. {fmt_currency(s['cash_to_close'])} needed",
            helper="Down payment, closing costs & Day-1 cash",
        ), lg=3, md=6, className="mb-2"),
        dbc.Col(light_card(
            2, "Cash Reserve", c2_ok,
            f"Post-close cash {fmt_currency(s['cash_after_close'])} vs. {fmt_currency(s['req_res_at_close'])} floor",
            helper=f"Active rule: {rule_desc} (matches Tabs 1 & 3)",
        ), lg=3, md=6, className="mb-2"),
        dbc.Col(light_card(
            3, "Debt-to-Income", c3_ok,
            f"Back-end {s['back_dti']*100:.1f}% vs. {p['dti_back_limit']*100:.0f}% lender limit",
            helper="% of gross pre-tax monthly pay spent on housing + loans",
            tip_id="tip-dti-def",
            tip_txt="Debt-to-Income (DTI) is the share of gross monthly pay going toward housing and debt payments. Lenders generally cap back-end DTI at 36%.",
        ), lg=3, md=6, className="mb-2"),
        dbc.Col(light_card(
            4, "Holding Horizon", c4_ok, be_txt,
            helper=f"After {p['selling_friction']*100:.0f}% selling cost · Planned stay: {pluralize(p['planned_stay_years'], 'year')}",
        ), lg=3, md=6, className="mb-2"),
    ], className="g-3")

    fe_pct = s["front_dti"] * 100
    be_pct = s["back_dti"] * 100
    fe_lim = p["dti_front_limit"] * 100
    be_lim = p["dti_back_limit"] * 100

    dti_ui = html.Div([
        html.Div([
            html.Div([html.Strong("Front-End DTI (Housing / Gross Pay)"), html.Span(f"{fe_pct:.1f}% / {fe_lim:.0f}% limit", className="fw-bold")], className="d-flex justify-content-between small mb-1"),
            dbc.Progress(value=min(100, fe_pct / fe_lim * 100), color="success" if fe_pct <= fe_lim else "danger", className="mb-3 bing-progress", style={"height": "12px"}),
        ]),
        html.Div([
            html.Div([html.Strong("Back-End DTI (Housing + Student Loan / Gross Pay)"), html.Span(f"{be_pct:.1f}% / {be_lim:.0f}% limit", className="fw-bold")], className="d-flex justify-content-between small mb-1"),
            dbc.Progress(value=min(100, be_pct / be_lim * 100), color="success" if be_pct <= be_lim else "danger", className="mb-3 bing-progress", style={"height": "12px"}),
        ]),
        html.Hr(),
        html.Div([
            html.Div([html.Span("5-Year Opportunity Cost of Cash to Close", className="text-muted"), html.Strong(fmt_currency(s["opp_cost_5yr"]))], className="d-flex justify-content-between small mb-2"),
            html.Div([html.Span("Required Reserve in Closing Month", className="text-muted"), html.Strong(fmt_currency(s["req_res_at_close"]))], className="d-flex justify-content-between small mb-2"),
            html.Div([
                html.Span("Overall Readiness Status", className="text-muted"),
                status_pill("Pass (4/4)" if failed_cnt == 0 else f"Fail ({4 - failed_cnt}/4)", "pass" if failed_cnt == 0 else "fail"),
            ], className="d-flex justify-content-between small align-items-center"),
        ]),
    ])

    day1_parts = [
        ("Down Payment", float(s["down_pmt_amt"]), FOREST_DARK),
        ("Closing Costs", float(s["closing_amt"]), PMS_342),
        ("Prepaid Escrow", float(s["prepaid_escrow"]), STEEL_BLUE),
        ("Inspection & Fees", float(s["inspection_fees"]), "#4A5568"),
        ("Move-In & Moving", float(s["move_in_buffer"] + s["moving_cost"]), "#718096"),
        ("Required Reserve", float(s["req_res_at_close"]), "#CBD5E1"),
    ]
    total_needed_with_res = float(s["cash_to_close"] + s["req_res_at_close"])
    cash_avail = float(s["cash_before_purch"])
    surplus_over_res = cash_avail - total_needed_with_res

    fig_ctc = go.Figure()
    for name, val, col in day1_parts:
        if val <= 0:
            continue
        fig_ctc.add_trace(go.Bar(
            y=["Cash Needed<br>(Close + Reserve)"], x=[val], orientation="h", name=name,
            marker_color=col,
            text=[fmt_k(val) if val > total_needed_with_res * 0.11 else ""],
            textposition="inside", textfont=dict(color=WHITE if col != "#CBD5E1" else SLATE_DARK, size=11),
            hovertemplate=f"<b>{name}</b>: $%{{x:,.0f}}<extra></extra>",
        ))
    fig_ctc.add_trace(go.Bar(
        y=["Cash Available<br>Before Closing"], x=[cash_avail], orientation="h", name="Liquid Cash Available",
        marker_color=PMS_342 if surplus_over_res >= 0 else FAIL_RED,
        text=[f"<b>{fmt_currency(cash_avail)}</b>"],
        textposition="inside", textfont=dict(color=WHITE, size=12),
        hovertemplate="<b>Cash Available</b>: $%{x:,.0f}<extra></extra>",
    ))
    fig_ctc.add_vline(
        x=total_needed_with_res, line_dash="dash", line_color=SLATE_DARK, line_width=2,
        annotation_text=f"Close + Reserve Target: {fmt_currency(total_needed_with_res)}",
        annotation_position="top right", annotation_bgcolor=WHITE,
        annotation_bordercolor=SLATE_DARK, annotation_borderwidth=1,
        annotation_font=dict(size=10.5, color=SLATE_DARK),
    )
    max_x_c = max(total_needed_with_res, cash_avail, 50000) * 1.18
    style_figure(fig_ctc, y_prefix="", x_prefix="$", height=290, right_margin=24, left_margin=10)
    fig_ctc.update_layout(barmode="stack", bargap=0.38)
    fig_ctc.update_xaxes(showgrid=True, gridcolor=SLATE_LIGHT, range=[0, max_x_c])
    fig_ctc.update_yaxes(showgrid=False)

    ctc_msg = (
        f"You have a {fmt_currency(surplus_over_res)} cushion above closing costs + active reserve in {s['purchase_label']}."
        if surplus_over_res >= 0
        else f"You are {fmt_currency(abs(surplus_over_res))} short of covering both closing costs ({fmt_currency(s['cash_to_close'])}) and your {fmt_currency(s['req_res_at_close'])} reserve in {s['purchase_label']}."
    )
    return plain_english, four_lights, dti_ui, fig_ctc, insight_strip(ctc_msg)


# ---------------------------------------------------------------------------
# Callback: Tab 3 (Reconciled Budget Optimizer & Emergency Fund Ladder)
# ---------------------------------------------------------------------------
@app.callback(
    Output("fig-budget-max", "figure"),
    Output("budget-insight", "children"),
    Output("fig-rate-sens", "figure"),
    Output("rate-sens-footer", "children"),
    Output("ef-ladder-sub", "children"),
    Output("ef-ladder-table", "children"),
    *PARAM_INPUTS,
    Input("rate-sens-year", "value"),
    Input("ef-plan-select", "value"),
)
def update_budget_and_ef(*args):
    (
        profile, scen_name, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, job_loss_m,
        include_tax, std_ded, marg_tax_pct, emp_match_pct, ret_type, bonus,
        rate_yr, ef_plan_lbl,
    ) = args

    p = build_active_params(
        profile, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, include_tax, std_ded,
        marg_tax_pct, emp_match_pct, ret_type, bonus,
    )
    scen = build_active_scenario(scen_name, job_loss_m)
    dfs, sums = run_all_strategies(p, scen)
    df_rent = dfs["Rent through 2031"]

    bo = compute_budget_optimizer(p, scen, df_rent)
    if p["reserve_method"] == "Flat dollars":
        active_cols = ["Front-end DTI", "Back-end DTI", "Flat reserve"]
        bo["active_max"] = bo[active_cols].min(axis=1)
        bo["active_rule"] = bo[active_cols].idxmin(axis=1)
        short_rule_map = {"Front-end DTI": "Front DTI", "Back-end DTI": "Back DTI", "Flat reserve": "$18k Reserve"}
    else:
        bo["active_max"] = bo["rec_max_price"]
        bo["active_rule"] = bo["binding_rule"]
        short_rule_map = {
            "Front-end DTI": "Front DTI", "Back-end DTI": "Back DTI",
            "Savings target": "20% Savings", "Emergency-fund cash": "6-mo EF", "Flat reserve": "Flat Res.",
        }
    bo["active_within"] = bo["active_max"] >= bo["model_price"]
    bo["active_headroom"] = bo["active_max"] - bo["model_price"]

    fig_bo = go.Figure()
    fig_bo.add_trace(go.Bar(
        x=bo["year"].astype(str), y=bo["active_max"],
        name="Max Safe Price (Active Rule)",
        marker=dict(
            color=[PMS_342 if ok else INFEAS_GRAY for ok in bo["active_within"]],
            pattern=dict(shape=["" if ok else "/" for ok in bo["active_within"]], solidity=0.65),
        ),
        text=[f"<b>{fmt_k(v)}</b><br>{short_rule_map.get(r, r)}" for v, r in zip(bo["active_max"], bo["active_rule"])],
        textposition="outside", textfont=dict(size=10, color=SLATE_DARK), cliponaxis=False,
        hovertemplate="<b>%{x} Active Rule Max</b>: $%{y:,.0f}<extra></extra>",
    ))
    fig_bo.add_trace(go.Scatter(
        x=bo["year"].astype(str), y=bo["model_price"], name="Model Home Price",
        mode="lines+markers", line=dict(color=SLATE_DARK, width=3),
        marker=dict(size=8, color=WHITE, line=dict(color=SLATE_DARK, width=2.2)),
        hovertemplate="<b>%{x} Model Home</b>: $%{y:,.0f}<extra></extra>",
    ))
    if p["reserve_method"] == "Flat dollars":
        fig_bo.add_trace(go.Scatter(
            x=bo["year"].astype(str), y=bo["rec_max_price"], name="Optional 5-Rule Stretch (6-mo EF)",
            mode="lines+markers", line=dict(color=STEEL_BLUE, dash="dash", width=2.4),
            marker=dict(size=6, color=STEEL_BLUE),
            hovertemplate="<b>%{x} 5-Rule Stretch Cap</b>: $%{y:,.0f}<extra></extra>",
        ))
    max_bo_y = max(bo["active_max"].max(), bo["model_price"].max())
    style_figure(fig_bo, height=365, top_margin=52)
    fig_bo.update_yaxes(range=[0, max_bo_y * 1.32])

    first_active_ok = bo[bo["active_within"]]
    first_stretch_ok = bo[bo["within_budget"]]
    yr_act = int(first_active_ok["year"].iloc[0]) if len(first_active_ok) > 0 else None
    yr_str = int(first_stretch_ok["year"].iloc[0]) if len(first_stretch_ok) > 0 else None
    if p["reserve_method"] == "Flat dollars" and yr_act is not None:
        hr_act = float(first_active_ok["active_headroom"].iloc[0])
        bo_msg = (
            f"Under the active $18,000 rule (consistent with Tab 2's Sep 2028 safe date), the model home passes in Jan {yr_act} "
            f"(+{fmt_currency(hr_act)} headroom). Under the stricter optional 6-mo EF stretch guardrail, it passes in {yr_str or 'later'}."
        )
    elif yr_act is not None:
        bo_msg = f"Under the active {int(p['ef_months'])}-month emergency fund rule, the model home first fits inside all 5 caps in {yr_act}."
    else:
        bo_msg = "Under current inputs, the model home exceeds the active budget cap across 2027–2031."

    yr_sel = int(rate_yr or 2029)
    rs = compute_reconciled_rate_sensitivity(p, scen, df_rent, yr_sel)
    target_price_yr = float(bo.loc[bo["year"] == yr_sel, "model_price"].iloc[0])

    fig_rs = go.Figure()
    fig_rs.add_trace(go.Scatter(
        x=rs["rate_label"], y=rs["active_max_price"], mode="lines+markers+text",
        name="Active Rule Max Price",
        line=dict(color=PMS_342, width=3), marker=dict(size=8, color=PMS_342),
        text=[f"${v/1000:.0f}k" if i % 2 == 0 else "" for i, v in enumerate(rs["active_max_price"])],
        textposition="top center", textfont=dict(size=10, color=FOREST_DARK),
        customdata=rs["monthly_pi"],
        hovertemplate="<b>Rate %{x} (Active Rule)</b><br>Max Price: $%{y:,.0f}<br>Est. Monthly P&I: $%{customdata:,.0f}<extra></extra>",
    ))
    if p["reserve_method"] == "Flat dollars":
        fig_rs.add_trace(go.Scatter(
            x=rs["rate_label"], y=rs["stretch_max_price"], mode="lines+markers",
            name="Optional 5-Rule Stretch",
            line=dict(color=STEEL_BLUE, width=2.2, dash="dash"), marker=dict(size=6, color=STEEL_BLUE),
            hovertemplate="<b>Rate %{x} (5-Rule Stretch)</b><br>Max Price: $%{y:,.0f}<extra></extra>",
        ))
    fig_rs.add_hline(
        y=target_price_yr, line_dash="dot", line_color=SLATE_DARK, line_width=2,
        annotation_text=f"{yr_sel} Model Home: {fmt_currency(target_price_yr)}",
        annotation_position="bottom right", annotation_bgcolor=WHITE,
        annotation_bordercolor=SLATE_DARK, annotation_borderwidth=1,
        annotation_font=dict(size=10, color=SLATE_DARK),
    )
    lo_y = min(rs["active_max_price"].min(), rs["stretch_max_price"].min(), target_price_yr)
    hi_y = max(rs["active_max_price"].max(), rs["stretch_max_price"].max(), target_price_yr)
    span = max(hi_y - lo_y, 25000)
    style_figure(fig_rs, height=300, right_margin=16, left_margin=16, top_margin=46)
    fig_rs.update_layout(hovermode="x unified")
    fig_rs.update_yaxes(range=[max(0, lo_y - span * 0.35), hi_y + span * 0.45])

    p_5 = float(rs.loc[rs["rate_label"] == "5.0%", "active_max_price"].iloc[0])
    p_9 = float(rs.loc[rs["rate_label"] == "9.0%", "active_max_price"].iloc[0])
    rs_footer = dbc.Row([
        dbc.Col([html.Div("Active Cap @ 5.0%", className="text-muted", style={"fontSize": "0.72rem"}), html.Strong(fmt_currency(p_5), style={"color": PMS_342})], width=4),
        dbc.Col([html.Div("Active Cap @ 9.0%", className="text-muted", style={"fontSize": "0.72rem"}), html.Strong(fmt_currency(p_9))], width=4),
        dbc.Col([html.Div("5% → 9% Swing", className="text-muted", style={"fontSize": "0.72rem"}), html.Strong(fmt_currency(p_9 - p_5, signed=True), style={"color": FAIL_RED if p_9 < p_5 else PMS_342})], width=4),
    ], className="text-center g-2 pt-2 mt-1 border-top")

    s_ef = sums[ef_plan_lbl]
    cash_hand = s_ef["cash_after_close"]
    ess_m = s_ef["ess_at_start"]
    loans_m = s_ef["loan_pmts_at_start"]
    ef_sub = (
        f"Note: Case Study feasibility uses the $18,000 flat floor; the {pluralize(p['ef_months'], 'month')} target below ({fmt_currency(p['ef_months']*ess_m)}) is an optional personal-finance stretch benchmark."
        if p["reserve_method"] == "Flat dollars"
        else f"Active reserve rule: {pluralize(p['ef_months'], 'month')} of essential post-purchase bills ({fmt_currency(p['ef_months']*ess_m)})."
    )
    rows = []
    for mo in [1, 3, 6, 9, 12]:
        needed = mo * ess_m
        loan_share = mo * loans_m
        surplus = cash_hand - needed
        is_target = abs(mo - p["ef_months"]) < 0.1
        rows.append(html.Tr([
            html.Td([html.Strong(pluralize(mo, "Month")), status_pill("Stretch Target" if p["reserve_method"] == "Flat dollars" else "Active Target", "context") if is_target else None], className="d-flex align-items-center gap-2"),
            html.Td(fmt_currency(needed), className="text-end"),
            html.Td(fmt_currency(loan_share), className="text-end text-muted"),
            html.Td(fmt_currency(cash_hand), className="text-end"),
            html.Td(fmt_currency(surplus, signed=True), className="text-end fw-semibold", style={"color": PMS_342 if surplus >= 0 else FAIL_RED}),
            html.Td(status_pill("Pass" if surplus >= 0 else "Fail", "pass" if surplus >= 0 else "fail"), className="text-center"),
        ], style={"backgroundColor": MINT_SOFT} if is_target else {}))

    ef_tbl = dbc.Table([
        html.Thead(html.Tr([
            html.Th("Coverage Tier"), html.Th("Total Essentials Fund", className="text-end"),
            html.Th("Loan Payments Portion", className="text-end"), html.Th("Post-Close Cash on Hand", className="text-end"),
            html.Th("Surplus / (Shortfall)", className="text-end"), html.Th("Status", className="text-center"),
        ]), className="table-light small"),
        html.Tbody(rows, className="small align-middle"),
    ], hover=True, responsive=True, className="mb-0")
    return fig_bo, insight_strip(bo_msg), fig_rs, rs_footer, ef_sub, ef_tbl


# ---------------------------------------------------------------------------
# Callback: Tab 4 (Taxes, Retirement & 10-Yr Sensitivity)
# ---------------------------------------------------------------------------
@app.callback(
    Output("fig-10yr-nw", "figure"),
    Output("tenyr-crossover-strip", "children"),
    Output("fig-tax-check", "figure"),
    Output("tax-check-strip", "children"),
    Output("apprec-table-container", "children"),
    Output("retirement-snapshot-card", "children"),
    *PARAM_INPUTS,
    Input("tenyr-metric-mode", "value"),
    Input("tax-filing-quick", "value"),
    Input("apprec-horizon", "value"),
)
def update_tax_and_sensitivity(*args):
    (
        profile, scen_name, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, job_loss_m,
        include_tax, std_ded, marg_tax_pct, emp_match_pct, ret_type, bonus,
        tenyr_mode, tax_quick_std, apprec_h,
    ) = args

    p = build_active_params(
        profile, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, include_tax, std_ded,
        marg_tax_pct, emp_match_pct, ret_type, bonus,
    )
    active_std_ded = float(tax_quick_std or p["standard_deduction"])
    scen = build_active_scenario(scen_name, job_loss_m)
    dfs, sums = run_all_strategies(p, scen)

    milestones = [("Year 3<br>(2029)", 36), ("Year 5<br>(2031)", 60), ("Year 7<br>(2033)", 84), ("Year 10<br>(2036)", 120)]
    buy_plans = [st for st in STRATEGY_META if st["purchase_month"] > 0]

    fig_10 = go.Figure()
    all_m_vals = []
    for st in buy_plans:
        lbl = st["label"]
        d = dfs[lbl]
        is_inf = not sums[lbl]["meets_reserve_y5"]
        disp_name = f"{lbl} (Not Feasible)" if is_inf else lbl
        bar_col = INFEAS_GRAY if is_inf else COLORS[lbl]
        vals, texts = [], []
        for _, m_idx in milestones:
            if m_idx < st["purchase_month"]:
                vals.append(None)
                texts.append("")
            else:
                v = float(d.iloc[m_idx - 1][tenyr_mode])
                vals.append(v)
                all_m_vals.append(v)
                texts.append(fmt_k(v, signed=True))
        fig_10.add_trace(go.Bar(
            x=[m_lbl for m_lbl, _ in milestones], y=vals, name=disp_name,
            marker=dict(color=bar_col, pattern=dict(shape="/" if is_inf else "", solidity=0.65)),
            text=texts, textposition="outside", textfont=dict(size=10, color=SLATE_DARK), cliponaxis=False,
            hovertemplate=f"<b>{disp_name}</b> — %{{x}}<br>Spread vs. Rent: $%{{y:+,.0f}}<extra></extra>",
        ))

    y_lo = min(min(all_m_vals, default=-30000), -10000) * 1.32
    y_hi = max(max(all_m_vals, default=15000), 10000) * 1.36
    fig_10.add_hrect(y0=0, y1=y_hi, fillcolor=MINT_SOFT, opacity=0.75, line_width=0)
    fig_10.add_hline(y=0, line_color=FOREST_DARK, line_width=2, line_dash="dash")
    fig_10.add_annotation(
        x="Year 3<br>(2029)", y=y_hi * 0.22, xshift=38,
        text="Buy '31:<br>Not yet<br>purchased", showarrow=False,
        font=dict(size=9.5, color=SLATE_GRAY), bgcolor=WHITE, bordercolor=SLATE_LIGHT, borderwidth=1, borderpad=3,
    )
    style_figure(fig_10, height=340, top_margin=50)
    fig_10.update_layout(barmode="group", bargap=0.22, bargroupgap=0.08)
    fig_10.update_yaxes(range=[y_lo, y_hi])

    xo_cards = []
    for st in buy_plans:
        lbl = st["label"]
        d = dfs[lbl]
        is_inf = not sums[lbl]["meets_reserve_y5"]
        after_p = d[d["month_num"] >= st["purchase_month"]]
        pos_rows = after_p[after_p[tenyr_mode] >= 0]
        xo_str = pos_rows["date_str"].iloc[0] if len(pos_rows) > 0 else "Not in 10 yrs"
        yr10_val = float(d[tenyr_mode].iloc[-1])
        xo_cards.append(dbc.Col([
            html.Div([lbl, " · Not Feasible" if is_inf else ""], className="fw-semibold", style={"fontSize": "0.73rem", "color": FAIL_RED if is_inf else SLATE_GRAY}),
            html.Strong(f"Break-Even: {xo_str}", style={"color": PMS_342 if (xo_str != "Not in 10 yrs" and not is_inf) else FAIL_RED, "fontSize": "0.82rem"}),
            html.Div(f"Yr 10: {fmt_currency(yr10_val, signed=True)}", className="small text-charcoal"),
        ], width=4))
    xo_strip = dbc.Row(xo_cards, className="text-center g-2 pt-2 mt-1 border-top")

    buy_labels = ["Buy Jan 2031", "Buy Jan 2029", "Buy Jan 2027"]
    y_cats = ["Standard<br>Deduction"] + [l.replace("Buy Jan ", "Buy '") for l in buy_labels]

    def calc_tax_sav(lbl_k):
        return max(0.0, sums[lbl_k]["yr1_itemized"] - active_std_ded) * p["marginal_tax_rate"]

    fig_tax = go.Figure()
    fig_tax.add_trace(go.Bar(
        y=["Standard<br>Deduction"], x=[active_std_ded], orientation="h",
        name="Standard Deduction", marker_color=SLATE_DARK,
        text=[f" <b>{fmt_currency(active_std_ded)}</b>"],
        textposition="outside", textfont=dict(size=10.5, color=SLATE_DARK), cliponaxis=False,
        hovertemplate="<b>IRS Standard Deduction</b>: $%{x:,.0f}<extra></extra>",
    ))
    fig_tax.add_trace(go.Bar(
        y=[l.replace("Buy Jan ", "Buy '") for l in buy_labels],
        x=[sums[l]["yr1_int"] for l in buy_labels], orientation="h",
        name="Yr-1 Mortgage Int.", marker_color=PMS_342,
        hovertemplate="<b>%{y} Mortgage Interest</b>: $%{x:,.0f}<extra></extra>",
    ))
    fig_tax.add_trace(go.Bar(
        y=[l.replace("Buy Jan ", "Buy '") for l in buy_labels],
        x=[sums[l]["yr1_salt"] for l in buy_labels], orientation="h",
        name="SALT (Capped)", marker_color=STEEL_BLUE,
        text=[
            f" <b>{fmt_k(sums[l]['yr1_itemized'])}</b> (Saves {fmt_currency(calc_tax_sav(l))}/yr)"
            if calc_tax_sav(l) > 0 else f" <b>{fmt_k(sums[l]['yr1_itemized'])}</b> ($0 tax benefit)"
            for l in buy_labels
        ],
        textposition="outside", textfont=dict(size=10, color=SLATE_DARK), cliponaxis=False,
        hovertemplate="<b>%{y} SALT</b>: $%{x:,.0f}<extra></extra>",
    ))
    fig_tax.add_vline(x=active_std_ded, line_dash="dash", line_color=SLATE_DARK, line_width=1.8)
    max_t = max(max(sums[l]["yr1_itemized"] for l in buy_labels), active_std_ded)
    style_figure(fig_tax, y_prefix="", x_prefix="$", height=325, right_margin=135, left_margin=10)
    fig_tax.update_layout(barmode="stack", bargap=0.32)
    fig_tax.update_xaxes(showgrid=True, gridcolor=SLATE_LIGHT, range=[0, max_t * 1.62])
    fig_tax.update_yaxes(showgrid=False, categoryorder="array", categoryarray=y_cats)

    sav29 = calc_tax_sav("Buy Jan 2029")
    tax_msg = (
        f"At {fmt_currency(active_std_ded)} standard deduction, Buy '29 itemized deductions ({fmt_currency(sums['Buy Jan 2029']['yr1_itemized'])}) save ~{fmt_currency(sav29)}/yr at the {p['marginal_tax_rate']*100:.0f}% marginal bracket."
        if sav29 > 0
        else f"Under the {fmt_currency(active_std_ded)} standard deduction, all three purchase plans fall below the threshold — itemizing provides $0 Year-1 tax savings."
    )
    tax_strip = insight_strip(tax_msg)

    app_df, be_map = compute_appreciation_table(p, sums, int(apprec_h))
    tbl_rows = []
    for _, r in app_df.iterrows():
        is_base = r["Growth"] == f"{p['home_price_growth']*100:.1f}%"
        tbl_rows.append(html.Tr([
            html.Td(html.Strong(f"{r['Growth']} (Model)") if is_base else r["Growth"]),
            html.Td(fmt_currency(r["Buy Jan 2027 vs Rent"], signed=True), className="text-end text-muted"),
            html.Td(fmt_currency(r["Buy Jan 2029 vs Rent"], signed=True), className="text-end", style={"color": PMS_342 if r["Buy Jan 2029 vs Rent"] >= 0 else FAIL_RED}),
            html.Td(fmt_currency(r["Buy Jan 2031 vs Rent"], signed=True), className="text-end", style={"color": PMS_342 if r["Buy Jan 2031 vs Rent"] >= 0 else FAIL_RED}),
        ], style={"backgroundColor": MINT_SOFT} if is_base else {}, className="fw-semibold" if is_base else ""))

    def fmt_pct(v):
        return f"{v*100:.2f}%/yr" if (v is not None and not np.isnan(v)) else "n/a"

    tbl_rows.append(html.Tr([
        html.Td(html.Strong(f"Break-Even Growth (After {p['selling_friction']*100:.0f}% Selling Cost)")),
        html.Td(fmt_pct(be_map["Buy Jan 2027"]["with_friction"]), className="text-end fw-bold text-muted"),
        html.Td(fmt_pct(be_map["Buy Jan 2029"]["with_friction"]), className="text-end fw-bold", style={"color": FOREST_DARK}),
        html.Td(fmt_pct(be_map["Buy Jan 2031"]["with_friction"]), className="text-end fw-bold", style={"color": FOREST_DARK}),
    ], style={"backgroundColor": "#DDECE6"}))
    tbl_rows.append(html.Tr([
        html.Td(html.Strong("Break-Even Growth (Gross / No Selling Cost)")),
        html.Td(fmt_pct(be_map["Buy Jan 2027"]["no_friction"]), className="text-end fw-semibold text-muted"),
        html.Td(fmt_pct(be_map["Buy Jan 2029"]["no_friction"]), className="text-end fw-semibold"),
        html.Td(fmt_pct(be_map["Buy Jan 2031"]["no_friction"]), className="text-end fw-semibold"),
    ], className="table-light"))

    apprec_tbl = dbc.Table([
        html.Thead(html.Tr([
            html.Th("Post-Purchase Growth"),
            html.Th("Buy Jan 2027 (Not Feasible)", className="text-end text-muted"),
            html.Th("Buy Jan 2029 vs. Rent", className="text-end"),
            html.Th("Buy Jan 2031 vs. Rent", className="text-end"),
        ]), className="table-light small"),
        html.Tbody(tbl_rows, className="small align-middle"),
    ], hover=True, responsive=True, className="mb-0")

    s_ref = sums["Buy Jan 2029"]
    is_roth = p["ret_contrib_type"].startswith("Roth")
    tax_lbl = "Roth" if is_roth else f"{p['ret_withdrawal_tax']*100:.0f}% withdrawal tax"
    liq_be_lbl = (
        f"Month {s_ref['purchase_month'] + s_ref['breakeven_months'] - 1}"
        if s_ref["breakeven_months"] is not None else "Not within 10 yrs"
    )
    gross_be_lbl = (
        month_num_to_label(s_ref["nw_crossover_month"], p["starting_year"])
        if s_ref["nw_crossover_month"] is not None else "Not within 10 yrs"
    )
    ret_card = html.Div([
        html.Div([html.Span("Year-5 Retirement Balance (Modeled)", className="text-muted"), html.Strong(fmt_currency(s_ref["ret_y5"]))], className="d-flex justify-content-between small mb-2"),
        html.Div([html.Span(f"After-Tax Equivalent ({tax_lbl})", className="text-muted"), html.Strong(fmt_currency(s_ref["ret_after_tax_y5"]), style={"color": PMS_342})], className="d-flex justify-content-between small mb-2"),
        html.Div([html.Span("Employer 401(k) Match (Yr 1)", className="text-muted"), html.Strong(f"{fmt_currency(s_ref['emp_match_m0'])}/mo ({fmt_currency(s_ref['emp_match_m0']*12)}/yr)")], className="d-flex justify-content-between small mb-3"),
        html.Hr(),
        html.Div("Buy Jan 2029 — Break-Even & Tax Summary", className="fw-bold small text-charcoal mb-2"),
        html.Div([html.Span("Yr-1 Itemized Tax Savings", className="text-muted"), html.Strong(fmt_currency(sav29))], className="d-flex justify-content-between small mb-2"),
        html.Div([
            html.Span("Included in Cash Flow?", className="text-muted"),
            status_pill("Included" if p["include_itemize_tax_saving"] else "Excluded", "context"),
        ], className="d-flex justify-content-between small mb-2 align-items-center"),
        html.Div([html.Span("After-Cost Break-Even (7% Friction)", className="text-muted"), html.Strong(liq_be_lbl, style={"color": FAIL_RED if liq_be_lbl == "Not within 10 yrs" else PMS_342})], className="d-flex justify-content-between small mb-2"),
        html.Div([html.Span("Gross Break-Even (No Sell Cost)", className="text-muted"), html.Strong(gross_be_lbl)], className="d-flex justify-content-between small"),
    ])

    return fig_10, xo_strip, fig_tax, tax_strip, apprec_tbl, ret_card


# ---------------------------------------------------------------------------
# Callbacks: Tab 5 (Live Actuals Tracker — Bonus Real-Life Tool)
# ---------------------------------------------------------------------------
@app.callback(
    Output("actuals-store", "data"),
    Input("actuals-grid", "cellValueChanged"),
    Input("btn-clear-actuals", "n_clicks"),
    State("actuals-store", "data"),
    prevent_initial_call=True,
)
def sync_actuals_store(cell_changes, _clear_clicks, store_data):
    if ctx.triggered_id == "btn-clear-actuals":
        return {}
    updated = dict(store_data or {})
    if not cell_changes:
        return updated
    events = cell_changes if isinstance(cell_changes, list) else [cell_changes]
    for ev in events:
        row = ev.get("data", {})
        m_key = str(row.get("month_num"))
        val = ev.get("value")
        if val is None or str(val).strip() == "":
            updated.pop(m_key, None)
        else:
            try:
                updated[m_key] = float(val)
            except (TypeError, ValueError):
                pass
    return updated


@app.callback(
    Output("actuals-kpi-row", "children"),
    Output("actuals-grid", "rowData"),
    Output("fig-actuals-track", "figure"),
    Output("actuals-insight", "children"),
    *PARAM_INPUTS,
    Input("actuals-store", "data"),
)
def update_actuals_tab(*args):
    (
        profile, scen_name, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, job_loss_m,
        include_tax, std_ded, marg_tax_pct, emp_match_pct, ret_type, bonus,
        actuals_data,
    ) = args

    p = build_active_params(
        profile, start_cash, take_home, nonhousing, rent, extra_sl,
        home_price, dp_rate, mort_rate_pct, prepaid_escrow, inspection, movein, hoa,
        reserve_method, job_stab, stay_yrs, sell_fric_pct, include_tax, std_ded,
        marg_tax_pct, emp_match_pct, ret_type, bonus,
    )
    scen = build_active_scenario(scen_name, job_loss_m)
    act = {int(k): float(v) for k, v in (actuals_data or {}).items()}

    df_plan, _ = simulate_plan(p, scen, purchase_month=0, actuals_cash=None)
    df_act, _ = simulate_plan(p, scen, purchase_month=0, actuals_cash=act)

    m_safe_plan, _ = find_earliest_safe_month(p, scen, actuals_cash=None)
    m_safe_act, _ = find_earliest_safe_month(p, scen, actuals_cash=act)

    plan_lbl = month_num_to_label(m_safe_plan, p["starting_year"]) if m_safe_plan else "Beyond 6 yrs"
    act_lbl = month_num_to_label(m_safe_act, p["starting_year"]) if m_safe_act else "Beyond 6 yrs"

    if m_safe_plan and m_safe_act:
        delta_m = m_safe_act - m_safe_plan
        if delta_m == 0:
            shift_badge, shift_var = "On Plan (0 mo)", "metric"
        elif delta_m < 0:
            shift_badge, shift_var = f"{pluralize(abs(delta_m), 'mo')} sooner", "pass"
        else:
            shift_badge, shift_var = f"{pluralize(delta_m, 'mo')} later", "fail"
    else:
        shift_badge, shift_var = "Check inputs", "fail"

    if act:
        latest_m = max(act.keys())
        planned_at_latest = float(df_plan.loc[df_plan["month_num"] == latest_m, "cash_end"].iloc[0])
        latest_var = act[latest_m] - planned_at_latest
        var_str = fmt_currency(latest_var, signed=True)
        var_style = "pass" if latest_var >= 0 else "fail"
        var_badge = "Pass" if latest_var >= 0 else "Fail"
        var_sub = f"As of {month_num_to_label(latest_m, p['starting_year'])}"
    else:
        var_str, var_style, var_badge, var_sub = "No actuals yet", "metric", "Waiting", "Edit tinted cells below"

    kpi_row = dbc.Row([
        dbc.Col(kpi_card(
            "Original Earliest Safe Month", plan_lbl,
            f"Month #{m_safe_plan}" if m_safe_plan else "Not reached",
            "Baseline Plan", "metric",
            "bi-calendar-event", "tip-act-orig",
            "Earliest month passing Cash-to-Close, active Reserve Rule, and DTI checks.",
        ), md=3, className="mb-2"),
        dbc.Col(kpi_card(
            "Updated Earliest Safe Month", act_lbl,
            f"Month #{m_safe_act}" if m_safe_act else "Not reached",
            shift_badge, shift_var,
            "bi-calendar-check-fill", "tip-act-upd",
            "Recalculated live from your entered actual month-end bank balances.",
        ), md=3, className="mb-2"),
        dbc.Col(kpi_card(
            "Actual Months Logged", f"{len(act)} / 36",
            "First 3 years tracked",
            "Live Sync" if act else "Using Plan",
            "metric",
            "bi-journal-check", "tip-act-cnt",
            "Unfilled months automatically project forward from your latest logged balance.",
        ), md=3, className="mb-2"),
        dbc.Col(kpi_card(
            "Latest Cash Variance", var_str,
            var_sub,
            var_badge, var_style,
            "bi-cash-stack", "tip-act-var",
            "Difference between your actual logged month-end balance and original planned savings.",
        ), md=3, className="mb-2"),
    ])

    grid_rows = []
    for m in range(1, 37):
        r_plan = df_plan.iloc[m - 1]
        pc = round(float(r_plan["cash_end"]), 2)
        ac = act.get(m, None)
        grid_rows.append({
            "month_num": m,
            "date_str": r_plan["date_str"],
            "planned_cash": pc,
            "actual_cash": ac,
            "variance": round(ac - pc, 2) if ac is not None else None,
        })

    d_p48 = df_plan.iloc[:48]
    d_a48 = df_act.iloc[:48]
    fig_act = go.Figure()
    fig_act.add_trace(go.Scatter(
        x=d_p48["date"], y=d_p48["cash_end"], mode="lines", name="Planned Cash Path",
        line=dict(color=SLATE_GRAY, width=2.2, dash="dash"),
        hovertemplate="<b>Planned</b><br>%{x|%b %Y}: $%{y:,.0f}<extra></extra>",
    ))
    fig_act.add_trace(go.Scatter(
        x=d_a48["date"], y=d_a48["cash_end"], mode="lines", name="Actual-Adjusted Path",
        line=dict(color=PMS_342, width=3),
        hovertemplate="<b>Actual-Adjusted</b><br>%{x|%b %Y}: $%{y:,.0f}<extra></extra>",
    ))
    if act:
        logged_df = d_a48[d_a48["month_num"].isin(act.keys())]
        fig_act.add_trace(go.Scatter(
            x=logged_df["date"], y=logged_df["cash_end"], mode="markers", name="Logged Actuals",
            marker=dict(color=WHITE, size=9, line=dict(color=PMS_342, width=2.5)),
            hovertemplate="<b>Logged Actual</b><br>%{x|%b %Y}: $%{y:,.0f}<extra></extra>",
        ))
    if m_safe_act and m_safe_act <= 48:
        safe_dt = df_act.iloc[m_safe_act - 1]["date"].strftime("%Y-%m-%d")
        fig_act.add_vline(x=safe_dt, line_dash="dot", line_color=FOREST_DARK, line_width=2)
        fig_act.add_annotation(
            x=safe_dt, y=0.88, yref="paper", xanchor="left", xshift=8,
            text=f"<b>Earliest Safe:<br>{act_lbl}</b>",
            showarrow=False, font=dict(color=FOREST_DARK, size=10.5),
            bgcolor=MINT_SOFT, bordercolor=PMS_342, borderwidth=1, borderpad=4,
        )
    style_figure(fig_act, height=350, top_margin=56)
    fig_act.update_layout(hovermode="x unified")

    act_msg = (
        f"Enter a real month-end bank balance on the left to test how saving faster or slower shifts your {plan_lbl} earliest safe closing date."
        if not act
        else f"Based on your {pluralize(len(act), 'logged balance')}, your earliest safe closing month is now {act_lbl} ({shift_badge} vs. baseline {plan_lbl})."
    )
    return kpi_row, grid_rows, fig_act, insight_strip(act_msg)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
register_location_callbacks(app, PARAM_INPUTS, build_active_params, build_active_scenario)


if __name__ == "__main__":
    app.run(debug=True, port=8050)