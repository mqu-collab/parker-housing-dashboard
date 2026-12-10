# Parker Household Housing & Wealth Planner

Interactive Plotly Dash web application evaluating whether the Parker household should purchase a home in **January 2027**, **January 2029**, or **January 2031**, or **continue renting through December 2031**, under both the **Base Case** and **Less Favorable** economic scenarios.

## Dashboard Structure
- **Tab 1 — Assignment Verdict & Comparison:** Direct answers to the case framework, $18,000 liquidity reserve stress test, Base vs. Less Favorable Dec 2031 comparison table, and 10-year holding-horizon extension.
- **Tab 2 — Readiness Scorecard & Day-1 Cash:** Evaluates any of 72 target purchase months across Cash-to-Close, Cash Reserve, Lender DTI (28%/36%), and Holding Horizon.
- **Tab 3 — Budget Optimizer & Emergency Fund:** Computes maximum safe home prices across 5 rules, 5%–9% mortgage rate sensitivity, and a 1–12 month essential spending coverage ladder.
- **Tab 4 — Taxes, Retirement & 10-Yr View:** IRS 2026 Married Filing Jointly vs. Single standard deduction check ($40,400 SALT cap), pre-tax vs. after-tax retirement view, and appreciation break-even table.
- **Tab 5 — Actuals Tracker (Bonus Tool):** Editable monthly check-in grid that recalculates the earliest safe purchase month from real bank balances.
- **Tab 6 — US Location & Market Explorer:** 51-jurisdiction US heatmap and feasibility model integrating Tax Foundation 2026 rates, Zillow ZHVI/ZORI benchmarks, NerdWallet 2026 insurance, live FRED 30-year mortgage rates, and Fannie Mae / MBA forecasts.

## Run Locally
```bash
pip install -r requirements.txt
python app.py
