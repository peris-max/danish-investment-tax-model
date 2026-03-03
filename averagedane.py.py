#!/usr/bin/env python
# coding: utf-8

# In[2]:


"""
Danish Investment Model (Average Dane) — Danish taxation + Option A (optimal gradual realisation)
PLUS:
  ✅ Sensitivity analysis grid (return 4–8%, vol 10–20%, investable_fraction 10–40%)
  ✅ Monte Carlo can use either Normal returns OR historical bootstrapping (monthly data)
  ✅ Share-income threshold year auto-load (defaults to 2026 -> 79,400 DKK)

IMPORTANT (your error):
- If you run this *as a normal .py from terminal*, it's fine.
- If you ever run it via Jupyter/IPython, it will pass extra args (-f ...).
  To be robust everywhere, this script uses parse_known_args() to ignore unknown args.

Run examples
------------
python investment_model_dk_tax_optimal.py
python investment_model_dk_tax_optimal.py --plots
python investment_model_dk_tax_optimal.py --run-grid
python investment_model_dk_tax_optimal.py --tax-mode ask --years 20
python investment_model_dk_tax_optimal.py --mc bootstrap --hist-csv historical_monthly_returns.csv

Historical CSV format
---------------------
Must contain:
  - date        : parseable date
  - eq_return   : monthly total return (decimal, e.g. 0.02)
  - bond_return : monthly total return (decimal)
Optional:
  - inflation   : monthly inflation (decimal, e.g. 0.0015)
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1) Denmark benchmarks (DKK) — used to create a “typical” scenario
# ============================================================
@dataclass(frozen=True)
class DanishBenchmarks:
    avg_monthly_wage_gross_incl_pension: float = 51_675.0
    avg_net_wealth_adult: float = 2_178_000.0


# ============================================================
# 2) Model inputs — scenario knobs
# ============================================================
@dataclass
class InvestmentInputs:
    initial_investment: float
    monthly_contribution: float
    years: int

    expected_return_annual: float = 0.07
    annual_volatility: float = 0.15
    annual_fee: float = 0.005
    inflation_annual: float = 0.02


@dataclass(frozen=True)
class TaxPolicy:
    """
    mode:
      - "ask"
      - "pal"
      - "standard_share_lager"
      - "standard_realisation"

    share tax (aktieindkomst):
      - low bracket: 27%
      - high bracket: 42%
      - threshold set per year (you choose year -> we load threshold)

    standard_realisation:
      - dividends taxed yearly (approx)
      - capital gain taxed at end; Option A can spread gain using low threshold yearly
    """
    mode: str = "standard_realisation"

    share_low_rate: float = 0.27
    share_high_rate: float = 0.42
    share_threshold: float = 79_400.0  # default 2026 (set via threshold-year)

    ask_rate: float = 0.17
    pal_rate: float = 0.153

    dividend_yield_annual: float = 0.02
    optimal_gradual_realisation: bool = True


# ============================================================
# 3) Utilities
# ============================================================
def annual_to_monthly_rate(r_annual: float) -> float:
    """Convert an annual compounded rate to a monthly compounded rate."""
    return (1.0 + r_annual) ** (1.0 / 12.0) - 1.0


def format_dkk(x: float) -> str:
    return f"{x:,.0f} DKK"


def get_share_threshold_for_year(year: int) -> float:
    """
    Aktieindkomst low-rate threshold lookup.
    Extend as needed.
    Default per your requirement: 2026 -> 79,400 DKK
    """
    thresholds = {
        2026: 79_400.0,
        # Add more years here if you want:
        # 2025: 67_500.0,
    }
    if year not in thresholds:
        raise ValueError(
            f"No configured share threshold for year={year}. "
            f"Add it in get_share_threshold_for_year()."
        )
    return thresholds[year]


# ============================================================
# 4) Build “Average Dane” preset
# ============================================================
def build_average_dane_inputs(
    years: int = 20,
    savings_rate_of_gross: float = 0.10,
    investable_fraction_of_net_wealth: float = 0.25,
    expected_return_annual: float = 0.07,
    annual_volatility: float = 0.15,
    annual_fee: float = 0.005,
    inflation_annual: float = 0.02,
) -> InvestmentInputs:
    b = DanishBenchmarks()
    initial_investment = b.avg_net_wealth_adult * investable_fraction_of_net_wealth
    monthly_contribution = b.avg_monthly_wage_gross_incl_pension * savings_rate_of_gross

    return InvestmentInputs(
        initial_investment=float(initial_investment),
        monthly_contribution=float(monthly_contribution),
        years=int(years),
        expected_return_annual=float(expected_return_annual),
        annual_volatility=float(annual_volatility),
        annual_fee=float(annual_fee),
        inflation_annual=float(inflation_annual),
    )


# ============================================================
# 5) Tax helpers
# ============================================================
def tax_share_income_progressive(share_income: float, policy: TaxPolicy) -> float:
    """Tax aktieindkomst progressively (27% up to threshold, 42% above)."""
    if share_income <= 0:
        return 0.0
    low_part = min(share_income, policy.share_threshold)
    high_part = max(0.0, share_income - low_part)
    return low_part * policy.share_low_rate + high_part * policy.share_high_rate


def tax_lager_return(
    year_start_value: float,
    year_end_value: float,
    year_contrib: float,
    loss_carryforward: float,
    rate: float,
) -> tuple[float, float]:
    """
    Lager tax:
      taxable_return = year_end - (year_start + deposits)
    Losses carry forward (negative), offset future gains.
    """
    taxable = year_end_value - (year_start_value + year_contrib)
    taxable_after_loss = taxable + loss_carryforward

    if taxable_after_loss <= 0:
        return 0.0, taxable_after_loss

    return taxable_after_loss * rate, 0.0


def tax_gradual_realisation_optimal(
    gain: float,
    yearly_threshold: float,
    low_rate: float,
) -> tuple[float, int]:
    """
    Option A:
      Realise up to threshold gain per year, all taxed at low_rate (best-case).
    Returns total_tax, years_needed.
    """
    if gain <= 0:
        return 0.0, 0

    remaining = gain
    years = 0
    total_tax = 0.0
    while remaining > 0:
        realised = min(remaining, yearly_threshold)
        total_tax += realised * low_rate
        remaining -= realised
        years += 1
    return total_tax, years


# ============================================================
# 6) Deterministic simulation (monthly) with tax
# ============================================================
def simulate_deterministic(inputs: InvestmentInputs, tax: TaxPolicy) -> tuple[pd.DataFrame, dict]:
    """
    Returns:
      df: monthly balances (nominal + real)
      info: extra info (Option A details, dividend tax totals, etc.)
    """
    n_months = inputs.years * 12

    total_m = annual_to_monthly_rate(inputs.expected_return_annual)
    fee_m = annual_to_monthly_rate(inputs.annual_fee)
    infl_m = annual_to_monthly_rate(inputs.inflation_annual)

    # For standard_realisation: split total return into dividends + price
    div_m = annual_to_monthly_rate(tax.dividend_yield_annual)
    price_m = total_m - div_m  # simple split (educational)

    balance = float(inputs.initial_investment)
    inflation_index = 1.0

    # Yearly bookkeeping
    loss_carry = 0.0
    year_start_value = balance
    year_contrib = 0.0

    # Cost basis for realisation
    cost_basis = float(inputs.initial_investment)

    dividends_tax_paid_total = 0.0
    rows: list[dict] = []
    info: dict = {}

    for month in range(1, n_months + 1):
        # Contribution
        balance += inputs.monthly_contribution
        year_contrib += inputs.monthly_contribution
        cost_basis += inputs.monthly_contribution

        # Market
        if tax.mode == "standard_realisation":
            dividends = balance * div_m
            balance += dividends
            balance *= (1.0 + price_m)
        else:
            balance *= (1.0 + total_m)

        # Fees + inflation
        balance *= (1.0 - fee_m)
        inflation_index *= (1.0 + infl_m)

        # Year-end tax event
        if month % 12 == 0:
            year_end_value = balance

            if tax.mode == "ask":
                tax_due, loss_carry = tax_lager_return(
                    year_start_value, year_end_value, year_contrib, loss_carry, tax.ask_rate
                )
                balance -= tax_due

            elif tax.mode == "pal":
                tax_due, loss_carry = tax_lager_return(
                    year_start_value, year_end_value, year_contrib, loss_carry, tax.pal_rate
                )
                balance -= tax_due

            elif tax.mode == "standard_share_lager":
                taxable = year_end_value - (year_start_value + year_contrib)
                taxable_after_loss = taxable + loss_carry
                if taxable_after_loss <= 0:
                    tax_due = 0.0
                    loss_carry = taxable_after_loss
                else:
                    tax_due = tax_share_income_progressive(taxable_after_loss, tax)
                    loss_carry = 0.0
                balance -= tax_due

            elif tax.mode == "standard_realisation":
                # Approx dividends taxed yearly using avg balance * annual dividend yield
                avg_balance_year = 0.5 * (year_start_value + year_end_value)
                dividends_year = avg_balance_year * tax.dividend_yield_annual
                tax_due = tax_share_income_progressive(dividends_year, tax)
                dividends_tax_paid_total += tax_due
                balance -= tax_due

            else:
                raise ValueError(f"Unknown tax.mode: {tax.mode}")

            # Reset yearly trackers
            year_start_value = balance
            year_contrib = 0.0

        rows.append(
            {
                "month": month,
                "year": month / 12.0,
                "balance_nominal": balance,
                "balance_real": balance / inflation_index,
            }
        )

    # End-of-horizon sale tax for standard_realisation
    if tax.mode == "standard_realisation":
        gain = max(0.0, balance - cost_basis)

        if tax.optimal_gradual_realisation:
            cap_tax, years_needed = tax_gradual_realisation_optimal(
                gain=gain,
                yearly_threshold=tax.share_threshold,
                low_rate=tax.share_low_rate,
            )
            info["capital_gain_tax_strategy"] = "optimal_gradual_realisation (Option A)"
            info["capital_gain_years_needed"] = years_needed
        else:
            cap_tax = tax_share_income_progressive(gain, tax)
            info["capital_gain_tax_strategy"] = "sell_all_at_once"
            info["capital_gain_years_needed"] = 1

        info["capital_gain_total"] = gain
        info["capital_gain_tax_paid"] = cap_tax
        info["capital_gain_effective_tax_rate"] = (cap_tax / gain) if gain > 0 else 0.0
        info["dividend_tax_paid_total_approx"] = dividends_tax_paid_total

        # Apply end tax and update last row
        balance_after_sale_tax = balance - cap_tax
        rows[-1]["balance_nominal"] = balance_after_sale_tax
        rows[-1]["balance_real"] = balance_after_sale_tax / inflation_index

    return pd.DataFrame(rows), info


# ============================================================
# 7) Historical bootstrapping helpers
# ============================================================
def load_historical_monthly_series(csv_path: str) -> pd.DataFrame:
    """
    CSV columns:
      - date (required)
      - eq_return (required)
      - bond_return (required)
      - inflation (optional)
    Returns sorted DataFrame by date.
    """
    df = pd.read_csv(csv_path)
    if "date" not in df.columns:
        raise ValueError("CSV must have a 'date' column.")
    for col in ("eq_return", "bond_return"):
        if col not in df.columns:
            raise ValueError(f"CSV missing required column: {col}")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def bootstrap_monthly_returns(
    hist: pd.DataFrame,
    n_sims: int,
    n_months: int,
    equity_weight: float = 0.70,
    seed: int = 1,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """
    IID bootstrap: sample months with replacement.
    Returns:
      portfolio_returns: (n_sims, n_months)
      inflation_returns: (n_sims, n_months) or None
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(hist), size=(n_sims, n_months))

    eq = hist["eq_return"].to_numpy()[idx]
    bond = hist["bond_return"].to_numpy()[idx]
    port = equity_weight * eq + (1.0 - equity_weight) * bond

    infl = None
    if "inflation" in hist.columns:
        infl = hist["inflation"].to_numpy()[idx]

    return port, infl


# ============================================================
# 8) Monte Carlo simulation with tax (Normal or Bootstrapped)
# ============================================================
def simulate_monte_carlo(
    inputs: InvestmentInputs,
    tax: TaxPolicy,
    n_sims: int = 3000,
    seed: int = 1,
    returns_override: Optional[np.ndarray] = None,
    inflation_override: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    If returns_override is provided:
      - it must be shape (n_sims, n_months) and used as monthly total returns.

    If inflation_override is provided:
      - it must be shape (n_sims, n_months) and used as monthly inflation.
    """
    rng = np.random.default_rng(seed)
    n_months = inputs.years * 12

    total_m = annual_to_monthly_rate(inputs.expected_return_annual)
    fee_m = annual_to_monthly_rate(inputs.annual_fee)
    infl_m = annual_to_monthly_rate(inputs.inflation_annual)
    div_m = annual_to_monthly_rate(tax.dividend_yield_annual)

    # returns matrix
    if returns_override is not None:
        if returns_override.shape != (n_sims, n_months):
            raise ValueError(f"returns_override must be shape {(n_sims, n_months)}")
        rand_returns = returns_override
    else:
        sigma_m = inputs.annual_volatility / np.sqrt(12.0)
        rand_returns = rng.normal(loc=total_m, scale=sigma_m, size=(n_sims, n_months))

    # inflation matrix
    if inflation_override is not None and inflation_override.shape != (n_sims, n_months):
        raise ValueError(f"inflation_override must be shape {(n_sims, n_months)}")

    ending_nominal = np.empty(n_sims, dtype=float)
    ending_real = np.empty(n_sims, dtype=float)

    for s in range(n_sims):
        balance = float(inputs.initial_investment)
        inflation_index = 1.0

        # yearly bookkeeping
        loss_carry = 0.0
        year_start_value = balance
        year_contrib = 0.0

        # cost basis for realisation
        cost_basis = float(inputs.initial_investment)

        for m in range(1, n_months + 1):
            r_total = float(rand_returns[s, m - 1])

            # contribution
            balance += inputs.monthly_contribution
            year_contrib += inputs.monthly_contribution
            cost_basis += inputs.monthly_contribution

            # apply returns
            if tax.mode == "standard_realisation":
                dividends = balance * div_m
                balance += dividends
                price_r = r_total - div_m
                balance *= (1.0 + price_r)
            else:
                balance *= (1.0 + r_total)

            # fees
            balance *= (1.0 - fee_m)

            # inflation
            if inflation_override is not None:
                inflation_index *= (1.0 + float(inflation_override[s, m - 1]))
            else:
                inflation_index *= (1.0 + infl_m)

            # year-end tax
            if m % 12 == 0:
                year_end_value = balance

                if tax.mode == "ask":
                    tax_due, loss_carry = tax_lager_return(
                        year_start_value, year_end_value, year_contrib, loss_carry, tax.ask_rate
                    )
                    balance -= tax_due

                elif tax.mode == "pal":
                    tax_due, loss_carry = tax_lager_return(
                        year_start_value, year_end_value, year_contrib, loss_carry, tax.pal_rate
                    )
                    balance -= tax_due

                elif tax.mode == "standard_share_lager":
                    taxable = year_end_value - (year_start_value + year_contrib)
                    taxable_after_loss = taxable + loss_carry
                    if taxable_after_loss <= 0:
                        tax_due = 0.0
                        loss_carry = taxable_after_loss
                    else:
                        tax_due = tax_share_income_progressive(taxable_after_loss, tax)
                        loss_carry = 0.0
                    balance -= tax_due

                elif tax.mode == "standard_realisation":
                    avg_balance_year = 0.5 * (year_start_value + year_end_value)
                    dividends_year = avg_balance_year * tax.dividend_yield_annual
                    tax_due = tax_share_income_progressive(dividends_year, tax)
                    balance -= tax_due

                else:
                    raise ValueError(f"Unknown tax.mode: {tax.mode}")

                year_start_value = balance
                year_contrib = 0.0

        # end sale tax for standard_realisation
        if tax.mode == "standard_realisation":
            gain = max(0.0, balance - cost_basis)
            if tax.optimal_gradual_realisation:
                cap_tax, _ = tax_gradual_realisation_optimal(
                    gain=gain,
                    yearly_threshold=tax.share_threshold,
                    low_rate=tax.share_low_rate,
                )
            else:
                cap_tax = tax_share_income_progressive(gain, tax)

            balance -= cap_tax

        ending_nominal[s] = balance
        ending_real[s] = balance / inflation_index

    return pd.DataFrame({"ending_nominal": ending_nominal, "ending_real": ending_real})


def summarize_endings(mc: pd.DataFrame) -> pd.DataFrame:
    def stats(x: np.ndarray) -> dict:
        return {
            "p10": float(np.percentile(x, 10)),
            "p50 (median)": float(np.percentile(x, 50)),
            "p90": float(np.percentile(x, 90)),
            "mean": float(np.mean(x)),
        }

    return pd.DataFrame(
        {
            "nominal": stats(mc["ending_nominal"].to_numpy()),
            "real (today's money)": stats(mc["ending_real"].to_numpy()),
        }
    )


# ============================================================
# 9) Sensitivity grid
# ============================================================
def run_sensitivity_grid(
    years: int,
    savings_rate_of_gross: float,
    expected_returns: list[float],
    volatilities: list[float],
    investable_fractions: list[float],
    tax: TaxPolicy,
    annual_fee: float,
    inflation_annual: float,
    mc_sims: int = 0,
    mc_seed: int = 1,
) -> pd.DataFrame:
    rows: list[dict] = []

    for frac in investable_fractions:
        for r in expected_returns:
            for vol in volatilities:
                inputs = build_average_dane_inputs(
                    years=years,
                    savings_rate_of_gross=savings_rate_of_gross,
                    investable_fraction_of_net_wealth=frac,
                    expected_return_annual=r,
                    annual_volatility=vol,
                    annual_fee=annual_fee,
                    inflation_annual=inflation_annual,
                )

                det, info = simulate_deterministic(inputs, tax)
                end_nom = float(det["balance_nominal"].iloc[-1])
                end_real = float(det["balance_real"].iloc[-1])

                row = {
                    "investable_fraction": frac,
                    "return_annual": r,
                    "vol_annual": vol,
                    "end_nominal_det": end_nom,
                    "end_real_det": end_real,
                }

                if tax.mode == "standard_realisation":
                    row["cap_gain_years_needed"] = int(info.get("capital_gain_years_needed", 0))
                    row["cap_gain_tax_paid"] = float(info.get("capital_gain_tax_paid", 0.0))

                if mc_sims and mc_sims > 0:
                    mc = simulate_monte_carlo(inputs, tax, n_sims=mc_sims, seed=mc_seed)
                    row.update(
                        {
                            "end_nominal_mc_p10": float(np.percentile(mc["ending_nominal"], 10)),
                            "end_nominal_mc_p50": float(np.percentile(mc["ending_nominal"], 50)),
                            "end_nominal_mc_p90": float(np.percentile(mc["ending_nominal"], 90)),
                            "end_real_mc_p10": float(np.percentile(mc["ending_real"], 10)),
                            "end_real_mc_p50": float(np.percentile(mc["ending_real"], 50)),
                            "end_real_mc_p90": float(np.percentile(mc["ending_real"], 90)),
                        }
                    )

                rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values(["investable_fraction", "return_annual", "vol_annual"])
        .reset_index(drop=True)
    )


def print_sensitivity_report(df: pd.DataFrame) -> None:
    print("\n=== Sensitivity grid (deterministic, after tax) ===")
    print(f"Rows: {len(df)}")

    grouped = (
        df.groupby("investable_fraction")[["end_nominal_det", "end_real_det"]]
        .agg(["min", "median", "max"])
    )
    print(grouped.map(lambda v: f"{v:,.0f} DKK"))

    print("\n--- Worst 5 (end_nominal_det) ---")
    worst = df.nsmallest(5, "end_nominal_det")[
        ["investable_fraction", "return_annual", "vol_annual", "end_nominal_det", "end_real_det"]
    ].copy()
    worst["end_nominal_det"] = worst["end_nominal_det"].map(lambda v: f"{v:,.0f} DKK")
    worst["end_real_det"] = worst["end_real_det"].map(lambda v: f"{v:,.0f} DKK")
    print(worst.to_string(index=False))

    print("\n--- Best 5 (end_nominal_det) ---")
    best = df.nlargest(5, "end_nominal_det")[
        ["investable_fraction", "return_annual", "vol_annual", "end_nominal_det", "end_real_det"]
    ].copy()
    best["end_nominal_det"] = best["end_nominal_det"].map(lambda v: f"{v:,.0f} DKK")
    best["end_real_det"] = best["end_real_det"].map(lambda v: f"{v:,.0f} DKK")
    print(best.to_string(index=False))


# ============================================================
# 10) Plots
# ============================================================
def plot_deterministic(df: pd.DataFrame, title_suffix: str) -> None:
    plt.figure()
    plt.plot(df["year"], df["balance_nominal"])
    plt.title(f"Deterministic Growth (Nominal) — {title_suffix}")
    plt.xlabel("Years")
    plt.ylabel("Portfolio value (DKK)")
    plt.tight_layout()
    plt.show()

    plt.figure()
    plt.plot(df["year"], df["balance_real"])
    plt.title(f"Deterministic Growth (Real) — {title_suffix}")
    plt.xlabel("Years")
    plt.ylabel("Portfolio value (today's money, DKK)")
    plt.tight_layout()
    plt.show()


def plot_monte_carlo(mc: pd.DataFrame, title_suffix: str) -> None:
    plt.figure()
    plt.hist(mc["ending_nominal"], bins=40)
    plt.title(f"MC Ending Values (Nominal) — {title_suffix}")
    plt.xlabel("Ending value (DKK)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

    plt.figure()
    plt.hist(mc["ending_real"], bins=40)
    plt.title(f"MC Ending Values (Real) — {title_suffix}")
    plt.xlabel("Ending value (today's money, DKK)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


# ============================================================
# 11) CLI + main
# ============================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Danish investment model with tax + Option A + sensitivity grid + bootstrapping"
    )

    # scenario
    p.add_argument("--years", type=int, default=20)
    p.add_argument("--savings-rate", type=float, default=0.10)
    p.add_argument("--investable-fraction", type=float, default=0.25)

    # market
    p.add_argument("--return", dest="exp_return", type=float, default=0.07)
    p.add_argument("--vol", dest="vol", type=float, default=0.15)
    p.add_argument("--fee", dest="fee", type=float, default=0.005)
    p.add_argument("--inflation", dest="inflation", type=float, default=0.02)

    # tax
    p.add_argument(
        "--tax-mode",
        type=str,
        default="standard_realisation",
        choices=["ask", "pal", "standard_share_lager", "standard_realisation"],
    )
    p.add_argument("--threshold-year", type=int, default=2026)
    p.add_argument("--div-yield", type=float, default=0.02)
    p.add_argument("--no-optimal", action="store_true")

    # Monte Carlo
    p.add_argument("--mc-sims", type=int, default=3000)
    p.add_argument("--mc-seed", type=int, default=1)
    p.add_argument("--mc", type=str, default="normal", choices=["normal", "bootstrap"])
    p.add_argument("--hist-csv", type=str, default=None)
    p.add_argument("--eq-weight", type=float, default=0.70)

    # extras
    p.add_argument("--plots", action="store_true")
    p.add_argument("--run-grid", action="store_true")
    p.add_argument("--grid-mc-sims", type=int, default=0)

    # IMPORTANT: ignore unknown args (safe even if you run in weird environments)
    args, _unknown = p.parse_known_args()
    return args


def main() -> None:
    args = parse_args()

    tax = TaxPolicy(
        mode=args.tax_mode,
        share_threshold=get_share_threshold_for_year(args.threshold_year),
        dividend_yield_annual=args.div_yield,
        optimal_gradual_realisation=(not args.no_optimal),
    )

    inputs = build_average_dane_inputs(
        years=args.years,
        savings_rate_of_gross=args.savings_rate,
        investable_fraction_of_net_wealth=args.investable_fraction,
        expected_return_annual=args.exp_return,
        annual_volatility=args.vol,
        annual_fee=args.fee,
        inflation_annual=args.inflation,
    )

    print("\n=== Average Dane model (DKK) with Danish tax ===")
    print(f"Tax mode:                    {tax.mode}")
    if tax.mode == "standard_realisation":
        print(
            f"Capital-gain strategy:       "
            f"{'Option A (optimal gradual)' if tax.optimal_gradual_realisation else 'sell all at once'}"
        )
        print(f"Dividend yield (assumed):    {tax.dividend_yield_annual:.2%} / year")
    print(f"Threshold year:              {args.threshold_year}")
    print(f"Share threshold (low rate):  {format_dkk(tax.share_threshold)} / year")
    print(f"Share low/high rates:        {tax.share_low_rate:.0%} / {tax.share_high_rate:.0%}")
    print(f"Time horizon:                {inputs.years} years")
    print(f"Starting investment:         {format_dkk(inputs.initial_investment)}")
    print(f"Monthly contribution:        {format_dkk(inputs.monthly_contribution)}")
    print(f"Expected return:             {inputs.expected_return_annual:.2%} / year")
    print(f"Volatility (MC only):        {inputs.annual_volatility:.2%} / year")
    print(f"Annual fee:                  {inputs.annual_fee:.2%}")
    print(f"Inflation:                   {inputs.inflation_annual:.2%}")

    # ---- Deterministic ----
    det, info = simulate_deterministic(inputs, tax)
    end_nom = float(det["balance_nominal"].iloc[-1])
    end_real = float(det["balance_real"].iloc[-1])

    print("\n--- Deterministic (after tax) ---")
    print(f"End (nominal):               {format_dkk(end_nom)}")
    print(f"End (real):                  {format_dkk(end_real)}  (in today's money)")

    if tax.mode == "standard_realisation":
        print("\n--- Capital-gain tax details (end-of-horizon) ---")
        print(f"Total capital gain:          {format_dkk(info.get('capital_gain_total', 0.0))}")
        print(f"Capital-gain tax strategy:   {info.get('capital_gain_tax_strategy', '')}")
        print(f"Capital-gain tax paid:       {format_dkk(info.get('capital_gain_tax_paid', 0.0))}")
        print(f"Years needed (low bracket):  {info.get('capital_gain_years_needed', 0)}")
        print(f"Effective tax rate on gain:  {info.get('capital_gain_effective_tax_rate', 0.0):.2%}")
        print(f"Dividend tax paid (approx):  {format_dkk(info.get('dividend_tax_paid_total_approx', 0.0))}")

    # ---- Monte Carlo ----
    if args.mc_sims > 0:
        if args.mc == "bootstrap":
            if not args.hist_csv:
                raise ValueError("--hist-csv is required when --mc bootstrap")
            hist = load_historical_monthly_series(args.hist_csv)
            port_r, infl_r = bootstrap_monthly_returns(
                hist=hist,
                n_sims=args.mc_sims,
                n_months=inputs.years * 12,
                equity_weight=args.eq_weight,
                seed=args.mc_seed,
            )
            mc = simulate_monte_carlo(
                inputs, tax,
                n_sims=args.mc_sims,
                seed=args.mc_seed,
                returns_override=port_r,
                inflation_override=infl_r,
            )
        else:
            mc = simulate_monte_carlo(inputs, tax, n_sims=args.mc_sims, seed=args.mc_seed)

        summary = summarize_endings(mc)
        print("\n--- Monte Carlo summary (after tax) ---")
        print(summary.map(lambda v: f"{v:,.0f} DKK"))

        if args.plots:
            plot_monte_carlo(mc, title_suffix=f"tax={tax.mode}, mc={args.mc}")

    if args.plots:
        plot_deterministic(det, title_suffix=f"tax={tax.mode}")

    # ---- Sensitivity grid ----
    if args.run_grid:
        expected_returns = [0.04, 0.05, 0.06, 0.07, 0.08]
        volatilities = [0.10, 0.15, 0.20]
        investable_fractions = [0.10, 0.20, 0.30, 0.40]

        grid = run_sensitivity_grid(
            years=args.years,
            savings_rate_of_gross=args.savings_rate,
            expected_returns=expected_returns,
            volatilities=volatilities,
            investable_fractions=investable_fractions,
            tax=tax,
            annual_fee=args.fee,
            inflation_annual=args.inflation,
            mc_sims=args.grid_mc_sims,
            mc_seed=args.mc_seed,
        )
        print_sensitivity_report(grid)
        # grid.to_csv("sensitivity_grid.csv", index=False)  # optional


if __name__ == "__main__":
    main()

