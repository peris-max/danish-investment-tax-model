# Danish-investment-tax-model

A Python-based financial model that simulates long-term investing for an “Average Dane”, incorporating Danish taxation, inflation, fees, and market uncertainty.

This project is educational and designed to explore how tax structure and investment strategy affect long-term wealth outcomes.
# What this model does? 
The model simulates: 
1) Portfolio growth with monthly contributions
2) Inflation-adjusted resutls
3) Monte Carlo market uncertainty
4) Danish taxation regimes such as ASK (17% lager), PAL (15.3), Standard share taxation (27% / 42%) and the optimal gradual capital gains withdrawal strategy.

Simply it answers: What could happen if an average Dane invests consistently for 20 years under realistic Danish tax rules?

# Data 
Baseline scenario uses official Danish statistics: 
Average monthly wage: DKK 51.675
Average net wealth: DKK 2.178.000
Share income tax brackets: 27% /42% 
Sources: Danmark Statistik, SKAT

# How it works 
Baseline assumptions: 
25% of average net wealth invested

10% of average monthly wage saved

20-year horizon

7% expected return

15% volatility

2% inflation

0.5% annual fees

(All parameters are adjustable.)

Two simulation engines
- Deterministic -> Market deliver the expected return every month.
- Monte Carlo -> Thousands of random market paths generate a distribution of possible outcome.
p10 (conservative scenario)

p50 (median outcome)

p90 (strong scenario)

# Tax modeling 
The model demonstrates how Danish tax structure impacts compounding:
Dividends taxed yearly (realisation model), Capital gains taxed on sale
Optional “optimal gradual realisation” strategy to avoid the 42% bracket by spreading gains across years.
This shows the material impact of tax efficiency.

# Key Findings
-Long-term compounding is powerful.

-Taxes significantly reduce final wealth.

-Selling everything at once is often tax inefficient.

-Gradual capital gain realisation reduces effective tax rates.

-Inflation meaningfully reduces real purchasing power.

-Outcomes are probabilistic, not guaranteed.

This project is for educational purposes only.
It is not financial or tax advice.

Results depend heavily on assumptions such as return, volatility, inflation, and tax thresholds.
