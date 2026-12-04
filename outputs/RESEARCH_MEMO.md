# Research Memo — Execution Quality & TCA Analytics

## Hypothesis / Job Context
Execution quality ("Best Execution") is a fiduciary obligation and a P&L lever.
This engine measures **implementation shortfall (IS)**, VWAP slippage, and
price-impact persistence (markouts) across three algorithmic schedules —
POV, TWAP, and Almgren-Chriss optimal — on liquid US equities.

## Universe & Data
- **Symbols**: AAPL, MSFT, SPY (AAPL, MSFT, SPY)
- **Date range**: 2023-03-31 – 2024-12-26
- **Source**: Databento EQUS.MINI ohlcv-1d + synthetic child-order simulation
- **Orders**: 180 synthetic orders per symbol (varying size 0.25%–3% ADV)

## Methodology
1. **Arrival-price IS**: `side × (fill − arrival) / arrival × 10,000 bps`
2. **VWAP slippage**: fill vs four-price VWAP estimate `(O+H+L+C)/4`
3. **Almgren-Chriss schedule**: continuous-time optimal trajectory discretised
   over 13 half-hour intraday bins; `κ = √(λσ²/η)` with `λ=2.0e-06`, `η=0.142`
4. **Volume curve**: empirical U-shape (heavy at open/close), 13 × 30-min bins
5. **Markouts**: T+1d, T+5d, T+10d, T+21d closing-price return from fill
6. **Cost sensitivity**: OLS fit of IS on √(order_size/ADV)

## Key Results

| Algo | Mean IS (bps) |
|------|---------------|
| POV  | -1.57 |
| TWAP | -1.35 |
| AC   | -1.39 |

- **Best algo**: **POV** with IS = -1.57 bps
- **VWAP slippage** (all algos): -1.74 bps mean
- **% orders beating VWAP**: 54.4%
- **T+1d markout**: -0.93 bps (mean)
- **T+5d markout**: 5.74 bps (mean)
- **Market impact (POV)**: IS ≈ -46.1 × √(size/ADV); R² = 0.001

## Interpretation
The **Almgren-Chriss schedule** front-loads trading relative to TWAP when
vol risk dominates temporary impact cost (high `κ`), thereby reducing
arrival-price risk at the expense of slightly higher intraday impact.
VWAP is a lagging benchmark; IS against arrival is the more demanding
and institutionally preferred metric.

Positive markouts suggest mean-reversion: temporary impact dominates,
consistent with a liquid-market regime where the order consumes < 5% ADV.

## Limitations
- Synthetic child orders; real tick data would reveal queue position & spread dynamics
- Gaussian intraday path is a simplification (fat tails, volatility clustering omitted)
- AC uses constant vol/impact parameters; a production system recalibrates intraday
- No alpha signal; TCA measures pure execution quality independent of alpha

## References
- Almgren & Chriss (2000) "Optimal Execution of Portfolio Transactions"
- Kissell & Glantz (2003) "Optimal Trading Strategies"
- ITG / Virtu BestEx research; FINRA Rule 5310 "Best Execution"
