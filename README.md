# QA-03 · Execution Quality & TCA Analytics

> *BestEx-style transaction cost analysis across POV, TWAP, and Almgren-Chriss optimal schedules.*

## What it does

| Feature | Detail |
|---|---|
| **IS (Implementation Shortfall)** | Arrival-price benchmark, bps |
| **VWAP Slippage** | Fill vs four-price VWAP estimate |
| **Almgren-Chriss Schedule** | Optimal trajectory: minimize E\[IS\] + λ·Var\[IS\] |
| **POV & TWAP** | Participation-of-volume and time-weighted benchmarks |
| **Market Impact Model** | √(size/ADV) OLS fit; R² reported |
| **Markout Analysis** | T+1d, T+5d, T+10d, T+21d impact decay |
| **Cost Sensitivity** | IS by order-size bucket |
| **Streamlit Dashboard** | 6-tab client report with shared dark theme |

## Project layout

```
03_qa_tca_execution/
├── src/
│   ├── config.py          # paths, symbols, algo params
│   ├── data.py            # Databento EQUS.MINI loader + synthetic fallback
│   ├── volume_curve.py    # U-shaped intraday volume profile + fill simulators
│   ├── schedules.py       # POV / TWAP / Almgren-Chriss schedule generators
│   ├── order_gen.py       # synthetic child-order factory
│   ├── tca_metrics.py     # IS, VWAP slippage, markouts, cost sensitivity
│   └── report.py          # CSV/JSON output writer + research memo
├── scripts/
│   └── run_mvp.py         # end-to-end runner
├── app/
│   └── dashboard.py       # Streamlit 6-tab TCA dashboard
├── tests/
│   └── test_tca.py        # 20+ unit + integration tests
├── data/cache/            # auto-cached OHLCV parquet
├── outputs/               # generated CSVs, JSON, memo
├── requirements.txt
└── .env                   # DATABENTO_API_KEY=...
```

## Quick start

```powershell
# From portfolio/projects root
$env:PYTHONPATH = "."
python quantitative-analyst/03_qa_tca_execution/scripts/run_mvp.py

# Dashboard
streamlit run quantitative-analyst/03_qa_tca_execution/app/dashboard.py

# Tests
pytest quantitative-analyst/03_qa_tca_execution/tests/ -v
```

## Almgren-Chriss in 60 seconds

Optimal holdings trajectory:

$$x(t) = X \cdot \frac{\sinh(\kappa(T-t))}{\sinh(\kappa T)}, \quad \kappa = \sqrt{\frac{\lambda \sigma^2}{\eta}}$$

- **λ** = risk aversion (fear of price drift)
- **σ** = intraday price volatility
- **η** = temporary market impact coefficient ($ impact per unit trading rate)

High **λσ²/η** → front-load. Low → back-load toward close (less impact cost).

## Outputs

| File | Description |
|---|---|
| `tca_full.csv` | Per-order × algo TCA metrics |
| `tca_summary.csv` | Aggregate by (symbol, algo) |
| `cost_sensitivity.csv` | IS vs order-size buckets |
| `market_impact_params.json` | √MI model: α, β, R² per algo |
| `schedule_comparison.csv` | Bin-by-bin trade fractions |
| `meta.json` | Top-level KPIs |
| `RESEARCH_MEMO.md` | Auto-generated narrative |

## Data

Attempts Databento `EQUS.MINI / ohlcv-1d` for AAPL, MSFT, SPY.
Falls back to GBM synthetic OHLCV if unavailable.
Caches to `data/cache/equs_mini_ohlcv_daily.parquet`.


## GitHub / Streamlit

Repo: `https://github.com/MunjPatel/qa-tca-execution`

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

Streamlit Cloud: main file `app/dashboard.py`. Dashboard reads `outputs/` artifacts
(committed for demo). Re-run MVP locally to refresh; never commit `.env`.
