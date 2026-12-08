# Execution Quality & TCA Analytics

BestEx-style transaction cost analysis across POV, TWAP, and Almgren–Chriss optimal schedules: implementation shortfall, VWAP slippage, square-root impact, and markout decay.

## What it does

| Feature | Detail |
|---|---|
| Implementation shortfall | Arrival-price benchmark, bps |
| VWAP slippage | Fill vs VWAP estimate |
| Almgren–Chriss | Optimal trajectory minimizing E[IS] + λ·Var[IS] |
| POV & TWAP | Participation and time-weighted benchmarks |
| Markouts | T+1d … T+21d impact decay |
| Dashboard | Multi-tab Streamlit report |

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env   # optional DATABENTO_API_KEY
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

## Live demo

[https://tca-execution.streamlit.app/](https://tca-execution.streamlit.app/)
Falls back to synthetic OHLCV if Databento is unavailable. `.env` is gitignored.

## Project layout

```
├── src/           # data, volume curve, schedules, TCA metrics, report
├── scripts/       # run_mvp.py
├── app/           # Streamlit dashboard
├── tests/
├── outputs/       # CSVs, JSON, RESEARCH_MEMO.md
└── requirements.txt
```
