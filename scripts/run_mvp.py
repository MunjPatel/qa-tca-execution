"""QA-03 TCA Execution – MVP Runner.

Usage
-----
  python 03_qa_tca_execution/scripts/run_mvp.py
  python scripts/run_mvp.py          (from project root)

Outputs land in 03_qa_tca_execution/outputs/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from dotenv import load_dotenv

# ── Path bootstrap ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]      # 03_qa_tca_execution/
PORTFOLIO = ROOT.parents[1]                     # projects/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PORTFOLIO))

load_dotenv(ROOT / ".env")

import pandas as pd  # noqa: E402

from src.data import load_market_data           # noqa: E402
from src.order_gen import generate_orders       # noqa: E402
from src.tca_metrics import compute_tca         # noqa: E402
from src.report import run_report               # noqa: E402


def main() -> None:
    print("=" * 62)
    print(" QA-03  TCA Execution Analytics – MVP")
    print("=" * 62)

    # 1. Market data
    print("\n[1/4] Loading market data …")
    market = load_market_data()
    print(f"      {len(market):,} daily bars across {market['symbol'].nunique()} symbols "
          f"({market['date'].min().date()} → {market['date'].max().date()})")

    # 2. Generate synthetic orders
    print("\n[2/4] Generating synthetic child orders …")
    orders = generate_orders(market)
    print(f"      {len(orders):,} orders  "
          f"(adv_frac range: {orders['adv_frac'].min():.3f}–{orders['adv_frac'].max():.3f})")

    # 3. Compute TCA
    print("\n[3/4] Computing TCA metrics (IS / VWAP slippage / markouts) …")
    tca = compute_tca(orders, market)
    print(f"      {len(tca):,} rows  ×  {tca['algo'].nunique()} algos")

    for algo in sorted(tca["algo"].unique()):
        sub = tca[tca["algo"] == algo]
        print(f"        {algo:5s}  IS={sub['is_bps'].mean():+.2f} bps  "
              f"VWAP_slip={sub['vwap_slip_bps'].mean():+.2f} bps  "
              f"n={len(sub)}")

    # 4. Write outputs
    print("\n[4/4] Writing outputs …")
    meta = run_report(tca)

    out = ROOT / "outputs"
    print(f"\n  → {out}")
    for f in sorted(out.glob("*")):
        print(f"      {f.name}")

    print("\n" + "=" * 62)
    print(" Summary KPIs")
    print("=" * 62)
    for k, v in meta.items():
        print(f"  {k:<35s} {v}")
    print("\n✓  MVP complete.\n")


if __name__ == "__main__":
    main()
