# Interview Prep — QA-03 TCA & Optimal Execution

## Core TCA Concepts

### Q1 — What is Implementation Shortfall (IS)?
**A:** IS measures the difference between the **decision price** (arrival price when the order
was decided) and the **actual execution cost**:

$$\text{IS (bps)} = \text{side} \times \frac{\bar{p}_{\text{fill}} - p_{\text{arrival}}}{p_{\text{arrival}}} \times 10{,}000$$

Positive IS = adverse execution (paid more for a buy / received less for a sell).
IS decomposes into: **delay cost** (price moved before we started), **market impact**
(price moved because of our trading), and **opportunity cost** (unfilled portion).

IS is preferred over VWAP slippage in institutional BestEx because it uses a **pre-trade**
reference price — it isn't gameable by trading passively at close.

---

### Q2 — What is the Almgren-Chriss model?
**A:** AC (2000) minimises the **mean-variance** tradeoff of Implementation Shortfall:

$$\min_{\{n_j\}} \quad E[\text{IS}] + \lambda \cdot \text{Var}[\text{IS}]$$

**Assumptions:**
- Price follows arithmetic Brownian motion: $dS = \sigma\, dW$
- Temporary impact: $\tilde{S}_j = S_j - \eta \cdot v_j$ (linear in trading rate $v_j$)
- Permanent impact: $S_j = S_{j-1} + \gamma \cdot n_j$ (linear in trade size)

**Optimal holdings trajectory:**
$$x(t) = X \cdot \frac{\sinh(\kappa(T-t))}{\sinh(\kappa T)}, \quad \kappa = \sqrt{\frac{\lambda \sigma^2}{\eta}}$$

- When $\lambda \to 0$ (no risk): VWAP schedule (uniform trading)
- When $\lambda \to \infty$ (extreme risk aversion): liquidate everything immediately

---

### Q3 — How does POV differ from TWAP?
**A:**
| | POV | TWAP |
|---|---|---|
| **Logic** | Trade fixed % of market volume each interval | Trade equal slice each interval |
| **Participation rate** | Constant (e.g. 8%) | Varies |
| **Market impact** | Blends in with market, less predictable | Regular schedule, can be front-run |
| **Completion risk** | Low volume days → slow | Uniform pace |
| **Best for** | Stealth, minimising information leakage | Predictable benchmark |

---

### Q4 — What is VWAP slippage and why is it a weaker benchmark than IS?
**A:** VWAP slippage = fill price vs volume-weighted average price over the execution window.

**Weakness:** A passive trader can always achieve 0 VWAP slippage by being the market
(trading exactly proportional to market volume). This tells you nothing about whether
the price moved due to alpha decay or market impact. IS against an **arrival price**
measures the full economic cost from the decision point.

---

### Q5 — What are markouts and what do they tell you?
**A:** A **markout** is the return from fill price to a future price at horizon T:

$$\text{Markout}_T = \text{side} \times (p_{t+T} - p_{\text{fill}}) / p_{\text{fill}} \times 10{,}000$$

- **Negative markout at T+30min → T+1d**: temporary price impact is mean-reverting
  → execution was clean, no information leakage
- **Positive markout throughout**: price continued moving in the trade direction →
  either information leakage, adverse selection, or true alpha in the order
- **Zero asymptote**: consistent with efficient market; impact fully reverts

---

### Q6 — Explain temporary vs permanent market impact.
**A:**
| | Temporary | Permanent |
|---|---|---|
| **Cause** | Liquidity provision / bid-ask cross | Information incorporation in price |
| **Duration** | Reverts after trade completes (mean-reverting) | Persists indefinitely |
| **Model** | $\eta \cdot v$ (linear or sqrt of rate) | $\gamma \cdot \Delta x$ (linear in size) |
| **Observable** | Positive markout at close / next day | Persistent price shift in direction of trade |
| **Minimise by** | Slow patient execution | Smaller order, information hygiene |

---

### Q7 — What is the square-root market impact law?
**A:** Empirically, market impact scales as:

$$\text{IS} \approx \sigma \cdot \sqrt{\frac{Q}{V_{\text{ADV}}}}$$

where $\sigma$ = daily vol, $Q$ = order size, $V$ = ADV. The square-root arises from
the interaction between order-flow imbalance and the concave price-impact function
(Barra impact model, Torre & Ferrari, various empirical studies). Our fit:
`IS = α + β·√(size/ADV)`.

---

### Q8 — How would you stress-test an execution algorithm?
**A:**
1. **Vol regimes**: rerun on high-vol (VIX > 25) vs low-vol periods
2. **Liquidity shocks**: remove top-volume bins (simulate illiquidity)
3. **Order size**: sweep from 0.5% to 10% ADV, observe IS convexity
4. **Alpha interaction**: does the algo complete before alpha decays?
5. **Adverse selection**: mark orders that were NOT filled and compare to fills
6. **Principal vs agency**: did dealer internalise flow adversely?

---

### Q9 — What is the difference between pre-trade and post-trade TCA?
**A:**
- **Pre-trade**: predict execution cost *before* trading using market impact models
  (Shortfall Forecaster). Used to choose algo / schedule / timing.
- **Post-trade**: measure *actual* cost against arrival, VWAP, or close.
  Used to audit execution quality, evaluate brokers, and improve models.

---

### Q10 — Walk me through how you built this TCA system.
**A:**
1. **Data**: Databento EQUS.MINI daily OHLCV for AAPL, MSFT, SPY; synthetic fallback with GBM
2. **Volume curve**: empirical U-shape (13 × 30-min bins); used as market clock
3. **Order generation**: synthetic child orders (N=60/symbol), sizes 0.25–3% ADV, random side
4. **Intraday path**: Brownian bridge from Open → Close with Parkinson vol, volume-time clock
5. **Algorithms**: POV (8% participation), TWAP (uniform), AC (optimal with λ=2×10⁻⁶)
6. **Metrics**: IS, VWAP slippage, realized spread, markouts (T+1/5/10/21d)
7. **Cost model**: OLS on √(size/ADV) → estimate β and R² for market impact
8. **Dashboard**: 6-tab Streamlit with shared dark theme, Plotly charts
