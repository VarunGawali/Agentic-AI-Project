# Project Context Handoff — Agentic Crude Procurement & Hedging Decision Assistant

Branch: `claude/eloquent-allen-tyih6a` (pushed through commit `7b3782b`).
Full change history/rationale also lives in `docs/PIPELINE_CHANGES.md` (sections
1-9 = earlier session work, section 10 = most recent work, below).

> **Partly superseded.** Sections 11 to 18 of `docs/PIPELINE_CHANGES.md` take
> precedence. In particular: the forecaster is now HAR + GARCH with no XGBoost and no
> drift term; the CVaR-LP schedule is always the recommendation and the
> other strategies are benchmarks; on real
> futures prices (sections 17 and 18) the LP cut tail risk sharply, but savings are not
> statistically proven and it does not reliably beat a flat 100% hedge.

## What this project is

An AI procurement/hedging decision assistant for crude oil (WTI) procurement
volumes. Full stack: FastAPI backend, React dashboard, LangGraph agent
orchestration, quant engines (forecaster, cost simulator, scorer, LP/DP
optimizers), Azure OpenAI (gpt-4.1-mini) for market-intel/explanation, EIA +
Yahoo Finance data sources.

## The core empirical findings that drove every design decision

1. **Price direction is NOT forecastable on WTI** (information coefficient ≈ 0,
   measured via walk-forward backtest, even in-sample). Any model that predicts
   drift/direction as its headline signal is building on sand.
2. **Volatility IS forecastable** (trailing→forward realized-vol Spearman IC
   ≈ 0.4-0.5). ML should be pointed at vol, not direction.
3. **With `forward = spot` and a driftless forecast, hedging's expected value is
   mathematically zero** — every strategy degenerates to "hedge 100%" or
   "no-hedge," indistinguishable. **The forward curve (contango/backwardation)
   is the only honest source of expected cost savings**; CVaR reduction is the
   other (always-available) value, independent of curve shape.

Everything below follows from these three facts.

## Current architecture (end state)

```
EIA/Yahoo price history
  -> Forecaster: HAR + GARCH volatility, driftless Student-t Monte Carlo
  -> Forward curve: parametric contango/backwardation, EIA RCLC1-4 futures, or
     Yahoo Finance dated WTI futures (NEW)
  -> Hedge Prior: closed-form "Curve Diagnosis" per-period hedge shape (NEW)
  -> Constrained CVaR-LP (CVXPY): minimizes cost+CVaR+execution, regularized
     toward the Hedge Prior, s.t. E[hedged cost] <= 1.01 * E[no-hedge cost]
  -> Recommendation + benchmarks (staggered/trigger/vol/hybrid as chart-only
     comparisons, not real candidates — no directional edge exists for them)
  -> LLM (Azure OpenAI): market context -> engine parameters, executive
     rationale, NOT a decision-maker (repositioned away from assess/arbitrate)
```

Strategies: **CVaR-LP is the actual decision engine now.** TRIGGER/VOLATILITY/
HYBRID/DP_OPTIMAL (old grid-based strategies) are demoted to benchmarks on the
risk-reward chart — they rely on signals (direction, state-reactivity) the data
says don't exist. Standalone DP was tried and found to degenerate to the LP's
answer; DP's honest home is receding-horizon MPC (built, `engines/mpc.py`) or a
future storage/inventory real-option module (not built, roadmap).

## Most recent work (this turn, commit `7b3782b`)

Triggered by the user's handwritten design notes + their finalized EY
presentation slides (architecture diagram + tech-stack slide), which clarified
a design that had drifted from what was implemented earlier in the session.
Key clarification from the slides: the notes' "DP" step is **NOT** a
Bellman/grid dynamic-programming solve — it's a **closed-form Curve Diagnosis
-> Hedge Prior**, feeding a single **Constrained LP Optimization Engine
(CVXPY)** alongside Forecast Risk Diagnosis. Implemented:

1. **`engines/hedge_prior.py` (new)** — `compute_hedge_prior()`: closed-form
   per-period hedge shape from expected edge (`E[spot]-forward`), tail edge
   (`p90-forward`), `P(spot>forward)`, and a price/21d-MA trigger signal
   (`>1.03` hedge more, `<0.97` hedge less). Centered on neutral 0.5, clipped to
   `[0, max_hedge]`.

2. **`engines/optimizer.py`** — `optimize_cvar_lp()` / `optimize_cvar_lp_params()`
   gained:
   - `hedge_prior` + `deviation_weight` → adds `deviation_weight * W * sum(notional_t * (f_t - prior_t)^2)`
     to the objective (QP; cvxpy handles the reformulation transparently).
   - `enforce_savings_constraint=True` (default) → hard constraint
     `E[hedged_cost] <= E[no_hedge_cost]`. **Provably never infeasible** since
     `f=0` satisfies it with equality.

3. **`agent/langgraph_workflow.py::node_explore_collect`** — computes the hedge
   prior before the LP solve, passes it with `HEDGE_PRIOR_WEIGHT = 0.2`; degrades
   gracefully (unregularized LP) on failure.

4. **`engines/ml_vol_forecaster.py`** — reintroduced a **subtle, bounded**
   statistical drift (`_compute_shrunk_drift`, `use_drift=True` default). This
   is **NOT a reversal** of finding #1 above — it's a small nudge with three
   safeguards: confidence halved if `sign(mu_21) != sign(mu_63)`; shrunk + capped
   at `0.5*sigma_21`; decays exponentially (half-life 42 trading days) across
   the horizon. `use_drift=False` recovers the exact prior driftless behavior.
   Smoke-tested: day-0 drift ≈ 3% of the vol term — correctly subtle.

5. **`data/loader.py`** — `fetch_yfinance_futures_curve()` +
   `load_forward_curve(..., source="yahoo")`: dated NYMEX WTI tickers via
   `yfinance` (the slide's stated forward-curve source), same flat-curve
   fallback behavior as the existing EIA path. Added `yfinance` to
   `requirements.txt`.

All new code compiles and was smoke-tested in this session (hedge_prior + LP
solve verified end-to-end; constraint holds; drift magnitude verified small).
**Not yet re-run:** the full walk-forward backtest against the reference number
from the EY slide (`Optimized $371.39M < 50%-Hedge $375.23M < No-Hedge
$375.75M`, 2022-2025) — that's the natural next validation step.

## Open items / roadmap (not yet done)

1. Re-validate the constrained+prior-regularized LP against the EY slide's
   2022-2025 backtest numbers.
2. Storage/inventory DP module (deferred — needs real storage cost/capacity
   data from users; the one place true Bellman DP beats the LP).
3. Retire dead legacy modules: `engines/engines.py` (has a known bug, kept only
   as Phase-1 documentation), `agent/langgraph_agent.py`, `agent/orchestrator.py`
   (neither is used by `api/main.py`'s `/recommend` path).
4. Ensemble-LP vs single-LP realized-cost/CVaR backtest (expected: marginal
   difference, since the ensemble's edge is tail robustness not point accuracy).
5. Frontend: no UI control yet for `hedge_prior` deviation weight, the savings
   constraint toggle, or selecting Yahoo vs EIA curve source — currently
   defaults are hardcoded server-side.

## Sandbox note for whoever continues

This session's container appears to reset between some turns — dependencies
(`numpy`, `cvxpy`, `yfinance`, etc.) and the `/home/user/hedging_assistant ->
Agentic-AI-Project` symlink needed were reinstalled/recreated mid-session via
`pip install -r requirements.txt` and `ln -s`. If imports suddenly fail with
`ModuleNotFoundError` for packages that were previously confirmed installed,
check `python --version` / `which python` first — there are multiple Python
interpreters (3.11, 3.13) in this environment and `pip` vs `python3.13 -m pip`
do not always target the same one.
