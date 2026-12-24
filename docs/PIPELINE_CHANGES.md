# Pipeline Changes — Forecaster, Scoring, Forward Curve & Control

This document records the changes made to the original hedging pipeline and the
empirical findings that drove them. It is a companion to the code; read it to
understand *why* the pipeline looks the way it does now.

---

## TL;DR of the journey

The original pipeline was: **XGB drift forecast → 6 strategy candidates → 4-factor
scorer picks a winner → LLM arbitrates**. Investigation showed several parts were
either broken or economically vacuous. The pipeline is now:

**HAR + GARCH volatility forecast → forward curve (the basis) →
CVaR-LP optimizer (the decision) → LLM as the explain/orchestration layer**, with
the old strategies demoted to **benchmarks** and DP repositioned as **receding-horizon
control (MPC)**.

---

## 1-3. Forecasting (corrected)

Earlier versions of these sections said XGB-GARCH-t was badly broken and that
XGBoost volatility was a large improvement. **That was wrong.** The diagnosis fed
monthly prices to a model that expects daily prices, which inflated its volatility.
On daily data the old model beat naive and its replacement did not. See section 12.

---

## 4. Scorer: magnitude normalization + opportunity cost dropped

> Superseded by section 16: scores are in dollars again and `blend_scores()` is gone.

- **`blend_scores()`** (new in `engines/scorer.py`): min-max normalizes each of the
  four factors to [0,1] across the candidate pool before weighting, so cost/CVaR
  (~$50–60M) no longer swamp opportunity/execution (~$0.5–2M). Blended score is now
  a unitless index; `FactorScore` gained `*_norm` fields. Displays updated (API,
  arbitrate table) to show the index, not fake dollars.
- **Opportunity cost** was found to actively harm: `E[max(cost − no_hedge, 0)]`
  rewards staying near no-hedge, which flattens schedules. Dropped from the
  optimized objective (report-only); default `w_opportunity → 0`.

## 4b. Earlier correctness fixes (same session, pre-forecaster work)

- Path-dependent strategies now receive `price_history` + `long_run_vol` through
  `simulate_cost` → `apply_strategy` (they were silently flat before).
- LLM `w_cvar_boost` capped at 50% of the user's weight (was uncapped).
- Arbitrate prompt defaults to the min-score candidate unless there's a strong
  regime reason (was free to override).

---

## 5. Forward curve — the lever that makes hedging save money

**New `engines/forward_curve.py`:**
- `build_parametric_curve(spot, horizon, annual_carry, frequency)` — scenario curve
  `F_t = spot·(1+carry)^(t/ppy)`; `carry<0` backwardation, `>0` contango.
- `build_curve_from_futures(front_contracts, …)` — real EIA WTI futures
  (`RCLC1–4`) front + log-slope tail extrapolation. Loader implemented:
  `data/loader.py` gains `fetch_eia_futures_curve()` (RCLC1–4 from the EIA `fut`
  endpoint, same key as spot) and `load_forward_curve()` (builds the curve, flat
  fallback if the fetch fails). API `use_eia_futures=true` switches from the
  parametric carry to the real curve.
- `implied_annual_carry(...)` for reporting.

**Wired into the live product:**
- API `RecommendRequest` gained `forward_carry`; the handler builds the curve from
  `forward_price` (front anchor) + `forward_carry` and passes the **array** to
  `run_agent` (engines already accept curves via `resolve_forward_curve`). Response
  echoes `forward_curve` + `forward_carry`.
- Frontend: a **"Curve Shape"** slider (backwardation ↔ contango).

**Mechanism check, not evidence of savings.** The curves below are invented, and the
flat curve "saves" 1.54% only because prices rose in the test window:

| Forward curve | avg hedge | savings vs no-hedge |
|---|---|---|
| backwardation −6% | 100% | **+3.31%** |
| flat 0% | 100% | +1.54% (this window's realized drift) |
| contango +6% | 96% (pulls back) | +0.06% (avoids the loss) |

The basis creates a **monotonic, controllable savings gradient**; with cost-priority
weights the optimizer correctly hedges backwardation and abstains in contango.
Real savings need a backtest on historical futures prices.

---

## 6. DP repositioned → receding-horizon control (MPC)

Standalone DP over price/vol state **degenerates** (no directional skill to exploit;
under a flat curve the optimum is trivially "hedge 100%"), so DP does **not** belong
in the core hedge decision — the convex CVaR-LP owns that.

Its honest home is **`engines/mpc.py` (`receding_horizon_execute`)**: at each period,
re-forecast vol, re-anchor the curve, re-solve the CVaR-LP for the remaining horizon,
execute the front action, advance. That is Bellman-by-re-optimization ("MPC =
approximate DP"), reusing the existing LP.

**Backtest finding (open-loop vs MPC) — they have opposite, economically-coherent
strengths:**

| Forward curve | Open-loop LP savings | MPC savings |
|---|---|---|
| backwardation −6% | **+1.74%** | +0.16% |
| contango +6% | −1.76% | **−0.85%** |

Open-loop locks the *whole* curve at t=0, so it captures the cheap far-month
forwards in **backwardation**. MPC hedges progressively at rolling near-forwards and
stays flexible, so it avoids over-committing to expensive forwards in **contango**.
Practical rule: lock the curve (open-loop) when it's backwardated; prefer MPC's
flexibility when it's in contango.

(A physical **storage/inventory DP** is the one place a true DP beats the LP and cuts
cost — deferred to roadmap; needs storage cost/capacity data.)

---

## 7. Strategic repositioning (no code, but load-bearing)

- **CVaR-LP is the decision.** It directly minimizes cost+CVaR over the forward
  curve; it subsumes the useful behavior of the heuristics.
- **STAGGERED / TRIGGER / VOLATILITY / HYBRID / DP_OPTIMAL → benchmarks.** They
  populate the risk-reward chart to *show the optimizer beats the rules of thumb*
  (trust/explainability). TRIGGER/HYBRID/DP rely on a directional/state edge the
  data says isn't there — keep as chart benchmarks or retire; STAGGERED also serves
  as a simple explainable option.
- **The LLM/agent is repositioned** from co-decision-maker (assess/arbitrate — now
  obsolete, and an LLM should never make the numeric hedge call) to the **interface /
  orchestration layer**: context→optimization-parameters, executive explanation,
  conversational what-if (tool-calling the engine), risk-preference elicitation.

---

## 8. Files added / changed

**Added:** `engines/ml_vol_forecaster.py`, `engines/forward_curve.py`,
`engines/mpc.py`, this doc.
**Changed:** `engines/forecaster.py` (routing), `engines/scorer.py` (`blend_scores`,
opp-cost), `engines/cost_simulator.py` (history threading), `contracts.py`
(`FactorScore.*_norm`), `agent/langgraph_workflow.py` (normalization, arbitrate,
DP candidate), `api/main.py` (forward curve wiring), `frontend/src/App.jsx`
(curve slider), `frontend/src/components/RiskRewardChart.jsx` (DP bubble).

## 9. Roadmap

1. ~~Wire the **ensemble distribution → CVaR-LP**~~ — done (select `ensemble-t`).
2. ~~**EIA `RCLC1–4` futures** loader~~ — done (`load_forward_curve`,
   `use_eia_futures`); needs a live EIA key to exercise the real fetch.
3. **Storage/inventory DP** module (if users have physical storage).
4. Retire the obsolete heuristic strategies / dead legacy modules
   (`engines/engines.py`, `agent/langgraph_agent.py`, `agent/orchestrator.py`).
5. Backtest ensemble-LP vs single-LP realized cost/CVaR (expected: marginal, since
   the ensemble's edge is tail robustness, not point accuracy).

---

## 10. Hedge Prior + constrained LP + subtle drift + Yahoo curve

Reconstructed from handwritten design notes plus the finalized EY architecture
slides (which clarified that "DP" in the notes means a **closed-form Curve
Diagnosis**, not a Bellman/grid dynamic-programming solve — the slide's
"Detailed Architecture Diagram" shows `Curve Diagnosis -> Hedge Prior` and
`Forecast Risk Diagnosis` both feeding a single `Constrained LP Optimization
Engine (CVXPY)`).

**New `engines/hedge_prior.py` — `compute_hedge_prior()`.**
A closed-form, per-period "business-aware guide" hedge shape, read directly off
the forecast distribution and the forward curve (no solver, no grid search):
- **expected edge** = `E[spot_t] - forward_t` (is the forward cheap vs. forecast?)
- **tail edge** = `p90[spot_t] - forward_t` (upside tail protection value)
- **P(spot_t > forward_t)** from the simulated paths (probability hedging saves money)
- **trigger signal**: `spot / 21d-MA` — `>1.03` nudges the prior up, `<0.97` nudges it down

These combine (centered on a neutral 0.5 baseline) into a prior fraction per
period, clipped to `[0, max_hedge]`. It is deliberately smooth and avoids
erratic month-to-month swings — the goal stated in the notes.

**`engines/optimizer.py` — `optimize_cvar_lp()` / `optimize_cvar_lp_params()`
gained three parameters:**
- `hedge_prior` (optional array) + `deviation_weight` — adds
  `deviation_weight * W * sum(notional_t * (f_t - prior_t)^2)` to the objective, so the final LP
  schedule is regularized toward the business-explainable prior shape instead of
  being a purely scenario-driven (and potentially erratic) schedule. Turns the
  problem into a QP; cvxpy transparently reformulates this for CLARABEL/ECOS/SCS.
- `enforce_savings_constraint` (default `True`) — adds the hard constraint
  `E[hedged_cost] <= E[no_hedge_cost]`, matching the notes' "most important
  constraint: expected hedged cost mustn't exceed expected no-hedge cost."
  **`f=0` always satisfies this with equality** (hedging nothing trivially costs
  exactly the no-hedge baseline in expectation), so the feasible region can never
  be empty — no infeasibility fallback is needed.

Wired into `agent/langgraph_workflow.py::node_explore_collect`: `compute_hedge_prior()`
runs before the LP solve and is passed through with `HEDGE_PRIOR_WEIGHT = 0.2`; a
failure degrades gracefully to an unregularized LP (`hedge_prior=None`).

**Subtle drift reintroduced into the forecaster** (`engines/ml_vol_forecaster.py`
— `_compute_shrunk_drift()`, `forecast_ml_vol_t(..., use_drift=True)`).
Earlier this session the forecaster was made fully driftless because pointing ML
at price *direction* was empirically unforecastable (IC ≈ 0) and caused a severe
bias bug. This is **not** a reversal of that finding — it is a small, bounded,
non-ML statistical nudge with three safeguards so it can never dominate:
1. confidence is **halved** when `sign(mu_21) != sign(mu_63)` (21d vs 63d mean
   return disagree — don't trust a drift signal the data itself contradicts).
2. the raw drift is **shrunk** (`SHRINK=0.25`) and **capped** at
   `0.5 * sigma_21` — it can never be larger than half the recent daily vol.
3. it **decays** exponentially across the horizon (half-life 42 trading days),
   so it only nudges the near-term and fades to ~0 by the far end.
Smoke-tested: on a mild-uptrend synthetic series, day-0 drift (~0.0006) is ~3% of
the volatility term (~0.018) — subtle by construction. `use_drift=False` recovers
the exact previous driftless behavior.

**Yahoo Finance forward curve** (`data/loader.py` —
`fetch_yfinance_futures_curve()`, `load_forward_curve(..., source="yahoo")`).
The EY slide credits "Yahoo Finance — supplies forward curve inputs for hedge
pricing" as the forward-curve source (rather than EIA). Added as a second curve
source alongside the existing EIA `RCLC1-4` loader: builds dated NYMEX WTI
futures tickers (`CL<month-code><yy>.NYM`) via `yfinance`, keeps the first N
contracts that return data, and falls back to the same flat-curve-at-spot
behavior as the EIA path if the fetch fails. `source="eia"` (default) or
`source="yahoo"`.

**Reference backtest from the EY-presented slide (2022-2025):** Optimized
$371.39M vs. 50%-Hedge $375.23M vs. No-Hedge $375.75M total cost — i.e. the
constrained/prior-regularized LP beat both naive baselines on real realized
cost, not just on paper. Re-validating this exact number against the current
code is a good next step (the original run's exact weights/window aren't
preserved in the notes).

---

## 11. Scaling fixes to the hedge prior and volatility inputs

- **Hedge prior.** The penalty was unitless (weight 0.1) but added to costs in the
  tens of millions of dollars, so the prior had no effect. It is now weighted by each
  period's notional and by the sum of the risk weights, so the result does not depend
  on volume, price level or a common rescaling of the weights. Default weight: 0.2.
- **Volatility.** `_compute_vol()` multiplied by `sqrt(window length)`, so short and long
  windows were not comparable; it now returns per-step volatility. Price history is
  resampled to the planning frequency before being joined to simulated paths, and the
  displayed schedule and execution cost use the same history as the simulation.
- **Workflow crash.** `forecast` and `market_intel` run in parallel and both wrote
  `trace_messages`, which LangGraph rejects, so `run_agent()` always failed. The field
  now has a reducer and nodes return only their new messages.

Known issues, not fixed here:
- The final pick was the lowest blended score, not the CVaR-LP. Fixed in section 13.
- The savings constraint forces a 0% hedge whenever the curve is above the forecast mean.
- Forecast paths have zero median drift, not zero mean drift: volatility alone lifts the
  mean above spot, which the LP reads as an expected saving from hedging.

Regression tests: `tests/test_prior_and_vol_scaling.py`.

---

## 12. Forecaster rebuilt on a rolling backtest

148 six-month forecasts of real WTI spot prices, 1994-2018 (`arch.data.wti`). Skill is
the reduction in CRPS relative to naive: a random walk with trailing 250-day volatility.

| Model | 1994-2005 | 2006-2018 | All | All, 90% interval |
|---|---|---|---|---|
| **HAR + GARCH (default)** | +0.6% | +3.2% | **+2.1%** | +0.8 to +3.5 |
| HAR | +0.1% | +2.8% | +1.6% | +0.3 to +3.0 |
| HAR + XGBoost correction | -1.6% | +2.8% | +0.8% | -0.8 to +2.4 |
| HAR on the last 1,000 days only | -2.2% | -7.8% | -5.3% | -9.9 to -1.2 |
| Previous default (XGBoost volatility + drift) | -5.9% | -2.8% | -4.1% | -8.4 to -0.4 |

- **XGBoost is not used.** The rule, set before the run, was that it must beat plain HAR
  in both periods. It was 1.8% worse in the first and level in the second.
- **HAR always uses the full history**; `calibration_window` now affects only the GBM models.
- **No drift term and no 1.25x widening.** Neither helped in either period.
- The gains over naive are small, and mostly from the later period. HAR and the GARCH
  simulation are statistically tied. The mixture was chosen after seeing both periods,
  so treat its margin over HAR as unconfirmed.
- The data ends in January 2019, so 2020 and 2022 are untested. Rerun on newer prices:
  `python -m hedging_assistant.backtest.forecast_eval --csv data/raw/wti_price_history.csv`
- Old model names (`xgb-garch-t`, `xgb-vol-t`, `ensemble-t`) now select the default.

`tests/test_forecasters.py` fails if the default model stops beating naive.

---

## 13. The CVaR-LP is the decision

- `node_decide` replaces `node_arbitrate`: the CVaR-LP schedule is always the
  recommendation. Trigger, volatility, hybrid, staggered and DP are benchmarks only.
- No LLM output changes the hedge. The LLM gathers market context, narrows the
  benchmarks and writes the explanation. Its weight boosts, which only affected
  ranking, are removed.
- If the solver fails, the request fails. No benchmark is substituted.
- The explanation prompt called `float()` on the forward curve, so with an LLM configured
  it always fell back to the template. Fixed.

Schedules on real WTI spot history (ends January 2019), parametric curves, default
weights, 6 months:

| Annual carry | Hedge, month 1 to 6 | Modelled cost, LP / no hedge ($M) | Modelled CVaR, LP / no hedge ($M) |
|---|---|---|---|
| -10% | 67% to 100% | 27.37 / 28.77 | 28.15 / 40.62 |
| 0% | 60% to 98% | 28.22 / 28.77 | 29.74 / 40.62 |
| +6% | 55% to 90% | 28.66 / 28.77 | 30.93 / 40.62 |
| +10% | 0% | 28.77 / 28.77 | 40.62 / 40.62 |

These are model outputs on invented curves, not evidence of savings.

Known issues:
- The benchmark simulator had look-ahead bias. Fixed in section 14.
- **Cliff.** The hedge dropped from 55-90% to 0% between +6% and +10% carry. Fixed in
  section 15.
- The flat-curve saving comes from the forecast mean sitting above spot (section 11).

Tests: `tests/test_decision.py`.

---

## 14. Look-ahead removed from the benchmarks

Trigger, volatility, hybrid and DP used to read month t's spot price and then hedge
month t at today's forward price. Now they hedge month t at the end of month t-1:

- the signal uses prices up to t-1 only (rules, DP table and its lookup);
- the price paid is the forward at that time, `S[t-1] * F0[t] / F0[t-1]`, which assumes
  the curve keeps today's shape as spot moves.

On a curve equal to the forecast mean, where no strategy should save anything, DP went
from "saving" 5.7% to 0.01%, and trigger from 5.3% to -0.03%.

| Flat curve, 6 months | Expected cost ($M) | CVaR ($M) | Blended score |
|---|---|---|---|
| Hedge 100% now | 28.15 | 28.15 | 0.75 |
| **CVaR-LP** | 28.22 | 29.74 | 0.88 |
| Best hybrid | 28.60 | 37.78 | 1.76 |
| Best volatility | 28.61 | 37.83 | 1.77 |
| Best trigger | 28.62 | 38.12 | 1.85 |
| DP | 28.59 | 37.76 | 1.85 |

The LP ranks 2nd of 46 at -10%, 0%, +6% and +10% carry. Up to +6%, a flat 100% hedge beats it on
modelled cost and CVaR: the pull towards the hedge prior keeps the LP below 100%, and
the score does not count that. Any benchmark result produced before this fix is invalid.

Tests: `tests/test_no_look_ahead.py` (all 9 fail on the old simulator).

---

## 15. The LP may pay up to a 1% premium

The savings constraint is now `E[hedged cost] <= (1 + max_premium) * E[no-hedge cost]`.
`RiskAppetite.max_premium` and the `/recommend` field `max_premium` default to 0.01; 0
restores the strict rule. The premium is a limit, not a target: the LP pays it only when
its objective improves. The explanation now says when expected cost is higher.

Real WTI spot history (ends January 2019), parametric curves, default weights, 6 months:

| Annual carry | Hedge, strict rule | Hedge, 1% limit | Extra expected cost | CVaR ($M), strict to 1% |
|---|---|---|---|---|
| -10% to +6% | 55-100% | unchanged | none | unchanged |
| +8% | 0-95%, erratic | 54% to 88% | 0.06% | 37.7 to 31.3 |
| +10% | 0% | 53% to 85% | 0.48% | 40.6 to 31.8 |
| +15% | 0% | 44% to 52% | 1.00% | 40.6 to 34.8 |
| +20% | 0% | 38% to 25% | 1.00% | 40.6 to 37.2 |
| +30% | 0% | 34% to 7% | 1.00% | 40.6 to 38.7 |

Known issues:
- The blended score ranked the LP 45th of 46 at +10% carry. Fixed in section 16.
- `engines/mpc.py` (not used by the live workflow) still applies the strict rule.

---

## 16. Benchmarks are scored on the optimizer's objective

`score_like_optimizer()` replaces `blend_scores()`. The score is the CVaR-LP objective in
dollars: weighted cost, CVaR, opportunity and execution cost, plus the hedge-prior
penalty. Min-max scaling is gone; it gave a $0.2M cost spread the same weight as a $12M
CVaR spread. Candidates over the premium limit are listed last as "over cost limit".
The recommended hedge does not change. For path-dependent strategies the prior penalty
uses the hedge on the median price path, as the execution cost already did.

The LP now ranks 1st at all seven carries tested, -10% to +30%.

**That ranking is not evidence that the LP is better.** It is the minimiser of this score
among fixed schedules, so no fixed schedule within the limit can beat it. The prior
penalty decides the comparison with a flat 100% hedge:

| Flat curve ($M) | Score without prior | Prior penalty | Score |
|---|---|---|---|
| CVaR-LP (83% average) | 58.69 | 2.30 | 60.99 |
| Hedge 100% now | 57.14 | 4.56 | 61.70 |

Whether the prior earns its place needs a backtest on real futures prices.

---

## 17. Backtest on real futures prices

`python -m hedging_assistant.backtest.hedge_backtest`. 358 month-end decisions, January
1994 to November 2023, each hedging the next four months with contracts 1-4 at that day's
settlement and buying at each contract's final settlement. Hedges pay $0.05/bbl. Data: EIA
(RCLC1-4, public, ends April 2024). Yahoo Finance serves the live curve but had no data
for any expired contract tried, so it cannot supply history.

Percentages are of the futures-curve cost on the decision date. "Overrun" is cost above it.

| | Saving vs no hedge | 90% interval | Worst 5% overrun | Worst overrun |
|---|---|---|---|---|
| No hedge | - | - | 31.1% | 72.3% |
| 50% hedge | 0.91% | -0.27 to 2.03 | 15.6% | 36.2% |
| **CVaR-LP** (average hedge 85%) | 1.65% | -0.51 to 3.71 | 9.5% | 27.3% |
| Constant 85% | 1.56% | -0.46 to 3.47 | 4.8% | 10.9% |
| 100% hedge | 1.83% | -0.54 to 4.07 | 0.3% | 0.4% |

- **Risk reduction is large.** The LP cuts the worst-5% overrun by about 70%.
- **Savings are not proven.** Every interval over the full period includes zero. The LP saved
  2.94% in 1994-2008 and 0.35% in 2009-2023.
- **The LP does not beat simple hedging.** Its timing added 0.09% (-0.14 to +0.35) over a
  constant 85% hedge, with twice the worst-5% overrun. A 100% hedge did better on both
  measures. Overrun is measured against the curve, so a full hedge is near zero by design.
- **Where it fails.** Five of the eight worst overruns followed price falls that left steep
  contango (February 2009, January to March 2016, March 2020): the premium limit forced
  a small hedge just before prices recovered.

Exploratory, run after seeing the results above, so treat as hypotheses:

| Variant | Average hedge | Saving | Worst 5% overrun |
|---|---|---|---|
| Prior, 0% limit | 77% | 1.68% | 14.9% |
| **Prior, 1% limit (current)** | 85% | 1.65% | 9.5% |
| Prior, 5% limit | 87% | 1.85% | 5.6% |
| No prior, 1% limit | 96% | 1.57% | 7.7% |
| No prior, 5% limit | 100% | 1.75% | 1.9% |

Limits: four-month horizon (the app defaults to six), overlapping decisions, no margin or
credit cost, default risk weights only, and the agent's LLM steps are not involved.

---

## 18. Cautious price view in the optimizer

**Problem.** The forecast was centred on spot. In contango, typically after a crash, that
made hedging look expensive, so the premium limit cut the hedge just before prices
recovered. In backwardation the opposite view, trusting the curve, was the worse forecast.

**Change.** `engines/price_view.py`: each period's expected price is the higher of today's
spot and the forward. The volatility forecast is unchanged. The LP, displayed costs and
charts all use this view. It also removes the false saving on flat curves (section 11).

**How it was chosen.** Variants were compared on WTI 1994-2008 only: four price views and
three priors, then this one, preferred by a rule set beforehand. It was then run once on
the data below, except that heating oil and gas were rerun after a units error in the
execution cost (now $0.05 per barrel-equivalent).

| | Average hedge | Saving, old / **new** | Worst 5% overrun, old / **new** | Saving, 100% hedge |
|---|---|---|---|---|
| WTI 1994-2008 (design) | 89% | 2.94 / **2.96%** | 5.9 / **4.7%** | 3.01% |
| WTI 2009-2023 | 84% | 0.35 / **0.87%** | 12.8 / **4.9%** | 0.64% |
| Heating oil 1994-2024 | 82% | 0.89 / **1.72%** | 16.0 / **4.0%** | 1.56% |
| Natural gas, to 2024 | 97% | -2.84 / **-3.08%** | 11.6 / **1.7%** | -3.17% |

Over all WTI decisions the LP saves 1.92% against no hedge (90% interval -0.19 to +3.92),
with a worst-5% overrun of 4.8% against 31.1%. Its timing adds 0.34% (+0.17 to +0.53) over
a constant hedge of the same average size; before, 0.09% (-0.14 to +0.35).

What this does not show:
- **It does not reliably beat a 100% hedge.** The extra saving is +0.23% (-0.19 to +0.73)
  on WTI 2009-2023 and +0.15% (-0.23 to +0.63) on heating oil, for more overrun risk.
- **Savings against no hedge are still not statistically proven,** and on natural gas
  hedging cost money.
- WTI 2009-2023 is not a clean holdout: its failures in section 17 motivated the change.
  Heating oil and gas were not used, but heating oil moves with crude.
- Without the prior, or with a neutral level of 1.0, the LP hedges about 100%. The prior's
  50% neutral level is what keeps volume open; that is a business choice.

`max_premium` still works but no longer binds in the live pipeline, because under this view
hedging is never expected to cost more than waiting. The section 15 table is superseded.

---

## 19. Live futures curve in the dashboard

The dashboard now opens on today's WTI futures curve from Yahoo Finance; "Manual curve"
brings back the price and shape sliders. API: `use_live_curve` on `/recommend` (default
false), with `curve_source` and `curve_as_of` in the response.

- **Timing.** Prices are interpolated between spot today and each contract's expiry, at
  the end of each planning period, so weekly and daily plans are priced correctly. The old
  loader used contract k as period k for every frequency.
- **Same-day spot.** EIA spot lags the curve by days. It is moved forward by the change in
  the nearest contract, otherwise the gap would appear as a saving.
- **Failures are visible.** If Yahoo cannot be reached the API returns 502 and the
  dashboard says so. It never substitutes a flat curve.
- The curve is cached for 15 minutes. Quotes can be delayed, and Yahoo's data is unofficial.

A saving shown on a falling curve assumes oil stays near today's price, and the
explanation says so. The longer the horizon, the weaker that assumption.

Tests: `tests/test_live_curve.py`.
