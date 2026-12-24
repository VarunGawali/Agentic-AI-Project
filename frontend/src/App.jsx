import { useState, useCallback, useRef } from 'react'
import axios from 'axios'
import './App.css'

import FanChart from './components/FanChart'
import RiskRewardChart from './components/RiskRewardChart'
import HedgeSchedule from './components/HedgeSchedule'
import StressChart from './components/StressChart'
import CandidateTable from './components/CandidateTable'

const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

const DEFAULT_PARAMS = {
  forward_price: 95,
  forward_carry: 0,
  use_live_curve: true,
  barrels_per_period: 100000,
  horizon: 6,
  max_hedge: 1.0,
  cvar_weight: 1.0,
  opportunity_weight: 0.5,
  execution_weight: 0.25,
  model: 'har-garch',
  n_paths: 1024,
  frequency: 'M',
  calibration_window: 1000,
}

function StatPill({ label, value, tone = '' }) {
  return (
    <div className="stat-pill">
      <span className="stat-pill-label">{label}</span>
      <span className={`stat-pill-value ${tone}`}>{value}</span>
    </div>
  )
}

function Slider({ label, value, min, max, step = 1, fmt, onChange, disabled = false }) {
  return (
    <div className="control-item" style={disabled ? { opacity: 0.35 } : undefined}>
      <div className="control-label">
        <span>{label}</span>
        <span className="control-value">{fmt ? fmt(value) : value}</span>
      </div>

      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={e => onChange(Number(e.target.value))}
      />
    </div>
  )
}

function EmptyState({ icon, text }) {
  return (
    <div className="empty-state">
      <span className="empty-state-icon">{icon}</span>
      <span>{text}</span>
    </div>
  )
}

export default function App() {
  const [params, setParams] = useState(DEFAULT_PARAMS)
  const [rec, setRec] = useState(null)
  const [stress, setStress] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const debounceRef = useRef(null)

  const runAll = useCallback(async (p) => {
    setLoading(true)
    setError(null)

    try {
      const recRes = await axios.post(`${API}/recommend`, p)
      const recommendation = recRes.data

      setRec(recommendation)

      const selectedHedgeFraction =
        recommendation?.hedge_fraction !== undefined
          ? recommendation.hedge_fraction / 100
          : p.max_hedge * 0.7

      const stressRes = await axios.post(`${API}/stress-test`, {
        forward_price: p.use_live_curve
          ? recommendation.forward_curve.reduce((a, b) => a + b, 0) / recommendation.forward_curve.length
          : p.forward_price,
        barrels_per_period: p.barrels_per_period,
        horizon: p.horizon,
        hedge_fraction: selectedHedgeFraction,
        custom_shock_pct: 40,
      })

      setStress(stressRes.data)
    } catch (e) {
      setError(e.response?.data?.detail || e.message)
    } finally {
      setLoading(false)
    }
  }, [])

  const handleSliderChange = useCallback(
    (key, val) => {
      const next = {
        ...params,
        [key]: val,
      }

      setParams(next)

      clearTimeout(debounceRef.current)

      debounceRef.current = setTimeout(() => {
        runAll(next)
      }, 400)
    },
    [params, runAll],
  )

  const handleModelChange = useCallback(
    (model) => {
      const next = { ...params, model }
      setParams(next)
      clearTimeout(debounceRef.current)
      debounceRef.current = setTimeout(() => runAll(next), 400)
    },
    [params, runAll],
  )

  const handleFrequencyChange = useCallback(
    (frequency) => {
      // HAR models are monthly-only; switch model automatically
      const model =
        frequency === 'M' ? 'har-garch' : 'student-t'
      // Reset horizon to a sensible default for the new granularity
      const horizonDefaults = { D: 20, W: 12, M: 6 }
      const next = { ...params, frequency, model, horizon: horizonDefaults[frequency] }
      setParams(next)
      clearTimeout(debounceRef.current)
      debounceRef.current = setTimeout(() => runAll(next), 400)
    },
    [params, runAll],
  )

  const fmtPct = v => `${Math.round(v * 100)}%`
  const fmtK = v => (v >= 1000 ? `${(v / 1000).toFixed(0)}k` : String(v))

  const hedgeTag = rec ? `${rec.hedge_fraction}%` : '—'
  const cvarTag = rec?.cost?.cvar !== undefined ? `$${rec.cost.cvar}M` : '—'
  const meanTag = rec?.cost?.mean !== undefined ? `$${rec.cost.mean}M` : '—'

  return (
    <div className="app">
      <header className="header">
        <span className="header-logo">⬡ CRUDE HEDGE</span>

        <div className="header-divider" />

        {error ? (
          <span style={{ color: 'var(--red)', fontSize: 12 }}>
            ⚠ {error}
          </span>
        ) : (
          <span className="header-rationale">
            {rec?.rationale ?? 'Run the model to generate a recommendation.'}
          </span>
        )}

        <div className="header-meta">
          {loading && <span className="spinner" />}

          <StatPill label="Hedge" value={hedgeTag} tone="yellow" />
          <StatPill label="E[Cost]" value={meanTag} />
          <StatPill label="CVaR 95" value={cvarTag} tone="red" />

          <span className="tag tag-dim" style={{ fontSize: 10 }}>
            {rec?.model_name ?? 'No run'}
          </span>
        </div>
      </header>

      <div className="main-layout">
        <main className="charts-area">
          <div className="charts-row">
            <div className="card chart-card">
              <div className="card-title">Price Forecast Fan</div>

              <div className="chart-wrapper">
                {loading && (
                  <div className="loading-overlay">
                    <span className="spinner" />
                  </div>
                )}

                {rec?.fan ? (
                  <FanChart data={rec} />
                ) : (
                  <EmptyState icon="📈" text="Run model to see forecast" />
                )}
              </div>
            </div>

            <div className="card chart-card">
              <div className="card-title">Strategy Risk-Reward</div>

              <div className="chart-wrapper">
                {loading && (
                  <div className="loading-overlay">
                    <span className="spinner" />
                  </div>
                )}

                {rec?.candidates?.length ? (
                  <RiskRewardChart candidates={rec.candidates} />
                ) : (
                  <EmptyState icon="🎯" text="Run model to see strategy comparison" />
                )}
              </div>
            </div>
          </div>

          <div className="charts-row">
            <div className="card chart-card">
              <div className="card-title">Hedge Schedule by Period</div>

              <div className="chart-wrapper">
                {loading && (
                  <div className="loading-overlay">
                    <span className="spinner" />
                  </div>
                )}

                {rec?.policy_schedule ? (
                  <HedgeSchedule data={rec} schedule={rec.policy_schedule} />
                ) : (
                  <EmptyState icon="📅" text="Run model to see hedge schedule" />
                )}
              </div>
            </div>

            <div className="card chart-card">
              <div className="card-title">Stress Test — Scenario Analysis</div>

              <div className="chart-wrapper">
                {loading && (
                  <div className="loading-overlay">
                    <span className="spinner" />
                  </div>
                )}

                {stress?.scenarios ? (
                  <StressChart data={stress.scenarios} />
                ) : (
                  <EmptyState icon="⚡" text="Run model to see scenario analysis" />
                )}
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-title">Strategy Candidates Evaluated</div>

            {loading && (
              <div style={{ textAlign: 'center', padding: 16 }}>
                <span className="spinner" />
              </div>
            )}

            {rec?.candidates?.length ? (
              <CandidateTable candidates={rec.candidates} />
            ) : (
              <EmptyState icon="🔍" text="Run model to see all evaluated strategies" />
            )}
          </div>
        </main>

        <aside className="sidebar">
          <div className="sidebar-section-title">Market Inputs</div>

          <div className="model-toggle">
            {[
              { live: true, label: 'Live futures curve' },
              { live: false, label: 'Manual curve' },
            ].map(({ live, label }) => (
              <div
                key={label}
                className={`model-option ${params.use_live_curve === live ? 'active' : ''}`}
                onClick={() => handleSliderChange('use_live_curve', live)}
              >
                <div className="model-dot" />
                {label}
              </div>
            ))}
          </div>

          {params.use_live_curve && rec?.curve_as_of && (
            <p style={{ fontSize: 11, color: '#888', margin: '6px 0 10px' }}>
              WTI futures, {rec.curve_as_of}: ${rec.forward_curve[0].toFixed(2)} (first period)
              to ${rec.forward_curve.at(-1).toFixed(2)} (last)
            </p>
          )}

          <Slider
            disabled={params.use_live_curve}
            label="Forward Price"
            value={params.forward_price}
            min={30}
            max={160}
            step={1}
            fmt={v => `$${v}/bbl`}
            onChange={v => handleSliderChange('forward_price', v)}
          />

          <Slider
            disabled={params.use_live_curve}
            label="Curve Shape"
            value={params.forward_carry}
            min={-0.2}
            max={0.2}
            step={0.01}
            fmt={v =>
              v > 0.001 ? `contango +${Math.round(v * 100)}%` :
              v < -0.001 ? `backwardation ${Math.round(v * 100)}%` :
              'flat'
            }
            onChange={v => handleSliderChange('forward_carry', v)}
          />

          <Slider
            label={`Exposure (bbl/${params.frequency === 'D' ? 'day' : params.frequency === 'W' ? 'wk' : 'mo'})`}
            value={params.barrels_per_period}
            min={10000}
            max={500000}
            step={10000}
            fmt={v => `${fmtK(v)} bbl`}
            onChange={v => handleSliderChange('barrels_per_period', v)}
          />

          <Slider
            label={
              params.frequency === 'D' ? 'Horizon (days)' :
              params.frequency === 'W' ? 'Horizon (weeks)' :
              'Horizon (months)'
            }
            value={params.horizon}
            min={params.frequency === 'D' ? 5 : 1}
            max={params.frequency === 'D' ? 60 : params.frequency === 'W' ? 52 : 24}
            step={1}
            fmt={v =>
              params.frequency === 'D' ? `${v} d` :
              params.frequency === 'W' ? `${v} wk` :
              `${v} mo`
            }
            onChange={v => handleSliderChange('horizon', v)}
          />

          <div className="sidebar-section-title" style={{ marginTop: 4 }}>
            Risk Controls
          </div>

          <Slider
            label="Max Hedge %"
            value={params.max_hedge}
            min={0}
            max={1}
            step={0.05}
            fmt={fmtPct}
            onChange={v => handleSliderChange('max_hedge', v)}
          />

          <Slider
            label="CVaR Weight"
            value={params.cvar_weight}
            min={0}
            max={5}
            step={0.25}
            fmt={v => `${v}×`}
            onChange={v => handleSliderChange('cvar_weight', v)}
          />

          <Slider
            label="Opportunity Weight"
            value={params.opportunity_weight}
            min={0}
            max={5}
            step={0.25}
            fmt={v => `${v}×`}
            onChange={v => handleSliderChange('opportunity_weight', v)}
          />

          <Slider
            label="Execution Weight"
            value={params.execution_weight}
            min={0}
            max={5}
            step={0.25}
            fmt={v => `${v}×`}
            onChange={v => handleSliderChange('execution_weight', v)}
          />

          <div className="sidebar-section-title" style={{ marginTop: 4 }}>
            Frequency
          </div>

          <div className="model-toggle">
            {[
              { key: 'D', label: 'Daily' },
              { key: 'W', label: 'Weekly' },
              { key: 'M', label: 'Monthly' },
            ].map(({ key, label }) => (
              <div
                key={key}
                className={`model-option ${params.frequency === key ? 'active' : ''}`}
                onClick={() => handleFrequencyChange(key)}
              >
                <div className="model-dot" />
                {label}
              </div>
            ))}
          </div>

          <div className="sidebar-section-title" style={{ marginTop: 4 }}>
            Model
          </div>

          <div className="model-toggle">
            {[
              { key: 'har-garch', label: 'HAR + GARCH', monthlyOnly: true },
              { key: 'har', label: 'HAR Volatility', monthlyOnly: true },
              { key: 'student-t', label: 'GBM Student-t', monthlyOnly: false },
            ].map(({ key, label, monthlyOnly }) => {
              const disabled = monthlyOnly && params.frequency !== 'M'
              return (
                <div
                  key={key}
                  className={`model-option ${params.model === key ? 'active' : ''} ${disabled ? 'disabled' : ''}`}
                  onClick={() => !disabled && handleModelChange(key)}
                  title={disabled ? 'Only available for monthly frequency' : undefined}
                >
                  <div className="model-dot" />
                  {label}
                  {monthlyOnly && <span className="model-badge">M only</span>}
                </div>
              )
            })}
          </div>

          <div className="sidebar-footer">
            <div className="run-config-box">
              paths: <span>{params.n_paths.toLocaleString()}</span>
              <br />
              freq: <span>{{ D: 'Daily', W: 'Weekly', M: 'Monthly' }[params.frequency]}</span>
              <br />
              seed: <span>42</span>
              <br />
              model: <span>{rec?.model_name ?? params.model}</span>
              <br />
              strategy: <span>{rec?.selected_strategy_type ?? '—'}</span>
            </div>

            <button
              className="btn-primary"
              onClick={() => runAll(params)}
              disabled={loading}
            >
              {loading ? '⏳ Running…' : '▶  Run Model'}
            </button>
          </div>
        </aside>
      </div>
    </div>
  )
}