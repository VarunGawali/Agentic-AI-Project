const LABELS = {
  staggered: 'Staggered',
  trigger: 'Trigger',
  volatility: 'Volatility',
  hybrid: 'Hybrid',
  cvar_lp: 'CVaR-LP (optimizer)',
  dp_optimal: 'DP-Optimal',
}

export default function CandidateTable({ candidates }) {
  if (!candidates?.length) return null

  const noHedge = candidates.find(c => c.strategy_type === 'staggered' && c.hedge_pct === 0)

  return (
    <div style={{ overflowX: 'auto' }}>
      <table className="candidates-table">
        <thead>
          <tr>
            <th>Strategy</th>
            <th>Hedge %</th>
            <th>E[Cost] ($M)</th>
            <th>CVaR 95 ($M)</th>
            <th>Score ($M)</th>
            <th>vs No Hedge ($M)</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          {candidates.map((c, i) => {
            const delta = noHedge ? (c.expected_cost - noHedge.expected_cost) : null
            return (
              <tr key={i} className={c.accepted ? 'winner' : ''}>
                <td>{LABELS[c.strategy_type] ?? c.strategy_type}</td>
                <td>{c.hedge_pct}%</td>
                <td>{c.expected_cost.toFixed(2)}</td>
                <td>{c.cvar.toFixed(2)}</td>
                <td>{c.blended.toFixed(2)}</td>
                <td>
                  {delta !== null
                    ? <span className={delta <= 0 ? 'savings-pos' : 'savings-neg'}>
                        {delta <= 0 ? '▼' : '▲'} {Math.abs(delta).toFixed(2)}
                      </span>
                    : '—'
                  }
                </td>
                <td>
                  {c.accepted && <span className="badge-winner">✓ CHOSEN</span>}
                  {c.within_premium === false && <span style={{ color: '#888' }}>over cost limit</span>}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <p style={{ fontSize: 11, color: '#888', margin: '8px 0 0' }}>
        Score is the optimizer's own objective: weighted cost and risk, plus a penalty for
        moving away from the target hedge. Lower is better.
      </p>
    </div>
  )
}