import React, { useEffect, useState } from 'react';
import { RefreshCw, Sliders, Sparkles } from 'lucide-react';
import { engine } from '../engine/bridge';
import type { TruingResult } from '../engine/types';

interface Props {
  onLatency: (ms: number) => void;
}

export const TruingView: React.FC<Props> = ({ onLatency }) => {
  const [mvDelta, setMvDelta] = useState(25);
  const [tempSens, setTempSens] = useState(0.35);
  const [tracking, setTracking] = useState(1.022);
  const [aff, setAff] = useState(1.03);
  const [result, setResult] = useState<TruingResult | null>(null);
  const [busy, setBusy] = useState(false);

  const runTruing = () => {
    setBusy(true);
    engine
      .exec<TruingResult>({
        op: 'truing',
        true_mv_delta_fps: mvDelta,
        true_temp_sens: tempSens,
        true_tracking: tracking,
        true_aff: aff,
      })
      .then((res) => {
        setResult(res);
        if (res.elapsedMs !== undefined) onLatency(res.elapsedMs);
      })
      .finally(() => setBusy(false));
  };

  useEffect(() => {
    const t = setTimeout(runTruing, 160);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mvDelta, tempSens, tracking, aff]);

  const rows = result
    ? [
        {
          param: 'Ref MV (@21°C)',
          unit: 'fps',
          fit: result.mv_fit_fps,
          sigma: result.mv_sigma_fps,
          truth: result.mv_truth_fps,
          fmt: (v: number) => v.toFixed(1),
        },
        {
          param: 'Temp Sens.',
          unit: 'm/s/°C',
          fit: result.temp_fit,
          sigma: result.temp_sigma,
          truth: result.temp_truth,
          fmt: (v: number) => v.toFixed(3),
        },
        {
          param: 'Scope Tracking',
          unit: '×',
          fit: result.tracking_fit,
          sigma: result.tracking_sigma,
          truth: result.tracking_truth,
          fmt: (v: number) => v.toFixed(4),
        },
        {
          param: 'Axial Form (AFF)',
          unit: '×',
          fit: result.aff_fit,
          sigma: result.aff_sigma,
          truth: result.aff_truth,
          fmt: (v: number) => v.toFixed(4),
        },
      ]
    : [];

  return (
    <>
      <div className="kpi-grid">
        <div className="kpi-card" style={{ '--accent': 'var(--rose)' } as React.CSSProperties}>
          <span className="kpi-label">Pre-Truing RMSE</span>
          <span className="kpi-value">{result ? `${result.rmse_before_in.toFixed(2)}"` : '—'}</span>
          <span className="kpi-sub">6 multi-temp shots (0°C &amp; 35°C)</span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--emerald)' } as React.CSSProperties}>
          <span className="kpi-label">Post-Truing RMSE</span>
          <span className="kpi-value">{result ? `${result.rmse_after_in.toFixed(3)}"` : '—'}</span>
          <span className="kpi-sub">
            {result ? `Converged in ${result.iterations} Gauss-Newton iters` : 'Solving MAP…'}
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--indigo)' } as React.CSSProperties}>
          <span className="kpi-label">Recovered Tracking</span>
          <span className="kpi-value">{result ? `${(result.tracking_fit * 100).toFixed(2)}%` : '—'}</span>
          <span className="kpi-sub">
            {result ? `Truth ${(result.tracking_truth * 100).toFixed(2)}% ± ${(result.tracking_sigma * 100).toFixed(2)}%` : ''}
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--cyan)' } as React.CSSProperties}>
          <span className="kpi-label">Powder-Lot Chrono Fit</span>
          <span className="kpi-value">
            {result ? `${result.powder_rmse_after_fps.toFixed(2)} fps` : '—'}
          </span>
          <span className="kpi-sub">
            {result ? `Down from ${result.powder_rmse_before_fps.toFixed(1)} fps (${result.powder_iters} iters)` : ''}
          </span>
        </div>
      </div>

      <div className="panel-grid-2">
        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <Sliders size={16} color="#FF6B2B" />
                Inject Unknown Rifle &amp; Scope Errors
              </div>
              <div className="panel-subtitle">
                Synthesizes a 2-session range log (0°C winter @ 400–1000 yd &amp; 35°C summer @ 500–1100 yd) and tests blind 5-parameter Bayesian MAP recovery
              </div>
            </div>
            <button className="btn primary" onClick={runTruing} disabled={busy}>
              <RefreshCw size={13} />
              {busy ? 'Running…' : 'Re-run MAP'}
            </button>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="field">
              <label>
                <span>Hidden MV Offset vs Nominal</span>
                <span className="mono">{mvDelta >= 0 ? `+${mvDelta}` : mvDelta} fps</span>
              </label>
              <input type="range" min={-60} max={60} step={5} value={mvDelta} onChange={(e) => setMvDelta(+e.target.value)} />
            </div>

            <div className="field">
              <label>
                <span>Hidden Powder Temp Sensitivity</span>
                <span className="mono">{tempSens.toFixed(2)} m/s/°C</span>
              </label>
              <input type="range" min={0} max={0.8} step={0.05} value={tempSens} onChange={(e) => setTempSens(+e.target.value)} />
            </div>

            <div className="field">
              <label>
                <span>Hidden Scope Tracking Error</span>
                <span className="mono">{((tracking - 1) * 100).toFixed(1)}% ({tracking.toFixed(3)}×)</span>
              </label>
              <input type="range" min={0.95} max={1.06} step={0.002} value={tracking} onChange={(e) => setTracking(+e.target.value)} />
            </div>

            <div className="field">
              <label>
                <span>Hidden Axial Form Factor (Drag Scale)</span>
                <span className="mono">{aff.toFixed(3)}×</span>
              </label>
              <input type="range" min={0.92} max={1.08} step={0.005} value={aff} onChange={(e) => setAff(+e.target.value)} />
            </div>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <Sparkles size={16} color="#10B981" />
                Posterior Recovery &amp; Uncertainty
              </div>
              <div className="panel-subtitle">
                Joint Gauss-Newton MAP estimation with exact Hessian covariance (1σ)
              </div>
            </div>
            <span className="badge emerald">Multi-Session MAP</span>
          </div>

          <div className="table-wrap">
            <table className="dope-table compact">
              <thead>
                <tr>
                  <th>Param</th>
                  <th>MAP Fit</th>
                  <th style={{ textTransform: 'none' }}>±1σ</th>
                  <th>Truth</th>
                  <th>Err</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => {
                  const err = r.fit - r.truth;
                  const within = Math.abs(err) <= Math.max(r.sigma * 1.5, 1e-3);
                  return (
                    <tr key={r.param}>
                      <td style={{ color: '#f1f5f9', fontWeight: 500 }}>{r.param}</td>
                      <td style={{ color: '#a5a0ff' }}>
                        {r.fmt(r.fit)} <span style={{ color: '#64748b' }}>{r.unit}</span>
                      </td>
                      <td>±{r.fmt(r.sigma)}</td>
                      <td>{r.fmt(r.truth)}</td>
                      <td style={{ color: within ? '#6ee7b7' : '#fda4af' }}>
                        {err >= 0 ? '+' : ''}
                        {r.fmt(err)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="callout-warn" style={{ borderColor: 'rgba(99, 91, 255, 0.35)', background: 'rgba(99, 91, 255, 0.10)', color: '#c7d2fe' }}>
            <strong>Why multi-session truing matters:</strong> Single-session drop truing aliases scope tracking errors into MV or BC. Combining cold (0°C) and hot (35°C) sessions across 400–1100 yd breaks the collinearity and separates powder temperature sensitivity, mechanical scope tracking, MV, and drag form factor simultaneously.
          </div>
        </div>
      </div>
    </>
  );
};
