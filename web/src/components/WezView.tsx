import React, { useEffect, useState } from 'react';
import { Crosshair, RefreshCw, ShieldAlert } from 'lucide-react';
import { engine } from '../engine/bridge';
import type { ShotParams, WezResult } from '../engine/types';
import { WezTargetPlot } from './Charts';

const BAR_COLORS = ['#635BFF', '#FF6B2B', '#00D4FF', '#10B981', '#F59E0B', '#F43F5E'];

interface Props {
  params: ShotParams;
  onLatency: (ms: number) => void;
}

export const WezView: React.FC<Props> = ({ params, onLatency }) => {
  const [targetIn, setTargetIn] = useState(18);
  const [samples, setSamples] = useState(512);
  const [windSigma, setWindSigma] = useState(2.2);
  const [mvSigma, setMvSigma] = useState(10);
  const [rangeSigma, setRangeSigma] = useState(2);
  const [rifleSigma, setRifleSigma] = useState(0.25);
  const [dragSigma, setDragSigma] = useState(1.2);
  const [cantSigma, setCantSigma] = useState(0.5);
  const [windCorrM, setWindCorrM] = useState(180);
  const [windSwitchProb, setWindSwitchProb] = useState(0.15);

  const [wez, setWez] = useState<WezResult | null>(null);
  const [busy, setBusy] = useState(false);

  const runWez = () => {
    setBusy(true);
    engine
      .exec<WezResult>({
        op: 'wez',
        ...params,
        target_in: targetIn,
        samples,
        wind_sigma_mph: windSigma,
        mv_sigma_fps: mvSigma,
        range_sigma_yd: rangeSigma,
        rifle_sigma_moa: rifleSigma,
        drag_sigma_pct: dragSigma,
        cant_sigma_deg: cantSigma,
        wind_corr_m: windCorrM,
        wind_switch_prob: windSwitchProb,
      })
      .then((res) => {
        setWez(res);
        if (res.elapsedMs !== undefined) onLatency(res.elapsedMs);
      })
      .finally(() => setBusy(false));
  };

  useEffect(() => {
    const t = setTimeout(runWez, 150);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    params,
    targetIn,
    samples,
    windSigma,
    mvSigma,
    rangeSigma,
    rifleSigma,
    dragSigma,
    cantSigma,
    windCorrM,
    windSwitchProb,
  ]);

  const pHitColor =
    wez && wez.p_hit_pct >= 70
      ? 'var(--emerald)'
      : wez && wez.p_hit_pct >= 40
        ? 'var(--amber)'
        : 'var(--rose)';

  return (
    <>
      <div className="kpi-grid">
        <div className="kpi-card" style={{ '--accent': pHitColor } as React.CSSProperties}>
          <span className="kpi-label">Hit Probability P(Hit)</span>
          <span className="kpi-value">{wez ? `${wez.p_hit_pct.toFixed(1)}%` : '—'}</span>
          <span className="kpi-sub">
            {wez ? `${wez.hits} / ${wez.samples} QMC hits @ ${wez.range_yd} yd` : 'Running Halton QMC…'}
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--indigo)' } as React.CSSProperties}>
          <span className="kpi-label">CEP50 Radius</span>
          <span className="kpi-value">{wez ? `${wez.cep50_in.toFixed(1)}"` : '—'}</span>
          <span className="kpi-sub">
            {wez ? `Gong Ø ${wez.target_in.toFixed(0)}" (R = ${(wez.target_in / 2).toFixed(1)}")` : ''}
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--orange)' } as React.CSSProperties}>
          <span className="kpi-label">
            Horizontal <span style={{ textTransform: 'none' }}>1σ</span>
          </span>
          <span className="kpi-value">{wez ? `${wez.sigma_h_in.toFixed(1)}"` : '—'}</span>
          <span className="kpi-sub">
            {windCorrM > 1 ? `AR(1) Lc = ${windCorrM} m` : 'Uniform wind field'}
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--cyan)' } as React.CSSProperties}>
          <span className="kpi-label">
            Vertical <span style={{ textTransform: 'none' }}>1σ</span>
          </span>
          <span className="kpi-value">{wez ? `${wez.sigma_v_in.toFixed(1)}"` : '—'}</span>
          <span className="kpi-sub">
            {windSwitchProb > 0 ? `Bimodal switch ${(windSwitchProb * 100).toFixed(0)}%` : 'Unimodal wind'}
          </span>
        </div>
      </div>

      <div className="panel-grid-2">
        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <Crosshair size={16} color="#635BFF" />
                WEZ Target Impact Distribution
              </div>
              <div className="panel-subtitle">
                12D Halton Quasi-Monte Carlo with spatially correlated AR(1) wind &amp; bimodal switching
              </div>
            </div>
            <button className="btn" onClick={runWez} disabled={busy}>
              <RefreshCw size={13} />
              {busy ? 'Solving…' : 'Resample'}
            </button>
          </div>
          {wez && <WezTargetPlot wez={wez} />}
          <div className="chart-legend" style={{ justifyContent: 'center' }}>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#10B981' }} />
              Hit inside steel gong
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#F43F5E' }} />
              Miss outside target
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#FF6B2B' }} />
              1σ dispersion ellipse
            </span>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <ShieldAlert size={16} color="#FF6B2B" />
                Variance Error Budget
              </div>
              <div className="panel-subtitle">
                Consistent-variance decomposition of total impact dispersion
              </div>
            </div>
            <span className="badge orange">{wez ? `${wez.samples} QMC` : 'QMC'}</span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {wez?.error_budget.map((row, idx) => (
              <div className="bar-row" key={row.source}>
                <div className="bar-meta">
                  <span style={{ fontWeight: 500, color: '#e2e8f0' }}>{row.source}</span>
                  <span className="mono" style={{ color: '#cbd5e1' }}>
                    {row.share_pct.toFixed(1)}% &nbsp;
                    <span style={{ color: '#64748b' }}>
                      (V:{row.sigma_v_in.toFixed(1)}&quot; / H:{row.sigma_h_in.toFixed(1)}&quot;)
                    </span>
                  </span>
                </div>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{
                      width: `${Math.min(100, Math.max(1.5, row.share_pct))}%`,
                      background: BAR_COLORS[idx % BAR_COLORS.length],
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <div>
            <div className="panel-title">Stochastic Uncertainty Inputs (1σ)</div>
            <div className="panel-subtitle">
              Tune environmental, ammunition, and optical error sources to watch P(Hit) and the error budget shift live
            </div>
          </div>
          <span className="badge indigo">12D Halton Sequence</span>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(195px, 1fr))',
            gap: 14,
          }}
        >
          <div className="field">
            <label>
              <span>Target Gong Ø</span>
              <span className="mono">{targetIn}&quot;</span>
            </label>
            <input type="range" min={6} max={48} step={2} value={targetIn} onChange={(e) => setTargetIn(+e.target.value)} />
          </div>

          <div className="field">
            <label>
              <span>Wind Call 1σ</span>
              <span className="mono">{windSigma.toFixed(1)} mph</span>
            </label>
            <input type="range" min={0} max={8} step={0.2} value={windSigma} onChange={(e) => setWindSigma(+e.target.value)} />
          </div>

          <div className="field">
            <label>
              <span>Muzzle Velocity SD</span>
              <span className="mono">{mvSigma.toFixed(0)} fps</span>
            </label>
            <input type="range" min={2} max={35} step={1} value={mvSigma} onChange={(e) => setMvSigma(+e.target.value)} />
          </div>

          <div className="field">
            <label>
              <span>Laser Rangefinder 1σ</span>
              <span className="mono">{rangeSigma.toFixed(1)} yd</span>
            </label>
            <input type="range" min={0.5} max={15} step={0.5} value={rangeSigma} onChange={(e) => setRangeSigma(+e.target.value)} />
          </div>

          <div className="field">
            <label>
              <span>Rifle Precision 1σ</span>
              <span className="mono">{rifleSigma.toFixed(2)} MOA</span>
            </label>
            <input type="range" min={0.1} max={1.0} step={0.05} value={rifleSigma} onChange={(e) => setRifleSigma(+e.target.value)} />
          </div>

          <div className="field">
            <label>
              <span>Drag / BC 1σ</span>
              <span className="mono">{dragSigma.toFixed(1)}%</span>
            </label>
            <input type="range" min={0.2} max={4.0} step={0.1} value={dragSigma} onChange={(e) => setDragSigma(+e.target.value)} />
          </div>

          <div className="field">
            <label>
              <span>Rifle Cant 1σ</span>
              <span className="mono">{cantSigma.toFixed(1)}°</span>
            </label>
            <input type="range" min={0} max={3.0} step={0.1} value={cantSigma} onChange={(e) => setCantSigma(+e.target.value)} />
          </div>

          <div className="field">
            <label>
              <span>AR(1) Wind Corr Lc</span>
              <span className="mono">{windCorrM === 0 ? 'Off' : `${windCorrM} m`}</span>
            </label>
            <input type="range" min={0} max={500} step={20} value={windCorrM} onChange={(e) => setWindCorrM(+e.target.value)} />
          </div>

          <div className="field">
            <label>
              <span>Bimodal Canyon Switch</span>
              <span className="mono">{(windSwitchProb * 100).toFixed(0)}%</span>
            </label>
            <input type="range" min={0} max={0.45} step={0.05} value={windSwitchProb} onChange={(e) => setWindSwitchProb(+e.target.value)} />
          </div>

          <div className="field">
            <label>
              <span>QMC Samples</span>
              <span className="mono">{samples}</span>
            </label>
            <select value={samples} onChange={(e) => setSamples(+e.target.value)}>
              <option value={256}>256 (Fast)</option>
              <option value={512}>512 (Balanced)</option>
              <option value={1024}>1024 (High Precision)</option>
            </select>
          </div>
        </div>
      </div>
    </>
  );
};
