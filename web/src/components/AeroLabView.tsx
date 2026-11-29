import React, { useEffect, useState } from 'react';
import { Cpu, Layers } from 'lucide-react';
import { engine } from '../engine/bridge';
import type { SurrogateResult } from '../engine/types';
import { SurrogateDragChart } from './Charts';

interface Props {
  onLatency: (ms: number) => void;
}

export const AeroLabView: React.FC<Props> = ({ onLatency }) => {
  const [ld, setLd] = useState(4.23);
  const [lnd, setLnd] = useState(2.18);
  const [lbtd, setLbtd] = useState(0.6);
  const [dbd, setDbd] = useState(0.84);
  const [dmd, setDmd] = useState(0.14);
  const [rtr, setRtr] = useState(0.75);
  const [gpBump, setGpBump] = useState(0.025);
  const [data, setData] = useState<SurrogateResult | null>(null);

  useEffect(() => {
    const t = setTimeout(() => {
      engine
        .exec<SurrogateResult>({
          op: 'surrogate',
          l_d: ld,
          ln_d: lnd,
          lbt_d: lbtd,
          db_d: dbd,
          dm_d: dmd,
          rt_r: rtr,
          gp_bump: gpBump,
        })
        .then((res) => {
          setData(res);
          if (res.elapsedMs !== undefined) onLatency(res.elapsedMs);
        });
    }, 80);
    return () => clearTimeout(t);
  }, [ld, lnd, lbtd, dbd, dmd, rtr, gpBump, onLatency]);

  const m20 = data?.curves.find((c) => Math.abs(c.mach - 2.1) < 0.15) ?? data?.curves[data.curves.length - 1];
  const m105 = data?.curves.find((c) => Math.abs(c.mach - 1.05) < 0.05) ?? data?.curves[6];

  return (
    <>
      <div className="kpi-grid">
        <div className="kpi-card" style={{ '--accent': 'var(--indigo)' } as React.CSSProperties}>
          <span className="kpi-label">Embedded Surrogate</span>
          <span className="kpi-value" style={{ fontSize: 17 }}>
            {data ? `PINN v2 (9→${data.hidden}→${data.hidden}→5)` : '—'}
          </span>
          <span className="kpi-sub">84–92% held-out RMSE reduction vs McDrag</span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--orange)' } as React.CSSProperties}>
          <span className="kpi-label">Transonic Peak (M 1.05)</span>
          <span className="kpi-value">{m105 ? m105.pinn_cd.toFixed(3) : '—'}</span>
          <span className="kpi-sub">
            {m105 ? `McDrag ${m105.mcdrag.toFixed(3)} · G7 ${m105.g7_cd.toFixed(3)}` : ''}
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--cyan)' } as React.CSSProperties}>
          <span className="kpi-label">Supersonic Cd (M 2.1)</span>
          <span className="kpi-value">{m20 ? m20.pinn_cd.toFixed(3) : '—'}</span>
          <span className="kpi-sub">
            {m20 ? `Head ${m20.cd_head.toFixed(3)} + Base ${m20.cd_base.toFixed(3)}` : ''}
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--emerald)' } as React.CSSProperties}>
          <span className="kpi-label">Boattail Angle</span>
          <span className="kpi-value">{data ? `${data.bt_deg.toFixed(1)}°` : '—'}</span>
          <span className="kpi-sub">
            {data && data.bt_deg > 11 ? 'Steep BT: heightened transonic Magnus' : 'Optimal 7°–9° low-drag BT'}
          </span>
        </div>
      </div>

      <div className="panel-grid-2">
        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <Cpu size={16} color="#635BFF" />
                Gray-Box PINN v2 + Online GP Cd(M)
              </div>
              <div className="panel-subtitle">
                Live drag curve comparing ARBRL McDrag, CFD-trained PINN v2, BRL G7, and Doppler-updated RBF Gaussian Process (±1σ band)
              </div>
            </div>
            <span className="badge indigo">11.2 KB Embedded Weights</span>
          </div>

          {data && <SurrogateDragChart curves={data.curves} />}

          <div className="chart-legend">
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#635BFF' }} />
              PINN v2 (CFD-trained)
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#FF6B2B' }} />
              ARBRL McDrag Baseline
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#10B981' }} />
              Online GP Posterior (±1σ)
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#94A3B8' }} />
              BRL G7 Reference
            </span>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <Layers size={16} color="#00D4FF" />
                6D Projectile Geometry &amp; Doppler GP Controls
              </div>
              <div className="panel-subtitle">
                Sweep projectile fineness, ogive tangent ratio, boattail, and meplat to inspect real-time aerodynamic derivatives
              </div>
            </div>
          </div>

          <div className="field-grid">
            <div className="field">
              <label>
                <span>Total Length (L/d)</span>
                <span className="mono">{ld.toFixed(2)} cal</span>
              </label>
              <input type="range" min={3.2} max={5.8} step={0.05} value={ld} onChange={(e) => setLd(+e.target.value)} />
            </div>

            <div className="field">
              <label>
                <span>Nose Length (Ln/d)</span>
                <span className="mono">{lnd.toFixed(2)} cal</span>
              </label>
              <input type="range" min={1.4} max={3.2} step={0.05} value={lnd} onChange={(e) => setLnd(+e.target.value)} />
            </div>

            <div className="field">
              <label>
                <span>Boattail Length (Lbt/d)</span>
                <span className="mono">{lbtd.toFixed(2)} cal</span>
              </label>
              <input type="range" min={0} max={1.0} step={0.05} value={lbtd} onChange={(e) => setLbtd(+e.target.value)} />
            </div>

            <div className="field">
              <label>
                <span>Base Diameter (db/d)</span>
                <span className="mono">{dbd.toFixed(2)}</span>
              </label>
              <input type="range" min={0.72} max={1.0} step={0.01} value={dbd} onChange={(e) => setDbd(+e.target.value)} />
            </div>

            <div className="field">
              <label>
                <span>Meplat Ratio (dm/d)</span>
                <span className="mono">{dmd.toFixed(2)}</span>
              </label>
              <input type="range" min={0.05} max={0.28} step={0.01} value={dmd} onChange={(e) => setDmd(+e.target.value)} />
            </div>

            <div className="field">
              <label>
                <span>Ogive Rt/R (1=Tangent)</span>
                <span className="mono">{rtr.toFixed(2)}</span>
              </label>
              <input type="range" min={0.4} max={1.0} step={0.05} value={rtr} onChange={(e) => setRtr(+e.target.value)} />
            </div>
          </div>

          <div className="field">
            <label>
              <span>Simulated Doppler Transonic ΔCd (Online GP Learning)</span>
              <span className="mono">{gpBump >= 0 ? `+${gpBump.toFixed(3)}` : gpBump.toFixed(3)}</span>
            </label>
            <input type="range" min={-0.04} max={0.06} step={0.005} value={gpBump} onChange={(e) => setGpBump(+e.target.value)} />
          </div>
        </div>
      </div>

      {/* Component breakdown & 6DOF derivatives table */}
      {data && (
        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">Aerodynamic Derivatives &amp; McDrag Component Breakdown</div>
              <div className="panel-subtitle">
                PINN v2 5-output aerodynamic derivatives (Cd0, CLα, CMα, CMq+CMα̇, CMpα) across subsonic, transonic, and supersonic Mach
              </div>
            </div>
          </div>
          <div className="table-wrap">
            <table className="dope-table">
              <thead>
                <tr>
                  <th>Mach</th>
                  <th>McDrag Cd</th>
                  <th>PINN v2 Cd</th>
                  <th>GP Cd (±1σ)</th>
                  <th>Head</th>
                  <th>Skin Fric</th>
                  <th>Boattail</th>
                  <th>Base</th>
                  <th>CLα</th>
                  <th>CMα</th>
                  <th>CMq</th>
                  <th>CMpα</th>
                </tr>
              </thead>
              <tbody>
                {data.curves.map((c) => (
                  <tr key={c.mach} className={c.mach >= 0.9 && c.mach <= 1.2 ? 'transonic-row' : undefined}>
                    <td>M {c.mach.toFixed(2)}</td>
                    <td>{c.mcdrag.toFixed(4)}</td>
                    <td style={{ color: '#a5a0ff', fontWeight: 600 }}>{c.pinn_cd.toFixed(4)}</td>
                    <td style={{ color: '#6ee7b7' }}>
                      {c.gp_cd.toFixed(4)} <span style={{ color: '#64748b' }}>±{c.gp_sigma.toFixed(3)}</span>
                    </td>
                    <td>{c.cd_head.toFixed(4)}</td>
                    <td>{c.cd_sf.toFixed(4)}</td>
                    <td>{c.cd_bt.toFixed(4)}</td>
                    <td>{c.cd_base.toFixed(4)}</td>
                    <td>{c.cl_a.toFixed(2)}</td>
                    <td>{c.cm_a.toFixed(2)}</td>
                    <td>{c.cm_q.toFixed(2)}</td>
                    <td style={{ color: c.cm_pa < -0.15 ? '#fda4af' : '#cbd5e1' }}>{c.cm_pa.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
};
