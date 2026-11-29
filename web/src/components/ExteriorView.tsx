import React from 'react';
import { Download, Compass, Activity, Layers, Target } from 'lucide-react';
import type {
  CompareResult,
  FieldToolsResult,
  SolveResult,
} from '../engine/types';
import { StabilityYawChart, TrajectoryChart } from './Charts';

interface Props {
  solve: SolveResult | null;
  compare: CompareResult | null;
  fieldTools: FieldToolsResult | null;
  moverMph: number;
  setMoverMph: (v: number) => void;
  moverAngle: number;
  setMoverAngle: (v: number) => void;
  dangerTargetIn: number;
  setDangerTargetIn: (v: number) => void;
}

export const ExteriorView: React.FC<Props> = ({
  solve,
  compare,
  fieldTools,
  moverMph,
  setMoverMph,
  moverAngle,
  setMoverAngle,
  dangerTargetIn,
  setDangerTargetIn,
}) => {
  if (!solve) {
    return (
      <div className="panel">
        <div className="panel-title">Initializing Rust 6DOF WebAssembly Engine...</div>
      </div>
    );
  }

  const end = solve.points[solve.points.length - 1];

  const exportCsv = () => {
    const header =
      'yd,vel_fps,mach,energy_ftlb,drop_in,elev_mrad,turret_mrad,elev_moa,drift_in,drift_mrad,tof_s,yaw_deg,sg,sd,murphy\n';
    const rows = solve.points
      .map(
        (p) =>
          `${p.yd},${p.vel_fps},${p.mach},${p.energy_ftlb},${p.drop_in},${p.elev_mrad},${p.turret_mrad},${p.elev_moa},${p.drift_in},${p.drift_mrad},${p.tof_s},${p.yaw_deg},${p.sg},${p.sd},${p.murphy}`
      )
      .join('\n');
    const blob = new Blob([header + rows], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `dope-${solve.mode.toLowerCase()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <>
      {/* Top KPI Ribbon */}
      <div className="kpi-grid">
        <div className="kpi-card" style={{ '--accent': 'var(--indigo)' } as React.CSSProperties}>
          <span className="kpi-label">Turret Dial @ {end.yd.toFixed(0)} yd</span>
          <span className="kpi-value">{end.turret_mrad.toFixed(2)} MRAD</span>
          <span className="kpi-sub">
            {end.elev_moa.toFixed(2)} MOA · Drop {end.drop_in.toFixed(1)}&quot;
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--orange)' } as React.CSSProperties}>
          <span className="kpi-label">Total Drift (Wind + Spin)</span>
          <span className="kpi-value">
            {end.drift_mrad >= 0 ? '+' : ''}
            {end.drift_mrad.toFixed(2)} MRAD
          </span>
          <span className="kpi-sub">
            {end.drift_in >= 0 ? '+' : ''}
            {end.drift_in.toFixed(1)}&quot; · ToF {end.tof_s.toFixed(3)} s
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--cyan)' } as React.CSSProperties}>
          <span className="kpi-label">Terminal Velocity &amp; Transonic</span>
          <span className="kpi-value">{end.vel_fps.toFixed(0)} fps</span>
          <span className="kpi-sub">
            Mach {end.mach.toFixed(2)} ·{' '}
            {solve.transonic_yd ? `M1.2 @ ${solve.transonic_yd.toFixed(0)} yd` : 'Supersonic full path'}
          </span>
        </div>

        <div
          className="kpi-card"
          style={
            {
              '--accent': end.stable ? 'var(--emerald)' : 'var(--rose)',
            } as React.CSSProperties
          }
        >
          <span className="kpi-label">6DOF Stability &amp; Yaw</span>
          <span className="kpi-value">
            Sg {end.sg.toFixed(2)} · Sd {end.sd.toFixed(2)}
          </span>
          <span className="kpi-sub">
            Max Yaw {solve.max_yaw_deg.toFixed(3)}° · {end.stable ? 'Dynamically Stable' : 'Transonic Alert!'}
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': '#a855f7' } as React.CSSProperties}>
          <span className="kpi-label">Dual-AD Sensitivity &amp; Mirage</span>
          <span className="kpi-value">
            {solve.sens_mv_in_per_10fps >= 0 ? '+' : ''}
            {solve.sens_mv_in_per_10fps.toFixed(1)}&quot;
            <span style={{ fontSize: 12, color: '#94a3b8' }}> /10fps</span>
          </span>
          <span className="kpi-sub">
            Drag {solve.sens_drag_in_per_pct.toFixed(1)}&quot;/% · Mirage {solve.mirage_mrad >= 0 ? '+' : ''}
            {solve.mirage_mrad.toFixed(2)} MRAD
          </span>
        </div>
      </div>

      {/* Dual Interactive Telemetry Charts */}
      <div className="panel-grid-2">
        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <Activity size={16} color="#635BFF" />
                Trajectory Drop &amp; Cross-Range Drift
              </div>
              <div className="panel-subtitle">
                Apex {solve.apex_in.toFixed(1)}&quot; @ {solve.apex_yd.toFixed(0)} yd · DA{' '}
                {solve.density_altitude_ft.toFixed(0)} ft · ρ {solve.air_density.toFixed(4)} kg/m³
              </div>
            </div>
            <div className="chart-legend">
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: '#635BFF' }} />
                Drop (&quot;)
              </span>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: '#FF6B2B' }} />
                Drift (&quot;)
              </span>
            </div>
          </div>
          <TrajectoryChart
            points={solve.points}
            transonicYd={solve.transonic_yd}
            subsonicYd={solve.subsonic_yd}
          />
        </div>

        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <Compass size={16} color="#00D4FF" />
                6DOF Epicyclic Yaw &amp; Murphy Dynamic Stability
              </div>
              <div className="panel-subtitle">
                2D Zero: Elev {solve.zero_elev_mrad.toFixed(3)} / Wind {solve.zero_wind_mrad.toFixed(4)} MRAD ·{' '}
                {solve.ode_steps.toLocaleString()} Tsit5 steps
              </div>
            </div>
            <div className="chart-legend">
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: '#00D4FF' }} />
                Total Yaw (°)
              </span>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: '#10B981' }} />
                Murphy Margin
              </span>
            </div>
          </div>
          <StabilityYawChart points={solve.points} />
        </div>
      </div>

      {/* Solver Fidelity Comparison + Precision Field Tools */}
      <div className="panel-grid-2">
        {compare && (
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <Layers size={16} color="#FF6B2B" />
                3DOF vs STANAG 4355 4DOF vs Non-Rolling 6DOF
              </div>
              <span className="badge orange">@ {compare.max_yd} yd</span>
            </div>
            <div className="table-wrap">
              <table className="dope-table compact">
                <thead>
                  <tr>
                    <th>Solver</th>
                    <th>Drop&quot;</th>
                    <th>MRAD</th>
                    <th>Drift&quot;</th>
                    <th>Yaw°</th>
                    <th>Steps</th>
                  </tr>
                </thead>
                <tbody>
                  {compare.solvers.map((row) => (
                    <tr key={row.name}>
                      <td style={{ fontFamily: 'var(--font-sans)', fontWeight: 500 }}>
                        {row.name.replace(' Point Mass', '').replace(' (STANAG 4355)', '').replace(' Non-Rolling', '')}
                      </td>
                      <td>{row.drop_in.toFixed(1)}</td>
                      <td style={{ color: '#a5a0ff' }}>{row.elev_mrad.toFixed(2)}</td>
                      <td style={{ color: '#ff9c70' }}>{row.drift_in.toFixed(1)}</td>
                      <td style={{ color: '#67e8f9' }}>{row.max_yaw_deg.toFixed(2)}</td>
                      <td style={{ color: '#94a3b8' }}>{row.ode_steps.toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {compare.solvers.length >= 3 && (
              <div className="mono" style={{ fontSize: 11.5, color: '#94a3b8' }}>
                6DOF vs 3DOF Delta: Vertical (Aero Jump + Yaw Drag){' '}
                <strong style={{ color: '#f1f5f9' }}>
                  {(compare.solvers[2].drop_in - compare.solvers[0].drop_in >= 0 ? '+' : '') +
                    (compare.solvers[2].drop_in - compare.solvers[0].drop_in).toFixed(2)}
                  &quot;
                </strong>{' '}
                · Horizontal (Spin Drift){' '}
                <strong style={{ color: '#ff9c70' }}>
                  {(compare.solvers[2].drift_in - compare.solvers[0].drift_in >= 0 ? '+' : '') +
                    (compare.solvers[2].drift_in - compare.solvers[0].drift_in).toFixed(2)}
                  &quot;
                </strong>
              </div>
            )}
          </div>
        )}

        {fieldTools && (
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <Target size={16} color="#10B981" />
                Moving Target Lead, Danger Space &amp; MPBR
              </div>
              <span className="badge emerald">Field Tools</span>
            </div>
            <div className="field-grid" style={{ gridTemplateColumns: '1fr 1fr 1fr' }}>
              <div className="field">
                <label>Mover (mph)</label>
                <input
                  type="number"
                  step="0.5"
                  value={moverMph}
                  onChange={(e) => setMoverMph(parseFloat(e.target.value) || 0)}
                />
              </div>
              <div className="field">
                <label>Crossing (°)</label>
                <input
                  type="number"
                  step="15"
                  value={moverAngle}
                  onChange={(e) => setMoverAngle(parseFloat(e.target.value) || 90)}
                />
              </div>
              <div className="field">
                <label>Target Ht (&quot;)</label>
                <input
                  type="number"
                  step="2"
                  value={dangerTargetIn}
                  onChange={(e) => setDangerTargetIn(parseFloat(e.target.value) || 18)}
                />
              </div>
            </div>
            <div className="kpi-grid" style={{ gridTemplateColumns: 'repeat(3, 1fr)' }}>
              <div className="kpi-card" style={{ padding: '10px 12px', '--accent': 'var(--cyan)' } as React.CSSProperties}>
                <span className="kpi-label">Mover Lead</span>
                <span className="kpi-value" style={{ fontSize: 17 }}>
                  {fieldTools.mover.lead_mrad.toFixed(2)} MRAD
                </span>
                <span className="kpi-sub">
                  {fieldTools.mover.lead_in.toFixed(1)}&quot; · {fieldTools.mover.tof_s.toFixed(2)}s
                </span>
              </div>
              <div className="kpi-card" style={{ padding: '10px 12px', '--accent': 'var(--indigo)' } as React.CSSProperties}>
                <span className="kpi-label">Danger Space</span>
                <span className="kpi-value" style={{ fontSize: 17 }}>
                  {fieldTools.danger_space.total_yd.toFixed(0)} yd
                </span>
                <span className="kpi-sub">
                  {fieldTools.danger_space.near_yd.toFixed(0)}–{fieldTools.danger_space.far_yd.toFixed(0)} yd
                </span>
              </div>
              <div className="kpi-card" style={{ padding: '10px 12px', '--accent': 'var(--emerald)' } as React.CSSProperties}>
                <span className="kpi-label">8&quot; MPBR</span>
                <span className="kpi-value" style={{ fontSize: 17 }}>
                  {fieldTools.mpbr.mpbr_yd.toFixed(0)} yd
                </span>
                <span className="kpi-sub">Zero @ {fieldTools.mpbr.zero_yd.toFixed(0)} yd</span>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Full DOPE Table */}
      <div className="panel">
        <div className="panel-header">
          <div>
            <div className="panel-title">Ballistic DOPE Card — {solve.label}</div>
            <div className="panel-subtitle">
              Tier: {solve.tier} · Highlighted rows indicate transonic / subsonic regime (Mach ≤ 1.2)
            </div>
          </div>
          <button className="btn" onClick={exportCsv}>
            <Download size={14} /> Export CSV
          </button>
        </div>
        <div className="table-wrap" style={{ maxHeight: 380, overflowY: 'auto' }}>
          <table className="dope-table">
            <thead>
              <tr>
                <th>Yd</th>
                <th>Vel (fps)</th>
                <th>Mach</th>
                <th>Ft-Lb</th>
                <th>Drop&quot;</th>
                <th>Turret MRAD</th>
                <th>MOA</th>
                <th>Drift&quot;</th>
                <th>Wind MRAD</th>
                <th>ToF (s)</th>
                <th>Yaw°</th>
                <th>Sg</th>
                <th>Sd</th>
              </tr>
            </thead>
            <tbody>
              {solve.points.map((p) => (
                <tr key={p.yd} className={p.mach <= 1.2 ? 'transonic-row' : undefined}>
                  <td style={{ fontWeight: 600 }}>{p.yd.toFixed(0)}</td>
                  <td>{p.vel_fps.toFixed(1)}</td>
                  <td style={{ color: p.mach <= 1.2 ? '#ff9c70' : '#67e8f9' }}>{p.mach.toFixed(2)}</td>
                  <td>{p.energy_ftlb.toFixed(0)}</td>
                  <td>{p.drop_in.toFixed(1)}</td>
                  <td style={{ color: '#a5a0ff', fontWeight: 600 }}>{p.turret_mrad.toFixed(2)}</td>
                  <td>{p.elev_moa.toFixed(2)}</td>
                  <td>{p.drift_in >= 0 ? `+${p.drift_in.toFixed(1)}` : p.drift_in.toFixed(1)}</td>
                  <td style={{ color: '#ff9c70' }}>{p.drift_mrad.toFixed(2)}</td>
                  <td>{p.tof_s.toFixed(3)}</td>
                  <td>{p.yaw_deg.toFixed(3)}</td>
                  <td>{p.sg.toFixed(2)}</td>
                  <td style={{ color: p.stable ? '#6ee7b7' : '#fda4af' }}>
                    {p.sd.toFixed(2)}
                    {!p.stable ? '!' : ''}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
};
