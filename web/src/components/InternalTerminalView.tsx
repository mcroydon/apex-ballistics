import React, { useEffect, useState } from 'react';
import { AlertTriangle, Flame, ShieldCheck, Target } from 'lucide-react';
import { engine } from '../engine/bridge';
import type { InternalResult, ShotParams, TerminalResult } from '../engine/types';
import { PressureCurveChart } from './Charts';

interface Props {
  params: ShotParams;
  onLatency: (ms: number) => void;
}

export const InternalTerminalView: React.FC<Props> = ({ params, onLatency }) => {
  // Internal ballistics controls
  const [chargeGr, setChargeGr] = useState(43.5);
  const [barrelIn, setBarrelIn] = useState(24);
  const [ammoTempC, setAmmoTempC] = useState(21);
  const [suppressorOz, setSuppressorOz] = useState(14);
  const [internal, setInternal] = useState<InternalResult | null>(null);

  // Terminal ballistics controls
  const [impactYd, setImpactYd] = useState(600);
  const [minExpFps, setMinExpFps] = useState(1800);
  const [plateMm, setPlateMm] = useState(9.525);
  const [plateBhn, setPlateBhn] = useState(500);
  const [terminal, setTerminal] = useState<TerminalResult | null>(null);

  useEffect(() => {
    const t = setTimeout(() => {
      engine
        .exec<InternalResult>({
          op: 'internal',
          charge_gr: chargeGr,
          barrel_in: barrelIn,
          ammo_temp_c: ammoTempC,
          suppressor_oz: suppressorOz,
        })
        .then((res) => {
          setInternal(res);
          if (res.elapsedMs !== undefined) onLatency(res.elapsedMs);
        });
    }, 100);
    return () => clearTimeout(t);
  }, [chargeGr, barrelIn, ammoTempC, suppressorOz, onLatency]);

  useEffect(() => {
    const t = setTimeout(() => {
      engine
        .exec<TerminalResult>({
          op: 'terminal',
          ...params,
          max_yd: impactYd,
          min_exp_fps: minExpFps,
          plate_mm: plateMm,
          plate_bhn: plateBhn,
        })
        .then((res) => setTerminal(res));
    }, 120);
    return () => clearTimeout(t);
  }, [params, impactYd, minExpFps, plateMm, plateBhn]);

  return (
    <>
      <div className="callout-warn" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <AlertTriangle size={18} style={{ flexShrink: 0, color: '#FF6B2B' }} />
        <span>
          <strong>Educational &amp; Research Physics Model Only:</strong> Internal ballistics uses lumped-parameter STANAG 4367 thermodynamics with generic reference propellant data. Never use simulated pressure curves in place of published reloading manuals or SAAMI/CIP load data.
        </span>
      </div>

      {/* Internal Ballistics + Barrel FEM Section */}
      <div className="kpi-grid">
        <div
          className="kpi-card"
          style={{ '--accent': internal?.exceeds_saami ? 'var(--rose)' : 'var(--orange)' } as React.CSSProperties}
        >
          <span className="kpi-label">Peak Chamber Pressure</span>
          <span className="kpi-value" style={{ color: internal?.exceeds_saami ? '#fda4af' : undefined }}>
            {internal ? `${(internal.peak_psi / 1000).toFixed(1)}k psi` : '—'}
          </span>
          <span className="kpi-sub">
            {internal
              ? internal.exceeds_saami
                ? `EXCEEDS SAAMI (${(internal.saami_limit_psi / 1000).toFixed(0)}k psi)`
                : `Peak @ ${internal.peak_time_ms.toFixed(2)} ms · ${internal.burnout_pct.toFixed(1)}% burn`
              : ''}
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--cyan)' } as React.CSSProperties}>
          <span className="kpi-label">Free-Flight Velocity</span>
          <span className="kpi-value">{internal ? `${internal.plume_mv_fps.toFixed(0)} fps` : '—'}</span>
          <span className="kpi-sub">
            {internal
              ? `Crown ${internal.crown_mv_fps.toFixed(0)} + ${internal.plume_boost_fps.toFixed(1)} fps plume`
              : ''}
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--indigo)' } as React.CSSProperties}>
          <span className="kpi-label">12-Elem Barrel FEM</span>
          <span className="kpi-value">{internal ? `${internal.mode1_hz.toFixed(1)} Hz` : '—'}</span>
          <span className="kpi-sub">
            {internal ? `Mode 2: ${internal.mode2_hz.toFixed(0)} Hz · Droop ${internal.droop_in.toFixed(4)}"` : ''}
          </span>
        </div>

        <div className="kpi-card" style={{ '--accent': 'var(--emerald)' } as React.CSSProperties}>
          <span className="kpi-label">Suppressor POI Shift</span>
          <span className="kpi-value">
            {internal ? `${internal.suppressor_poi_mrad.toFixed(2)} MRAD` : '—'}
          </span>
          <span className="kpi-sub">
            {internal
              ? `OBT offset ${internal.obt_offset_ms >= 0 ? '+' : ''}${internal.obt_offset_ms.toFixed(3)} ms`
              : ''}
          </span>
        </div>
      </div>

      <div className="panel-grid-2">
        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <Flame size={16} color="#FF6B2B" />
                STANAG 4367 Chamber Pressure &amp; Velocity
              </div>
              <div className="panel-subtitle">
                {internal ? `${internal.propellant} · ${internal.device} · Case fill ${internal.fill_pct.toFixed(1)}%` : ''}
              </div>
            </div>
            <span className={`badge ${internal?.exceeds_saami ? 'rose' : 'orange'}`}>
              {internal ? `Barrel time ${internal.barrel_time_ms.toFixed(3)} ms` : 'STANAG 4367'}
            </span>
          </div>

          {internal && <PressureCurveChart trace={internal.trace} saamiPsi={internal.saami_limit_psi} />}

          <div className="chart-legend">
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#FF6B2B' }} />
              Chamber Pressure (psi)
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#00D4FF' }} />
              In-Bore Velocity (fps)
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#F43F5E' }} />
              SAAMI 62k psi Limit
            </span>
          </div>

          <div className="field-grid" style={{ marginTop: 4 }}>
            <div className="field">
              <label>
                <span>Charge Weight</span>
                <span className="mono">{chargeGr.toFixed(1)} gr</span>
              </label>
              <input type="range" min={38} max={46.5} step={0.5} value={chargeGr} onChange={(e) => setChargeGr(+e.target.value)} />
            </div>
            <div className="field">
              <label>
                <span>Barrel Length</span>
                <span className="mono">{barrelIn.toFixed(0)} in</span>
              </label>
              <input type="range" min={16} max={30} step={1} value={barrelIn} onChange={(e) => setBarrelIn(+e.target.value)} />
            </div>
            <div className="field">
              <label>
                <span>Ammo Temperature</span>
                <span className="mono">{ammoTempC}°C</span>
              </label>
              <input type="range" min={-20} max={50} step={1} value={ammoTempC} onChange={(e) => setAmmoTempC(+e.target.value)} />
            </div>
            <div className="field">
              <label>
                <span>Muzzle Device Mass</span>
                <span className="mono">{suppressorOz} oz</span>
              </label>
              <input type="range" min={0} max={24} step={1} value={suppressorOz} onChange={(e) => setSuppressorOz(+e.target.value)} />
            </div>
          </div>
        </div>

        {/* Terminal Ballistics Panel */}
        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <Target size={16} color="#00D4FF" />
                Terminal Ballistics (Gelatin &amp; AR500 Steel)
              </div>
              <div className="panel-subtitle">
                Poncelet / Kneubuehl 10% ballistic gelatin &amp; ballistic steel V50 / pitting thresholds
              </div>
            </div>
            {terminal && (
              <span className={`badge ${terminal.reliable_expansion ? 'emerald' : 'rose'}`}>
                {terminal.reliable_expansion ? 'Expands' : 'Below Exp. Vel'}
              </span>
            )}
          </div>

          <div className="field-grid">
            <div className="field">
              <label>
                <span>Impact Range</span>
                <span className="mono">{impactYd} yd</span>
              </label>
              <input type="range" min={100} max={1500} step={50} value={impactYd} onChange={(e) => setImpactYd(+e.target.value)} />
            </div>
            <div className="field">
              <label>
                <span>Min Expansion Vel</span>
                <span className="mono">{minExpFps} fps</span>
              </label>
              <input type="range" min={1400} max={2200} step={50} value={minExpFps} onChange={(e) => setMinExpFps(+e.target.value)} />
            </div>
            <div className="field">
              <label>
                <span>Steel Plate Thickness</span>
                <span className="mono">{plateMm.toFixed(1)} mm</span>
              </label>
              <input type="range" min={6} max={16} step={0.5} value={plateMm} onChange={(e) => setPlateMm(+e.target.value)} />
            </div>
            <div className="field">
              <label>
                <span>Brinell Hardness</span>
                <span className="mono">{plateBhn} BHN</span>
              </label>
              <input type="range" min={360} max={550} step={10} value={plateBhn} onChange={(e) => setPlateBhn(+e.target.value)} />
            </div>
          </div>

          {terminal && (
            <div className="table-wrap">
              <table className="dope-table compact">
                <tbody>
                  <tr>
                    <td>Impact Velocity / Mach</td>
                    <td style={{ color: '#00D4FF' }}>
                      {terminal.vel_fps.toFixed(0)} fps (M {terminal.mach.toFixed(2)})
                    </td>
                  </tr>
                  <tr>
                    <td>Impact Kinetic Energy</td>
                    <td>
                      {terminal.energy_ftlb.toFixed(0)} ft-lb ({terminal.energy_j.toFixed(0)} J)
                    </td>
                  </tr>
                  <tr>
                    <td>10% Gelatin Penetration</td>
                    <td style={{ color: '#a5a0ff' }}>
                      {terminal.gel_pen_in.toFixed(1)}&quot; ({terminal.gel_pen_cm.toFixed(1)} cm)
                    </td>
                  </tr>
                  <tr>
                    <td>Temp Cavity / Max Dia</td>
                    <td>
                      {terminal.temp_cav_cm3.toFixed(0)} cm³ · Ø {terminal.max_cav_dia_cm.toFixed(1)} cm
                    </td>
                  </tr>
                  <tr>
                    <td>Peak Energy Transfer (dE/dx)</td>
                    <td>{terminal.peak_dedx_j_cm.toFixed(1)} J/cm</td>
                  </tr>
                  <tr>
                    <td>Steel Momentum / Est. V50</td>
                    <td>
                      {terminal.momentum_ns.toFixed(2)} N·s · V50 {terminal.v50_fps.toFixed(0)} fps
                    </td>
                  </tr>
                  <tr>
                    <td>AR500 Safety Check</td>
                    <td
                      style={{
                        color:
                          terminal.likely_perforates || terminal.ar500_pitting_risk
                            ? '#fda4af'
                            : '#6ee7b7',
                      }}
                    >
                      {terminal.likely_perforates
                        ? 'PERFORATION RISK'
                        : terminal.ar500_pitting_risk
                          ? 'SURFACE PITTING RISK (>2850 fps)'
                          : 'SAFE FOR AR500 TARGET'}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          )}

          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 11.5, color: '#94a3b8' }}>
            <ShieldCheck size={14} color="#10B981" />
            Impact speed computed live from your active sidebar projectile, MV, and atmosphere.
          </div>
        </div>
      </div>
    </>
  );
};
