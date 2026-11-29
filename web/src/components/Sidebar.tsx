import React from 'react';
import { Compass, Crosshair, Gauge, Wind } from 'lucide-react';
import type { PresetSpec, ShotParams, SolverModeId, WindModeId } from '../engine/types';

interface Props {
  presets: PresetSpec[];
  params: ShotParams;
  onChange: (patch: Partial<ShotParams>) => void;
  onSelectPreset: (id: string) => void;
}

const SOLVER_MODES: { id: SolverModeId; label: string }[] = [
  { id: '3dof', label: '3DOF' },
  { id: '4dof', label: '4DOF' },
  { id: '6dof', label: '6DOF' },
  { id: 'rolling6dof', label: 'Roll6' },
];

const WIND_MODES: { id: WindModeId; label: string }[] = [
  { id: 'uniform', label: 'Uniform' },
  { id: 'canyon', label: 'Canyon' },
  { id: 'multizone', label: '3-Zone' },
];

function formatTier(tier?: string): string {
  if (!tier) return 'Tier 2';
  if (tier.includes('Tier0')) return 'Tier 0 · Drag';
  if (tier.includes('Tier1')) return 'Tier 1 · Synth';
  if (tier.includes('Tier2')) return 'Tier 2 · 6DOF';
  if (tier.includes('Tier3')) return 'Tier 3 · PINN';
  return tier;
}

export const Sidebar: React.FC<Props> = ({ presets, params, onChange, onSelectPreset }) => {
  const activePreset = presets.find((p) => p.id === params.preset);

  return (
    <aside className="sidebar">
      {/* Projectile & Solver */}
      <div className="sidebar-section">
        <div className="section-header">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Crosshair size={13} color="#635BFF" /> Projectile &amp; Solver
          </span>
          <span className="mono" style={{ color: '#a5a0ff', fontSize: 10 }}>
            {formatTier(activePreset?.tier)}
          </span>
        </div>

        <div className="field">
          <label>Preset / Cartridge</label>
          <select value={params.preset} onChange={(e) => onSelectPreset(e.target.value)}>
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
            <option value="custom">Custom Geometry + BC (PINN / McDrag)</option>
          </select>
        </div>

        {activePreset && (
          <div style={{ fontSize: 11, color: '#94a3b8', lineHeight: 1.4 }}>
            {activePreset.mass_gr.toFixed(0)} gr · Ø{activePreset.caliber_in.toFixed(3)}&quot; · L={activePreset.length_in.toFixed(2)}&quot;
          </div>
        )}

        {params.preset === 'custom' && (
          <div className="field-grid">
            <div className="field">
              <label>Mass (gr)</label>
              <input
                type="number"
                step={1}
                value={params.mass_gr}
                onChange={(e) => onChange({ mass_gr: +e.target.value })}
              />
            </div>
            <div className="field">
              <label>Caliber (in)</label>
              <input
                type="number"
                step={0.001}
                value={params.caliber_in}
                onChange={(e) => onChange({ caliber_in: +e.target.value })}
              />
            </div>
            <div className="field">
              <label>Length (in)</label>
              <input
                type="number"
                step={0.01}
                value={params.length_in}
                onChange={(e) => onChange({ length_in: +e.target.value })}
              />
            </div>
            <div className="field">
              <label>BC ({params.drag_fn.toUpperCase()})</label>
              <input
                type="number"
                step={0.005}
                value={params.bc}
                onChange={(e) => onChange({ bc: +e.target.value })}
              />
            </div>
            <label className="toggle-row" style={{ gridColumn: '1 / -1' }}>
              <span>Use Gray-Box PINN v2 Surrogate</span>
              <input
                type="checkbox"
                checked={params.use_pinn}
                onChange={(e) => onChange({ use_pinn: e.target.checked })}
              />
            </label>
          </div>
        )}

        <div className="field">
          <label>Equations of Motion</label>
          <div className="segmented">
            {SOLVER_MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                className={`seg-btn ${params.mode === m.id ? 'active' : ''}`}
                onClick={() => onChange({ mode: m.id })}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        {params.mode === 'rolling6dof' && (
          <div className="field-grid">
            <div className="field">
              <label>CG Offset (in)</label>
              <input
                type="number"
                step={0.0005}
                value={params.cg_offset_in}
                onChange={(e) => onChange({ cg_offset_in: +e.target.value })}
              />
            </div>
            <div className="field">
              <label>Trim CM0</label>
              <input
                type="number"
                step={0.0005}
                value={params.trim_cm0}
                onChange={(e) => onChange({ trim_cm0: +e.target.value })}
              />
            </div>
          </div>
        )}
      </div>

      {/* Rifle & Range */}
      <div className="sidebar-section">
        <div className="section-header">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Gauge size={13} color="#00D4FF" /> Rifle &amp; Range
          </span>
        </div>

        <div className="field-grid">
          <div className="field">
            <label>MV (fps)</label>
            <input
              type="number"
              step={10}
              value={params.mv_fps}
              onChange={(e) => onChange({ mv_fps: +e.target.value })}
            />
          </div>
          <div className="field">
            <label>Twist (1:in)</label>
            <input
              type="number"
              step={0.5}
              value={params.twist}
              onChange={(e) => onChange({ twist: +e.target.value })}
            />
          </div>
          <div className="field">
            <label>Zero (yd)</label>
            <input
              type="number"
              step={25}
              value={params.zero_yd}
              onChange={(e) => onChange({ zero_yd: +e.target.value })}
            />
          </div>
          <div className="field">
            <label>Max Range (yd)</label>
            <input
              type="number"
              step={100}
              min={200}
              max={3000}
              value={params.max_yd}
              onChange={(e) => onChange({ max_yd: +e.target.value })}
            />
          </div>
          <div className="field">
            <label>Sight Ht (in)</label>
            <input
              type="number"
              step={0.1}
              value={params.sight_height_in}
              onChange={(e) => onChange({ sight_height_in: +e.target.value })}
            />
          </div>
          <div className="field">
            <label>Scope Track</label>
            <input
              type="number"
              step={0.005}
              value={params.scope_tracking}
              onChange={(e) => onChange({ scope_tracking: +e.target.value })}
            />
          </div>
        </div>
      </div>

      {/* Wind Field */}
      <div className="sidebar-section">
        <div className="section-header">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Wind size={13} color="#FF6B2B" /> Wind Field
          </span>
        </div>

        <div className="segmented cols-3">
          {WIND_MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              className={`seg-btn ${params.wind_mode === m.id ? 'active' : ''}`}
              onClick={() => onChange({ wind_mode: m.id })}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="field-grid">
          <div className="field">
            <label>Speed (mph)</label>
            <input
              type="number"
              step={1}
              min={0}
              max={60}
              value={params.wind_mph}
              onChange={(e) => onChange({ wind_mph: +e.target.value })}
            />
          </div>
          <div className="field">
            <label>Clock (1–12)</label>
            <input
              type="number"
              step={1}
              min={1}
              max={12}
              value={params.wind_clock}
              onChange={(e) => onChange({ wind_clock: +e.target.value })}
            />
          </div>
        </div>

        {params.wind_mode === 'canyon' && (
          <div className="field">
            <label>
              <span>Canyon Depth</span>
              <span className="mono">{params.canyon_depth_m} m</span>
            </label>
            <input
              type="range"
              min={10}
              max={200}
              step={10}
              value={params.canyon_depth_m}
              onChange={(e) => onChange({ canyon_depth_m: +e.target.value })}
            />
          </div>
        )}
      </div>

      {/* Atmosphere & Geodesy */}
      <div className="sidebar-section">
        <div className="section-header">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Compass size={13} color="#10B981" /> Atmosphere &amp; Geodesy
          </span>
        </div>

        <div className="field-grid">
          <div className="field">
            <label>Temp (°F)</label>
            <input
              type="number"
              step={1}
              value={params.temp_f}
              onChange={(e) => onChange({ temp_f: +e.target.value })}
            />
          </div>
          <div className="field">
            <label>Press (inHg)</label>
            <input
              type="number"
              step={0.1}
              value={params.pressure_inhg}
              onChange={(e) => onChange({ pressure_inhg: +e.target.value })}
            />
          </div>
          <div className="field">
            <label>Humidity (%)</label>
            <input
              type="number"
              step={5}
              min={0}
              max={100}
              value={params.rh_pct}
              onChange={(e) => onChange({ rh_pct: +e.target.value })}
            />
          </div>
          <div className="field">
            <label>Mirage dT/dy</label>
            <input
              type="number"
              step={0.05}
              value={params.mirage_grad}
              onChange={(e) => onChange({ mirage_grad: +e.target.value })}
            />
          </div>
        </div>

        <label className="toggle-row">
          <span>Coriolis &amp; Eötvös</span>
          <input
            type="checkbox"
            checked={params.coriolis}
            onChange={(e) => onChange({ coriolis: e.target.checked })}
          />
        </label>

        {params.coriolis && (
          <div className="field-grid">
            <div className="field">
              <label>Latitude (°)</label>
              <input
                type="number"
                step={1}
                min={-90}
                max={90}
                value={params.lat_deg}
                onChange={(e) => onChange({ lat_deg: +e.target.value })}
              />
            </div>
            <div className="field">
              <label>Azimuth (°)</label>
              <input
                type="number"
                step={5}
                min={0}
                max={360}
                value={params.azim_deg}
                onChange={(e) => onChange({ azim_deg: +e.target.value })}
              />
            </div>
          </div>
        )}

        <label className="toggle-row">
          <span>Reynolds Skin-Friction ΔCd</span>
          <input
            type="checkbox"
            checked={params.reynolds}
            onChange={(e) => onChange({ reynolds: e.target.checked })}
          />
        </label>

        <label className="toggle-row">
          <span>Curved-Earth WGS-84 Gravity</span>
          <input
            type="checkbox"
            checked={params.curved_earth}
            onChange={(e) => onChange({ curved_earth: e.target.checked })}
          />
        </label>
      </div>
    </aside>
  );
};
