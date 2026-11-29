import React, { useCallback, useEffect, useState } from 'react';
import { Activity, Cpu, Crosshair, Flame, Sliders, Zap } from 'lucide-react';
import { engine } from './engine/bridge';
import type {
  CompareResult,
  FieldToolsResult,
  PresetSpec,
  ShotParams,
  SolveResult,
} from './engine/types';
import { AeroLabView } from './components/AeroLabView';
import { ExteriorView } from './components/ExteriorView';
import { InternalTerminalView } from './components/InternalTerminalView';
import { Sidebar } from './components/Sidebar';
import { TruingView } from './components/TruingView';
import { WezView } from './components/WezView';

type TabId = 'exterior' | 'wez' | 'truing' | 'internal' | 'aero';

const DEFAULT_PARAMS: ShotParams = {
  preset: '308-175smk',
  mode: '6dof',
  mv_fps: 2600,
  twist: 10,
  sight_height_in: 1.5,
  zero_yd: 100,
  max_yd: 1500,
  step_yd: 50,
  wind_mph: 10,
  wind_clock: 9,
  wind_mode: 'uniform',
  canyon_depth_m: 60,
  temp_f: 59,
  pressure_inhg: 29.92,
  rh_pct: 50,
  coriolis: true,
  lat_deg: 45,
  azim_deg: 90,
  incline_deg: 0,
  cant_deg: 0,
  scope_tracking: 1.0,
  mirage_grad: -0.0065,
  reynolds: true,
  curved_earth: false,
  curvature: false,
  aff: 1.0,
  dsf: 1.0,
  cg_offset_in: 0.001,
  trim_cm0: 0.001,
  roll_deg: 0,
  mass_gr: 175,
  caliber_in: 0.308,
  length_in: 1.24,
  bc: 0.243,
  drag_fn: 'g7',
  use_pinn: true,
};

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>('exterior');
  const [presets, setPresets] = useState<PresetSpec[]>([]);
  const [params, setParams] = useState<ShotParams>(DEFAULT_PARAMS);

  const [solve, setSolve] = useState<SolveResult | null>(null);
  const [compare, setCompare] = useState<CompareResult | null>(null);
  const [fieldTools, setFieldTools] = useState<FieldToolsResult | null>(null);
  const [moverMph, setMoverMph] = useState(3.0);
  const [moverAngle, setMoverAngle] = useState(90);
  const [dangerTargetIn, setDangerTargetIn] = useState(18);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [wasmReady, setWasmReady] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Boot WASM & load presets
  useEffect(() => {
    engine
      .exec<{ presets: PresetSpec[]; elapsedMs?: number }>({ op: 'presets' })
      .then((res) => {
        setPresets(res.presets);
        setWasmReady(true);
        if (res.elapsedMs !== undefined) setLatencyMs(res.elapsedMs);
      })
      .catch((err) => setError(String(err)));
  }, []);

  // Re-solve exterior trajectory when params change
  useEffect(() => {
    if (!wasmReady) return;
    const t = setTimeout(() => {
      engine
        .exec<SolveResult>({ op: 'solve', ...params })
        .then((res) => {
          setSolve(res);
          setError(null);
          if (res.elapsedMs !== undefined) setLatencyMs(res.elapsedMs);
        })
        .catch((err) => setError(String(err)));

      engine
        .exec<CompareResult>({ op: 'compare', ...params })
        .then((res) => setCompare(res))
        .catch(() => {});
    }, 65);
    return () => clearTimeout(t);
  }, [wasmReady, params]);

  // Re-compute field tools when params or mover inputs change
  useEffect(() => {
    if (!wasmReady || tab !== 'exterior') return;
    const t = setTimeout(() => {
      engine
        .exec<FieldToolsResult>({
          op: 'field_tools',
          ...params,
          max_yd: Math.min(params.max_yd, 1000),
          mover_mph: moverMph,
          mover_angle: moverAngle,
          target_in: dangerTargetIn,
        })
        .then((res) => setFieldTools(res))
        .catch(() => {});
    }, 90);
    return () => clearTimeout(t);
  }, [wasmReady, tab, params, moverMph, moverAngle, dangerTargetIn]);

  const handlePatch = useCallback((patch: Partial<ShotParams>) => {
    setParams((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleSelectPreset = useCallback(
    (id: string) => {
      const p = presets.find((x) => x.id === id);
      if (p) {
        setParams((prev) => ({
          ...prev,
          preset: id,
          mv_fps: Math.round(p.mv_fps),
          twist: p.twist_in,
          sight_height_in: p.sight_height_in,
        }));
      } else {
        setParams((prev) => ({ ...prev, preset: id }));
      }
    },
    [presets]
  );

  const tabs: { id: TabId; label: string; icon: React.ReactNode }[] = [
    { id: 'exterior', label: 'Exterior & 6DOF', icon: <Activity size={14} /> },
    { id: 'wez', label: 'WEZ Hit-Map', icon: <Crosshair size={14} /> },
    { id: 'truing', label: 'Bayesian Truing', icon: <Sliders size={14} /> },
    { id: 'internal', label: 'Internal & Terminal', icon: <Flame size={14} /> },
    { id: 'aero', label: 'PINN Aero Lab', icon: <Cpu size={14} /> },
  ];

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <Zap size={16} />
          </div>
          <span>APEX BALLISTICS</span>
          <span className="brand-tag">6DOF · WASM</span>
        </div>

        <nav className="nav-tabs" aria-label="Workbench Views">
          {tabs.map((t) => (
            <button
              key={t.id}
              type="button"
              className={`nav-tab ${tab === t.id ? 'active' : ''}`}
              onClick={() => setTab(t.id)}
            >
              {t.icon}
              {t.label}
            </button>
          ))}
        </nav>

        <div className="status-pill">
          <span className="status-dot" />
          <span>
            {wasmReady
              ? latencyMs !== null
                ? `Rust WASM · ${latencyMs.toFixed(1)} ms`
                : 'Rust WASM Ready'
              : 'Loading WASM…'}
          </span>
        </div>
      </header>

      <div className="app-shell">
        <Sidebar
          presets={presets}
          params={params}
          onChange={handlePatch}
          onSelectPreset={handleSelectPreset}
        />

        <main className="workspace">
          {error && (
            <div className="callout-warn" style={{ borderColor: 'rgba(244, 63, 94, 0.5)', color: '#fda4af' }}>
              <strong>Engine Error:</strong> {error}
            </div>
          )}

          {tab === 'exterior' && (
            <ExteriorView
              solve={solve}
              compare={compare}
              fieldTools={fieldTools}
              moverMph={moverMph}
              setMoverMph={setMoverMph}
              moverAngle={moverAngle}
              setMoverAngle={setMoverAngle}
              dangerTargetIn={dangerTargetIn}
              setDangerTargetIn={setDangerTargetIn}
            />
          )}

          {tab === 'wez' && <WezView params={params} onLatency={setLatencyMs} />}
          {tab === 'truing' && <TruingView onLatency={setLatencyMs} />}
          {tab === 'internal' && <InternalTerminalView params={params} onLatency={setLatencyMs} />}
          {tab === 'aero' && <AeroLabView onLatency={setLatencyMs} />}
        </main>
      </div>
    </>
  );
};

export default App;
