import React, { useState } from 'react';
import type {
  InternalTracePoint,
  SurrogateCurvePoint,
  TrajectoryPoint,
  WezResult,
} from '../engine/types';

function makePath(xs: number[], ys: number[]): string {
  if (xs.length === 0) return '';
  return xs
    .map((x, i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${ys[i].toFixed(1)}`)
    .join(' ');
}

export const TrajectoryChart: React.FC<{
  points: TrajectoryPoint[];
  transonicYd: number | null;
  subsonicYd: number | null;
}> = ({ points, transonicYd, subsonicYd }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (points.length < 2) return null;

  const W = 640;
  const H = 260;
  const pad = { l: 52, r: 52, t: 16, b: 32 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const maxX = Math.max(...points.map((p) => p.yd), 100);
  const minDrop = Math.min(...points.map((p) => p.drop_in), -10);
  const maxDrop = Math.max(...points.map((p) => p.drop_in), 5);
  const maxAbsDrift = Math.max(...points.map((p) => Math.abs(p.drift_in)), 10);

  const sx = (yd: number) => pad.l + (yd / maxX) * pw;
  const syDrop = (d: number) =>
    pad.t + ph - ((d - minDrop) / Math.max(maxDrop - minDrop, 1e-6)) * ph;
  const syDrift = (dr: number) =>
    pad.t + ph * 0.5 - (dr / (maxAbsDrift * 1.15)) * (ph * 0.45);

  const dropXs = points.map((p) => sx(p.yd));
  const dropYs = points.map((p) => syDrop(p.drop_in));
  const driftYs = points.map((p) => syDrift(p.drift_in));

  const dropPath = makePath(dropXs, dropYs);
  const dropArea = `${dropPath} L${dropXs[dropXs.length - 1].toFixed(1)},${(pad.t + ph).toFixed(1)} L${dropXs[0].toFixed(1)},${(pad.t + ph).toFixed(1)} Z`;
  const driftPath = makePath(dropXs, driftYs);

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * W;
    const yd = Math.max(0, Math.min(maxX, ((mx - pad.l) / pw) * maxX));
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < points.length; i++) {
      const dist = Math.abs(points[i].yd - yd);
      if (dist < bestD) {
        bestD = dist;
        best = i;
      }
    }
    setHoverIdx(best);
  };

  const hp = hoverIdx !== null ? points[hoverIdx] : null;

  return (
    <div className="chart-box">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        style={{ width: '100%', height: 'auto', display: 'block' }}
        onMouseMove={onMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        <defs>
          <linearGradient id="dropGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#635BFF" stopOpacity="0.34" />
            <stop offset="100%" stopColor="#635BFF" stopOpacity="0.01" />
          </linearGradient>
        </defs>

        {/* Grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const y = pad.t + f * ph;
          const val = maxDrop - f * (maxDrop - minDrop);
          return (
            <g key={f}>
              <line
                x1={pad.l}
                x2={W - pad.r}
                y1={y}
                y2={y}
                stroke="rgba(148,163,184,0.12)"
                strokeDasharray="3 4"
              />
              <text
                x={pad.l - 7}
                y={y + 3.5}
                textAnchor="end"
                fill="#94a3b8"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(0)}&quot;
              </text>
            </g>
          );
        })}

        {/* Transonic shaded zone (Mach 1.2 -> 1.0 -> end) */}
        {transonicYd !== null && (
          <g>
            <rect
              x={sx(transonicYd)}
              y={pad.t}
              width={Math.max(4, sx(subsonicYd ?? maxX) - sx(transonicYd))}
              height={ph}
              fill="rgba(255, 107, 43, 0.12)"
            />
            <line
              x1={sx(transonicYd)}
              x2={sx(transonicYd)}
              y1={pad.t}
              y2={pad.t + ph}
              stroke="#FF6B2B"
              strokeDasharray="3 3"
              strokeOpacity="0.7"
            />
            <text
              x={sx(transonicYd) + 4}
              y={pad.t + 12}
              fill="#FF9C70"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
            >
              M1.2
            </text>
          </g>
        )}

        {/* Zero LOS reference */}
        <line
          x1={pad.l}
          x2={W - pad.r}
          y1={syDrop(0)}
          y2={syDrop(0)}
          stroke="rgba(0,212,255,0.28)"
        />

        {/* Drop fill & curve */}
        <path d={dropArea} fill="url(#dropGrad)" />
        <path d={dropPath} fill="none" stroke="#635BFF" strokeWidth="2.4" />

        {/* Wind + Spin Drift curve */}
        <path d={driftPath} fill="none" stroke="#FF6B2B" strokeWidth="2" strokeDasharray="5 3" />

        {/* Right axis drift ticks */}
        {[-1, 0, 1].map((sgn) => {
          const val = sgn * maxAbsDrift;
          const y = syDrift(val);
          return (
            <text
              key={sgn}
              x={W - pad.r + 7}
              y={y + 3.5}
              textAnchor="start"
              fill="#FF9C70"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
            >
              {val >= 0 ? `+${val.toFixed(0)}"` : `${val.toFixed(0)}"`}
            </text>
          );
        })}

        {/* X-axis range ticks */}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const yd = f * maxX;
          return (
            <text
              key={f}
              x={sx(yd)}
              y={H - 8}
              textAnchor="middle"
              fill="#94a3b8"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
            >
              {yd.toFixed(0)} yd
            </text>
          );
        })}

        {/* Interactive hover crosshair */}
        {hp && (
          <g>
            <line
              x1={sx(hp.yd)}
              x2={sx(hp.yd)}
              y1={pad.t}
              y2={pad.t + ph}
              stroke="rgba(241,245,249,0.4)"
              strokeDasharray="2 2"
            />
            <circle cx={sx(hp.yd)} cy={syDrop(hp.drop_in)} r="4.5" fill="#635BFF" stroke="#fff" strokeWidth="1.5" />
            <circle cx={sx(hp.yd)} cy={syDrift(hp.drift_in)} r="4" fill="#FF6B2B" stroke="#fff" strokeWidth="1.5" />
          </g>
        )}
      </svg>

      <div
        className="mono"
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 10,
          fontSize: 11.5,
          marginTop: 6,
          color: '#cbd5e1',
          minHeight: 20,
        }}
      >
        {hp ? (
          <>
            <span style={{ color: '#00D4FF' }}>@{hp.yd.toFixed(0)} yd</span>
            <span>Vel {hp.vel_fps.toFixed(0)} fps (M {hp.mach.toFixed(2)})</span>
            <span style={{ color: '#a5a0ff' }}>
              Drop {hp.drop_in.toFixed(1)}&quot; ({hp.turret_mrad.toFixed(2)} MRAD)
            </span>
            <span style={{ color: '#ff9c70' }}>
              Drift {hp.drift_in >= 0 ? '+' : ''}
              {hp.drift_in.toFixed(1)}&quot; ({hp.drift_mrad.toFixed(2)} MRAD)
            </span>
          </>
        ) : (
          <span style={{ color: '#64748b' }}>Hover chart to scrub exact downrange telemetry</span>
        )}
      </div>
    </div>
  );
};

export const StabilityYawChart: React.FC<{ points: TrajectoryPoint[] }> = ({ points }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (points.length < 2) return null;

  const W = 640;
  const H = 260;
  const pad = { l: 48, r: 48, t: 16, b: 32 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const maxX = Math.max(...points.map((p) => p.yd), 100);
  const maxYaw = Math.max(...points.map((p) => p.yaw_deg), 0.25) * 1.15;
  const minMurphy = Math.min(...points.map((p) => p.murphy), -0.2);
  const maxMurphy = Math.max(...points.map((p) => p.murphy), 1.0);

  const sx = (yd: number) => pad.l + (yd / maxX) * pw;
  const syYaw = (y: number) => pad.t + ph - (y / maxYaw) * ph;
  const syMurphy = (m: number) =>
    pad.t + ph - ((m - minMurphy) / Math.max(maxMurphy - minMurphy, 1e-6)) * ph;

  const xs = points.map((p) => sx(p.yd));
  const yawPath = makePath(xs, points.map((p) => syYaw(p.yaw_deg)));
  const murphyPath = makePath(xs, points.map((p) => syMurphy(p.murphy)));
  const zeroLineY = syMurphy(0);

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * W;
    const yd = Math.max(0, Math.min(maxX, ((mx - pad.l) / pw) * maxX));
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < points.length; i++) {
      const dist = Math.abs(points[i].yd - yd);
      if (dist < bestD) {
        bestD = dist;
        best = i;
      }
    }
    setHoverIdx(best);
  };

  const hp = hoverIdx !== null ? points[hoverIdx] : null;

  return (
    <div className="chart-box">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        style={{ width: '100%', height: 'auto', display: 'block' }}
        onMouseMove={onMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const y = pad.t + f * ph;
          const yVal = maxYaw * (1 - f);
          return (
            <g key={f}>
              <line x1={pad.l} x2={W - pad.r} y1={y} y2={y} stroke="rgba(148,163,184,0.12)" strokeDasharray="3 4" />
              <text x={pad.l - 7} y={y + 3.5} textAnchor="end" fill="#67e8f9" fontSize="10" fontFamily="JetBrains Mono, monospace">
                {yVal.toFixed(2)}°
              </text>
            </g>
          );
        })}

        {/* Unstable region shading below Murphy Margin = 0 */}
        {zeroLineY < pad.t + ph && zeroLineY > pad.t && (
          <g>
            <rect
              x={pad.l}
              y={zeroLineY}
              width={pw}
              height={pad.t + ph - zeroLineY}
              fill="rgba(244, 63, 94, 0.11)"
            />
            <line
              x1={pad.l}
              x2={W - pad.r}
              y1={zeroLineY}
              y2={zeroLineY}
              stroke="#F43F5E"
              strokeDasharray="4 3"
              strokeOpacity="0.8"
            />
            <text
              x={pad.l + 6}
              y={zeroLineY - 5}
              textAnchor="start"
              fill="#FDA4AF"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
            >
              Murphy Limit (0.0)
            </text>
          </g>
        )}

        <path d={murphyPath} fill="none" stroke="#10B981" strokeWidth="2.2" />
        <path d={yawPath} fill="none" stroke="#00D4FF" strokeWidth="2.2" />

        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <text
            key={f}
            x={sx(f * maxX)}
            y={H - 8}
            textAnchor="middle"
            fill="#94a3b8"
            fontSize="10"
            fontFamily="JetBrains Mono, monospace"
          >
            {(f * maxX).toFixed(0)} yd
          </text>
        ))}

        {hp && (
          <g>
            <line x1={sx(hp.yd)} x2={sx(hp.yd)} y1={pad.t} y2={pad.t + ph} stroke="rgba(241,245,249,0.4)" strokeDasharray="2 2" />
            <circle cx={sx(hp.yd)} cy={syYaw(hp.yaw_deg)} r="4" fill="#00D4FF" stroke="#fff" strokeWidth="1.5" />
            <circle cx={sx(hp.yd)} cy={syMurphy(hp.murphy)} r="4" fill={hp.stable ? '#10B981' : '#F43F5E'} stroke="#fff" strokeWidth="1.5" />
          </g>
        )}
      </svg>

      <div
        className="mono"
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 10,
          fontSize: 11.5,
          marginTop: 6,
          color: '#cbd5e1',
          minHeight: 20,
        }}
      >
        {hp ? (
          <>
            <span style={{ color: '#00D4FF' }}>Yaw {hp.yaw_deg.toFixed(3)}°</span>
            <span>Sg {hp.sg.toFixed(2)} | Sd {hp.sd.toFixed(2)}</span>
            <span style={{ color: hp.stable ? '#6ee7b7' : '#fda4af' }}>
              Murphy {hp.murphy >= 0 ? '+' : ''}
              {hp.murphy.toFixed(3)} ({hp.stable ? 'STABLE' : 'UNSTABLE'})
            </span>
            <span>Spin {hp.spin_krpm.toFixed(0)}k RPM</span>
          </>
        ) : (
          <span style={{ color: '#64748b' }}>Hover chart to inspect 6DOF gyroscopic &amp; dynamic stability</span>
        )}
      </div>
    </div>
  );
};

export const WezTargetPlot: React.FC<{ wez: WezResult }> = ({ wez }) => {
  const S = 320;
  const cx = S / 2;
  const cy = S / 2;
  const maxSpan = Math.max(wez.target_in * 1.6, wez.sigma_h_in * 3.1, wez.sigma_v_in * 3.1, 12);
  const scale = (S * 0.44) / maxSpan;
  const rTarget = 0.5 * wez.target_in * scale;

  return (
    <svg viewBox={`0 0 ${S} ${S}`} style={{ width: '100%', maxWidth: 330, margin: '0 auto', display: 'block' }}>
      {/* Outer reticle grid */}
      {[0.33, 0.66, 1].map((f) => (
        <circle
          key={f}
          cx={cx}
          cy={cy}
          r={f * S * 0.44}
          fill="none"
          stroke="rgba(148,163,184,0.13)"
          strokeDasharray="3 4"
        />
      ))}
      <line x1={12} x2={S - 12} y1={cy} y2={cy} stroke="rgba(148,163,184,0.2)" />
      <line x1={cx} x2={cx} y1={12} y2={S - 12} stroke="rgba(148,163,184,0.2)" />

      {/* Target steel gong */}
      <circle
        cx={cx}
        cy={cy}
        r={rTarget}
        fill="rgba(99, 91, 255, 0.14)"
        stroke="#635BFF"
        strokeWidth="2.2"
      />

      {/* 1-sigma dispersion ellipse */}
      <ellipse
        cx={cx}
        cy={cy}
        rx={Math.min(wez.sigma_h_in * scale, S * 0.45)}
        ry={Math.min(wez.sigma_v_in * scale, S * 0.45)}
        fill="none"
        stroke="#FF6B2B"
        strokeWidth="1.4"
        strokeDasharray="4 3"
      />

      {/* Simulated shots */}
      {wez.scatter.map(([dz, dy, hit], idx) => {
        const px = cx + dz * scale;
        const py = cy - dy * scale;
        if (px < 6 || px > S - 6 || py < 6 || py > S - 6) return null;
        return (
          <circle
            key={idx}
            cx={px}
            cy={py}
            r={hit ? 2.8 : 2.3}
            fill={hit ? '#10B981' : '#F43F5E'}
            fillOpacity={hit ? 0.9 : 0.6}
          />
        );
      })}

      <text x={cx} y={S - 8} textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="JetBrains Mono, monospace">
        ±{maxSpan.toFixed(0)}&quot; window · {wez.target_in.toFixed(0)}&quot; gong · 1σ orange ellipse
      </text>
    </svg>
  );
};

export const PressureCurveChart: React.FC<{
  trace: InternalTracePoint[];
  saamiPsi: number;
}> = ({ trace, saamiPsi }) => {
  if (trace.length < 2) return null;
  const W = 640;
  const H = 240;
  const pad = { l: 58, r: 52, t: 16, b: 30 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const maxT = Math.max(...trace.map((p) => p.t_ms), 1.0);
  const maxP = Math.max(...trace.map((p) => p.psi), saamiPsi * 1.08);
  const maxV = Math.max(...trace.map((p) => p.vel_fps), 1000);

  const sx = (t: number) => pad.l + (t / maxT) * pw;
  const syP = (p: number) => pad.t + ph - (p / maxP) * ph;
  const syV = (v: number) => pad.t + ph - (v / maxV) * ph;

  const xs = trace.map((p) => sx(p.t_ms));
  const pYs = trace.map((p) => syP(p.psi));
  const vYs = trace.map((p) => syV(p.vel_fps));
  const pPath = makePath(xs, pYs);
  const pArea = `${pPath} L${xs[xs.length - 1].toFixed(1)},${(pad.t + ph).toFixed(1)} L${xs[0].toFixed(1)},${(pad.t + ph).toFixed(1)} Z`;
  const vPath = makePath(xs, vYs);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
      <defs>
        <linearGradient id="psiGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#FF6B2B" stopOpacity="0.38" />
          <stop offset="100%" stopColor="#FF6B2B" stopOpacity="0.02" />
        </linearGradient>
      </defs>

      {[0, 0.25, 0.5, 0.75, 1].map((f) => {
        const y = pad.t + f * ph;
        const pVal = maxP * (1 - f);
        return (
          <g key={f}>
            <line x1={pad.l} x2={W - pad.r} y1={y} y2={y} stroke="rgba(148,163,184,0.12)" strokeDasharray="3 4" />
            <text x={pad.l - 7} y={y + 3.5} textAnchor="end" fill="#ff9c70" fontSize="10" fontFamily="JetBrains Mono, monospace">
              {(pVal / 1000).toFixed(0)}k
            </text>
          </g>
        );
      })}

      {/* SAAMI Max Pressure Redline */}
      <line x1={pad.l} x2={W - pad.r} y1={syP(saamiPsi)} y2={syP(saamiPsi)} stroke="#F43F5E" strokeDasharray="5 3" strokeWidth="1.5" />
      <text x={pad.l + 6} y={syP(saamiPsi) - 5} textAnchor="start" fill="#FDA4AF" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
        SAAMI MAX ({(saamiPsi / 1000).toFixed(0)}k psi)
      </text>

      <path d={pArea} fill="url(#psiGrad)" />
      <path d={pPath} fill="none" stroke="#FF6B2B" strokeWidth="2.4" />
      <path d={vPath} fill="none" stroke="#00D4FF" strokeWidth="2.2" />

      {[0, 0.5, 1].map((f) => (
        <text key={f} x={W - pad.r + 7} y={pad.t + (1 - f) * ph + 3.5} fill="#67e8f9" fontSize="10" fontFamily="JetBrains Mono, monospace">
          {(f * maxV).toFixed(0)}
        </text>
      ))}
      {[0, 0.25, 0.5, 0.75, 1].map((f) => (
        <text key={f} x={sx(f * maxT)} y={H - 8} textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="JetBrains Mono, monospace">
          {(f * maxT).toFixed(2)} ms
        </text>
      ))}
    </svg>
  );
};

export const SurrogateDragChart: React.FC<{ curves: SurrogateCurvePoint[] }> = ({ curves }) => {
  if (curves.length < 2) return null;
  const W = 640;
  const H = 250;
  const pad = { l: 50, r: 22, t: 16, b: 30 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const minM = curves[0].mach;
  const maxM = curves[curves.length - 1].mach;
  const maxCd = Math.max(...curves.map((c) => Math.max(c.mcdrag, c.pinn_cd, c.g7_cd, c.gp_cd + c.gp_sigma)), 0.5) * 1.08;

  const sx = (m: number) => pad.l + ((m - minM) / (maxM - minM)) * pw;
  const sy = (cd: number) => pad.t + ph - (cd / maxCd) * ph;
  const xs = curves.map((c) => sx(c.mach));

  const gpUpper = curves.map((c) => sy(c.gp_cd + c.gp_sigma));
  const gpLower = curves.map((c) => sy(Math.max(0, c.gp_cd - c.gp_sigma)));
  const bandPath =
    xs.map((x, i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${gpUpper[i].toFixed(1)}`).join(' ') +
    ' ' +
    xs
      .map((_, k) => {
        const i = xs.length - 1 - k;
        return `L${xs[i].toFixed(1)},${gpLower[i].toFixed(1)}`;
      })
      .join(' ') +
    ' Z';

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
      {[0, 0.25, 0.5, 0.75, 1].map((f) => {
        const y = pad.t + f * ph;
        return (
          <g key={f}>
            <line x1={pad.l} x2={W - pad.r} y1={y} y2={y} stroke="rgba(148,163,184,0.12)" strokeDasharray="3 4" />
            <text x={pad.l - 7} y={y + 3.5} textAnchor="end" fill="#94a3b8" fontSize="10" fontFamily="JetBrains Mono, monospace">
              {(maxCd * (1 - f)).toFixed(2)}
            </text>
          </g>
        );
      })}

      {/* Mach 1.0 sonic line */}
      <line x1={sx(1.0)} x2={sx(1.0)} y1={pad.t} y2={pad.t + ph} stroke="rgba(255,107,43,0.45)" strokeDasharray="3 3" />

      {/* Online GP ±1σ uncertainty band */}
      <path d={bandPath} fill="rgba(16, 185, 129, 0.16)" />
      <path d={makePath(xs, curves.map((c) => sy(c.g7_cd)))} fill="none" stroke="#94a3b8" strokeWidth="1.6" strokeDasharray="4 3" />
      <path d={makePath(xs, curves.map((c) => sy(c.mcdrag)))} fill="none" stroke="#FF6B2B" strokeWidth="1.8" />
      <path d={makePath(xs, curves.map((c) => sy(c.pinn_cd)))} fill="none" stroke="#635BFF" strokeWidth="2.4" />
      <path d={makePath(xs, curves.map((c) => sy(c.gp_cd)))} fill="none" stroke="#10B981" strokeWidth="2.2" />

      {[0.5, 1.0, 1.5, 2.0, 2.5, 3.0].map((m) => (
        <text key={m} x={sx(m)} y={H - 8} textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="JetBrains Mono, monospace">
          M {m.toFixed(1)}
        </text>
      ))}
    </svg>
  );
};
