//! Doppler radar velocity-decay drag extraction (`Cd(M)` from `(range, velocity)` tracks).
//!
//! Applies Savitzky-Golay smoothing to suppress radar jitter, then inverts the local drag equation:
//! `Cd(M) = (2 * m) / (rho * S * v) * (-dv/dx)`.

use apex_ballistics_env::LocalAirState;
use apex_ballistics_units::PchipSpline;
use core::f64::consts::PI;

/// A single Doppler radar tracking point `(range_m, velocity_mps)`.
#[derive(Debug, Clone, Copy)]
pub struct DopplerTrackPoint {
    pub range_m: f64,
    pub velocity_mps: f64,
}

/// Extract a Custom Drag Model `(Mach -> Cd0)` spline from sorted Doppler radar track points.
pub fn extract_cd_curve_from_doppler(
    track: &[DopplerTrackPoint],
    mass_kg: f64,
    diameter_m: f64,
    air: LocalAirState,
) -> Result<(PchipSpline, Vec<(f64, f64)>), &'static str> {
    if track.len() < 5 {
        return Err("Doppler extraction requires at least 5 velocity-vs-distance points");
    }
    let area = 0.25 * PI * diameter_m * diameter_m;

    // 5-point quadratic Savitzky-Golay smoothed velocity (handles mild radar noise)
    let mut v_smooth = vec![0.0; track.len()];
    for i in 0..track.len() {
        if i >= 2 && i + 2 < track.len() {
            v_smooth[i] = (-3.0 * track[i - 2].velocity_mps
                + 12.0 * track[i - 1].velocity_mps
                + 17.0 * track[i].velocity_mps
                + 12.0 * track[i + 1].velocity_mps
                - 3.0 * track[i + 2].velocity_mps)
                / 35.0;
        } else {
            v_smooth[i] = track[i].velocity_mps;
        }
    }

    let mut pairs = Vec::with_capacity(track.len());
    for i in 0..track.len() {
        let (dx, dv) = if i == 0 {
            (
                track[1].range_m - track[0].range_m,
                v_smooth[1] - v_smooth[0],
            )
        } else if i == track.len() - 1 {
            (
                track[i].range_m - track[i - 1].range_m,
                v_smooth[i] - v_smooth[i - 1],
            )
        } else {
            (
                track[i + 1].range_m - track[i - 1].range_m,
                v_smooth[i + 1] - v_smooth[i - 1],
            )
        };
        if dx <= 1e-6 || v_smooth[i] <= 1.0 {
            continue;
        }
        let dv_dx = dv / dx;
        let cd = (2.0 * mass_kg / (air.density_kg_m3 * area * v_smooth[i])) * (-dv_dx);
        let mach = v_smooth[i] / air.speed_of_sound_mps;
        if cd > 0.02 && cd < 1.5 {
            pairs.push((mach, cd));
        }
    }

    // Sort ascending by Mach and deduplicate strictly increasing knots
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut dedup: Vec<(f64, f64)> = Vec::with_capacity(pairs.len());
    for (m, cd) in pairs {
        if let Some(last) = dedup.last_mut() {
            if (m - last.0).abs() < 1e-4 {
                last.1 = 0.5 * (last.1 + cd);
                continue;
            }
        }
        dedup.push((m, cd));
    }

    let spline = PchipSpline::from_pairs(&dedup)?;
    Ok((spline, dedup))
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_ballistics_aero::presets::smk_175_308;
    use apex_ballistics_env::{Atmosphere, Environment};
    use apex_ballistics_exterior::{LaunchConditions, SolverConfig, SolverMode, simulate_trajectory};

    #[test]
    fn doppler_extraction_recovers_cd_curve_from_synthetic_radar_track() {
        let preset = smk_175_308();
        let mut env = Environment::default();
        env.atmosphere = Atmosphere::icao_sea_level();
        env.atmosphere.enable_lapse_rate = false;

        let launch = LaunchConditions {
            muzzle_velocity_mps: preset.default_mv_mps,
            ..Default::default()
        };
        let cfg = SolverConfig {
            mode: SolverMode::PointMass3Dof,
            max_range_m: 800.0,
            sample_step_m: 25.0,
            ..Default::default()
        };
        let traj = simulate_trajectory(&preset.projectile, &env, &launch, &cfg);
        let track: Vec<DopplerTrackPoint> = traj
            .points
            .iter()
            .map(|p| DopplerTrackPoint {
                range_m: p.range_m,
                velocity_mps: p.speed_mps,
            })
            .collect();

        let air = env.atmosphere.at_relative_altitude(0.0);
        let (spline, pts) = extract_cd_curve_from_doppler(
            &track,
            preset.projectile.mass_props.mass_kg,
            preset.projectile.mass_props.diameter_m,
            air,
        )
        .unwrap();

        assert!(pts.len() > 20);
        let mid_m = 1.75;
        let extracted = spline.eval(mid_m);
        let truth = preset.projectile.aero_at(mid_m).cd0;
        assert!(
            (extracted - truth).abs() < 0.015,
            "Doppler extracted Cd({mid_m}) = {extracted:.4}, truth = {truth:.4}"
        );
    }
}
