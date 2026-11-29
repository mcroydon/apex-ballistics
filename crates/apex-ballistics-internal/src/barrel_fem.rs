//! 12-element tapered Euler-Bernoulli cantilever beam Finite Element Model (FEM)
//! for rifle barrel harmonics, static suppressor droop, and 6DOF muzzle tip-off coupling.

use apex_ballistics_units::{G0, rad_to_mrad};
use core::f64::consts::PI;

/// Physical barrel contour and muzzle-device specification.
#[derive(Debug, Clone, Copy)]
pub struct BarrelProfile {
    pub length_m: f64,
    pub bore_diameter_m: f64,
    /// Outer diameter at breech/chamber shank (m; e.g., `1.20"` = `0.03048 m`).
    pub breech_od_m: f64,
    /// Outer diameter at muzzle crown (m; e.g., `0.80"` = `0.02032 m` heavy Palma/varmint, `0.62"` sporter).
    pub muzzle_od_m: f64,
    /// Young's modulus of barrel steel (Pa; 4140/416R ≈ `205 GPa`).
    pub youngs_modulus_pa: f64,
    /// Density of barrel steel (kg/m^3; ≈ `7850 kg/m^3`).
    pub density_kg_m3: f64,
    /// Attached muzzle device mass (suppressor, muzzle brake, or harmonic tuner) in kg (`0.0` = bare muzzle).
    pub muzzle_device_mass_kg: f64,
    /// Length of muzzle device forward of crown (m; determines CG lever arm & rotary inertia).
    pub muzzle_device_length_m: f64,
}

impl BarrelProfile {
    pub fn heavy_varmint_308(length_m: f64, muzzle_device_mass_kg: f64) -> Self {
        Self {
            length_m,
            bore_diameter_m: 0.0078232,
            breech_od_m: 0.03048,  // 1.20"
            muzzle_od_m: 0.02032,  // 0.80"
            youngs_modulus_pa: 205.0e9,
            density_kg_m3: 7850.0,
            muzzle_device_mass_kg,
            muzzle_device_length_m: if muzzle_device_mass_kg > 0.05 { 0.165 } else { 0.0 },
        }
    }
}

/// Modal & static structural analysis output of the tapered barrel FEM.
#[derive(Debug, Clone, Copy)]
pub struct BarrelFemReport {
    /// Fundamental (1st cantilever bending mode) natural frequency (Hz).
    pub mode1_freq_hz: f64,
    /// 2nd bending mode natural frequency (Hz).
    pub mode2_freq_hz: f64,
    /// Static vertical gravity droop of the muzzle crown (m; negative = downward).
    pub static_muzzle_droop_m: f64,
    /// Static muzzle slope angle due to gravity + suppressor weight (MRAD; negative = angled downward).
    pub static_muzzle_slope_mrad: f64,
    /// Bare-barrel static slope vs loaded slope difference (estimated suppressor static POI shift in MRAD).
    pub suppressor_poi_shift_mrad: f64,
}

/// Solve the 12-element (24-DOF) tapered Euler-Bernoulli cantilever beam FEM for static deflection
/// and 1st/2nd bending eigenvalues via inverse power iteration with Gram-Schmidt deflation.
pub fn solve_barrel_fem(profile: &BarrelProfile) -> BarrelFemReport {
    let (f1, f2, droop_m, slope_rad) = solve_fem_raw(profile);
    let mut bare = *profile;
    bare.muzzle_device_mass_kg = 0.0;
    bare.muzzle_device_length_m = 0.0;
    let (_, _, _, bare_slope_rad) = solve_fem_raw(&bare);

    BarrelFemReport {
        mode1_freq_hz: f1,
        mode2_freq_hz: f2,
        static_muzzle_droop_m: droop_m,
        static_muzzle_slope_mrad: rad_to_mrad(slope_rad),
        suppressor_poi_shift_mrad: rad_to_mrad(slope_rad - bare_slope_rad),
    }
}

const N_ELEM: usize = 12;
const N_DOF: usize = 2 * N_ELEM; // Clamped at node 0 (w0=0, theta0=0), nodes 1..=N_ELEM free

fn solve_fem_raw(p: &BarrelProfile) -> (f64, f64, f64, f64) {
    let l_e = p.length_m / (N_ELEM as f64);
    let r_i = 0.5 * p.bore_diameter_m;

    let mut k_mat = vec![vec![0.0_f64; N_DOF]; N_DOF];
    let mut m_mat = vec![vec![0.0_f64; N_DOF]; N_DOF];
    let mut f_grav = vec![0.0_f64; N_DOF];

    for e in 0..N_ELEM {
        let frac = (e as f64 + 0.5) / (N_ELEM as f64);
        let od = p.breech_od_m + (p.muzzle_od_m - p.breech_od_m) * frac;
        let r_o = 0.5 * od;
        let i_sec = 0.25 * PI * (r_o.powi(4) - r_i.powi(4)).max(1e-12);
        let area = PI * (r_o * r_o - r_i * r_i).max(1e-9);
        let ei = p.youngs_modulus_pa * i_sec;
        let rho_a = p.density_kg_m3 * area;

        // Standard 4x4 Hermite Euler-Bernoulli stiffness matrix
        let c_k = ei / l_e.powi(3);
        let l = l_e;
        let l2 = l * l;
        let ke = [
            [12.0, 6.0 * l, -12.0, 6.0 * l],
            [6.0 * l, 4.0 * l2, -6.0 * l, 2.0 * l2],
            [-12.0, -6.0 * l, 12.0, -6.0 * l],
            [6.0 * l, 2.0 * l2, -6.0 * l, 4.0 * l2],
        ];

        // Consistent 4x4 Euler-Bernoulli mass matrix
        let c_m = rho_a * l / 420.0;
        let me = [
            [156.0, 22.0 * l, 54.0, -13.0 * l],
            [22.0 * l, 4.0 * l2, 13.0 * l, -3.0 * l2],
            [54.0, 13.0 * l, 156.0, -22.0 * l],
            [-13.0 * l, -3.0 * l2, -22.0 * l, 4.0 * l2],
        ];

        // Distributed self-weight load vector (downward = -rho*A*g)
        let q = -rho_a * G0;
        let fe = [
            q * l / 2.0,
            q * l2 / 12.0,
            q * l / 2.0,
            -q * l2 / 12.0,
        ];

        // Local DOFs map to global nodes `e` and `e+1` (node 0 is clamped -> dropped!)
        let global_dofs: [Option<usize>; 4] = [
            if e == 0 { None } else { Some(2 * (e - 1)) },
            if e == 0 { None } else { Some(2 * (e - 1) + 1) },
            Some(2 * e),
            Some(2 * e + 1),
        ];

        for a in 0..4 {
            if let Some(ga) = global_dofs[a] {
                f_grav[ga] += fe[a];
                for b in 0..4 {
                    if let Some(gb) = global_dofs[b] {
                        k_mat[ga][gb] += c_k * ke[a][b];
                        m_mat[ga][gb] += c_m * me[a][b];
                    }
                }
            }
        }
    }

    // Attach muzzle device (suppressor / brake / tuner) mass & rotary inertia at tip node
    let tip_w = N_DOF - 2;
    let tip_th = N_DOF - 1;
    let m_tip = p.muzzle_device_mass_kg.max(0.0);
    if m_tip > 0.0 {
        let x_cg = 0.5 * p.muzzle_device_length_m;
        let j_tip = m_tip * (p.muzzle_device_length_m.powi(2) / 3.0);
        // Coupled tip inertia for offset mass: M_ww += m, M_wt += m*x_cg, M_tt += J
        m_mat[tip_w][tip_w] += m_tip;
        m_mat[tip_w][tip_th] += m_tip * x_cg;
        m_mat[tip_th][tip_w] += m_tip * x_cg;
        m_mat[tip_th][tip_th] += j_tip;
        // Tip gravity force & overturning moment
        f_grav[tip_w] -= m_tip * G0;
        f_grav[tip_th] -= m_tip * G0 * x_cg;
    }

    // 1. Static deflection: K * u = f_grav
    let u_stat = solve_linear(&k_mat, &f_grav);
    let droop_m = u_stat[tip_w];
    let slope_rad = u_stat[tip_th];

    // 2. Mode 1 eigenvalue (smallest omega^2) via inverse iteration: K * v_{k+1} = M * v_k
    let mut v1 = vec![0.0_f64; N_DOF];
    for i in 0..N_ELEM {
        let s = (i + 1) as f64 / (N_ELEM as f64);
        v1[2 * i] = s * s;
        v1[2 * i + 1] = 2.0 * s / p.length_m;
    }
    normalize_m(&m_mat, &mut v1);
    for _ in 0..24 {
        let rhs = mat_vec(&m_mat, &v1);
        v1 = solve_linear(&k_mat, &rhs);
        normalize_m(&m_mat, &mut v1);
    }
    let omega1_sq = dot(&v1, &mat_vec(&k_mat, &v1)).max(0.0);
    let f1 = omega1_sq.sqrt() / (2.0 * PI);

    // 3. Mode 2 eigenvalue via M-orthogonalized inverse iteration
    let mut v2 = vec![0.0_f64; N_DOF];
    for i in 0..N_ELEM {
        let s = (i + 1) as f64 / (N_ELEM as f64);
        v2[2 * i] = (PI * s).sin();
        v2[2 * i + 1] = PI * (PI * s).cos() / p.length_m;
    }
    orthogonalize_m(&m_mat, &mut v2, &v1);
    normalize_m(&m_mat, &mut v2);
    for _ in 0..32 {
        let rhs = mat_vec(&m_mat, &v2);
        v2 = solve_linear(&k_mat, &rhs);
        orthogonalize_m(&m_mat, &mut v2, &v1);
        normalize_m(&m_mat, &mut v2);
    }
    let omega2_sq = dot(&v2, &mat_vec(&k_mat, &v2)).max(0.0);
    let f2 = omega2_sq.sqrt() / (2.0 * PI);

    (f1, f2, droop_m, slope_rad)
}

fn mat_vec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += a[i][j] * x[j];
        }
        y[i] = s;
    }
    y
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn normalize_m(m: &[Vec<f64>], v: &mut [f64]) {
    let norm = dot(v, &mat_vec(m, v)).max(1e-30).sqrt();
    for x in v.iter_mut() {
        *x /= norm;
    }
}

fn orthogonalize_m(m: &[Vec<f64>], v: &mut [f64], basis: &[f64]) {
    let proj = dot(v, &mat_vec(m, basis));
    for (x, &b) in v.iter_mut().zip(basis.iter()) {
        *x -= proj * b;
    }
}

fn solve_linear(a_in: &[Vec<f64>], b_in: &[f64]) -> Vec<f64> {
    let n = b_in.len();
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..n {
        let mut piv = col;
        for row in (col + 1)..n {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let diag = a[col][col];
        if diag.abs() < 1e-24 {
            continue;
        }
        for row in (col + 1)..n {
            let f = a[row][col] / diag;
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i][j] * x[j];
        }
        x[i] = if a[i][i].abs() > 1e-24 { s / a[i][i] } else { 0.0 };
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_ballistics_units::inches_to_m;

    #[test]
    fn uniform_cantilever_fem_matches_analytic_euler_bernoulli_mode1() {
        // Exact analytic 1st mode of uniform cantilever: f1 = (1.8751^2 / (2*pi*L^2)) * sqrt(EI / (rho*A))
        let prof = BarrelProfile {
            length_m: inches_to_m(24.0),
            bore_diameter_m: inches_to_m(0.308),
            breech_od_m: inches_to_m(0.85),
            muzzle_od_m: inches_to_m(0.85),
            youngs_modulus_pa: 205.0e9,
            density_kg_m3: 7850.0,
            muzzle_device_mass_kg: 0.0,
            muzzle_device_length_m: 0.0,
        };
        let rep = solve_barrel_fem(&prof);
        let ro = 0.5 * prof.breech_od_m;
        let ri = 0.5 * prof.bore_diameter_m;
        let i_sec = 0.25 * PI * (ro.powi(4) - ri.powi(4));
        let area = PI * (ro * ro - ri * ri);
        let f1_exact = (1.875_104_f64.powi(2) / (2.0 * PI * prof.length_m.powi(2)))
            * (prof.youngs_modulus_pa * i_sec / (prof.density_kg_m3 * area)).sqrt();
        assert!(
            ((rep.mode1_freq_hz - f1_exact) / f1_exact).abs() < 0.002,
            "FEM f1 ({:.2} Hz) vs Analytic ({:.2} Hz)",
            rep.mode1_freq_hz,
            f1_exact
        );
        // 2nd mode ratio for uniform cantilever is (4.6941/1.8751)^2 = 6.267
        assert!((rep.mode2_freq_hz / rep.mode1_freq_hz - 6.267).abs() < 0.05);
    }

    #[test]
    fn suppressor_mass_lowers_frequency_and_adds_downward_poi_shift() {
        let bare = BarrelProfile::heavy_varmint_308(inches_to_m(24.0), 0.0);
        let supp = BarrelProfile::heavy_varmint_308(inches_to_m(24.0), 0.45); // ~16 oz suppressor
        let r_bare = solve_barrel_fem(&bare);
        let r_supp = solve_barrel_fem(&supp);
        assert!(r_supp.mode1_freq_hz < r_bare.mode1_freq_hz * 0.85);
        assert!(r_supp.suppressor_poi_shift_mrad < -0.05);
    }
}
