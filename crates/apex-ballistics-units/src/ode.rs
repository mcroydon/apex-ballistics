//! Adaptive Dormand-Prince 5(4) (DOPRI5) ODE solver with Hairer-Nørsett-Wanner
//! 4th-order continuous dense output and PI step-size control.
//!
//! Const-generic over state dimension `N` so the inner loop performs **zero heap allocations**.

/// Configuration for the adaptive Dormand-Prince 5(4) integrator.
#[derive(Debug, Clone, Copy)]
pub struct OdeConfig {
    pub rtol: f64,
    pub atol: f64,
    pub initial_step: f64,
    pub min_step: f64,
    pub max_step: f64,
    pub max_steps: usize,
}

impl Default for OdeConfig {
    fn default() -> Self {
        Self {
            rtol: 1e-9,
            atol: 1e-11,
            initial_step: 1e-3,
            min_step: 1e-8,
            max_step: 0.05,
            max_steps: 200_000,
        }
    }
}

/// An accepted integration step carrying 4th-order dense-output interpolation coefficients.
#[derive(Debug, Clone, Copy)]
pub struct OdeStep<const N: usize> {
    pub t0: f64,
    pub t1: f64,
    pub y0: [f64; N],
    pub y1: [f64; N],
    /// Dense-output polynomial coefficients (Hairer et al., Solving ODEs I, Eq. 6.11)
    r1: [f64; N],
    r2: [f64; N],
    r3: [f64; N],
    r4: [f64; N],
    r5: [f64; N],
}

impl<const N: usize> OdeStep<N> {
    /// Evaluate the continuous 4th-order interpolant at any `t` in `[t0, t1]`.
    #[inline]
    pub fn interpolate(&self, t: f64) -> [f64; N] {
        let h = self.t1 - self.t0;
        let theta = ((t - self.t0) / h).clamp(0.0, 1.0);
        let theta1 = 1.0 - theta;
        let mut out = [0.0; N];
        for i in 0..N {
            out[i] = self.r1[i]
                + theta
                    * (self.r2[i]
                        + theta1 * (self.r3[i] + theta * (self.r4[i] + theta1 * self.r5[i])));
        }
        out
    }

    /// Find `t` in `[t0, t1]` where a continuous scalar event function `g(y)` crosses zero
    /// via Brent/Illinois-safeguarded bisection on the dense interpolant.
    pub fn find_event<G>(&self, g: G, tol: f64) -> Option<(f64, [f64; N])>
    where
        G: Fn(&[f64; N]) -> f64,
    {
        let mut a = self.t0;
        let mut b = self.t1;
        let mut fa = g(&self.y0);
        let mut fb = g(&self.y1);
        if fa == 0.0 {
            return Some((a, self.y0));
        }
        if fb == 0.0 {
            return Some((b, self.y1));
        }
        if fa.signum() == fb.signum() {
            return None;
        }
        for _ in 0..64 {
            let mid = 0.5 * (a + b);
            // Secant candidate inside [a, b]
            let sec = if (fb - fa).abs() > 1e-18 {
                let s = b - fb * (b - a) / (fb - fa);
                if s > a && s < b { s } else { mid }
            } else {
                mid
            };
            let t_try = if (sec - a).min(b - sec) > 0.05 * (b - a) {
                sec
            } else {
                mid
            };
            let y_try = self.interpolate(t_try);
            let f_try = g(&y_try);
            if f_try.abs() <= tol || (b - a) <= 1e-13 * (1.0 + b.abs()) {
                return Some((t_try, y_try));
            }
            if fa.signum() != f_try.signum() {
                b = t_try;
                fb = f_try;
            } else {
                a = t_try;
                fa = f_try;
            }
        }
        let t_mid = 0.5 * (a + b);
        Some((t_mid, self.interpolate(t_mid)))
    }
}

/// Adaptive Dormand-Prince 5(4) integrator with FSAL (First Same As Last) caching.
pub struct DormandPrince5<const N: usize> {
    config: OdeConfig,
    t: f64,
    y: [f64; N],
    k1: [f64; N],
    h: f64,
    initialized: bool,
    steps_taken: usize,
    err_old: f64,
}

impl<const N: usize> DormandPrince5<N> {
    pub fn new(t0: f64, y0: [f64; N], config: OdeConfig) -> Self {
        Self {
            h: config.initial_step.clamp(config.min_step, config.max_step),
            config,
            t: t0,
            y: y0,
            k1: [0.0; N],
            initialized: false,
            steps_taken: 0,
            err_old: 1e-4,
        }
    }

    pub fn t(&self) -> f64 {
        self.t
    }

    pub fn y(&self) -> &[f64; N] {
        &self.y
    }

    pub fn steps_taken(&self) -> usize {
        self.steps_taken
    }

    /// Advance by one accepted adaptive step (never exceeding `t_end`), returning `OdeStep` with
    /// continuous dense output, or `None` if `t >= t_end` or `max_steps` exceeded.
    pub fn step<F>(&mut self, rhs: &mut F, t_end: f64) -> Option<OdeStep<N>>
    where
        F: FnMut(f64, &[f64; N]) -> [f64; N],
    {
        if self.t >= t_end || self.steps_taken >= self.config.max_steps {
            return None;
        }
        if !self.initialized {
            self.k1 = rhs(self.t, &self.y);
            self.initialized = true;
        }

        // Dormand-Prince 5(4) Butcher tableau coefficients
        const C2: f64 = 1.0 / 5.0;
        const C3: f64 = 3.0 / 10.0;
        const C4: f64 = 4.0 / 5.0;
        const C5: f64 = 8.0 / 9.0;

        const A21: f64 = 1.0 / 5.0;

        const A31: f64 = 3.0 / 40.0;
        const A32: f64 = 9.0 / 40.0;

        const A41: f64 = 44.0 / 45.0;
        const A42: f64 = -56.0 / 15.0;
        const A43: f64 = 32.0 / 9.0;

        const A51: f64 = 19372.0 / 6561.0;
        const A52: f64 = -25360.0 / 2187.0;
        const A53: f64 = 64448.0 / 6561.0;
        const A54: f64 = -212.0 / 729.0;

        const A61: f64 = 9017.0 / 3168.0;
        const A62: f64 = -355.0 / 33.0;
        const A63: f64 = 46732.0 / 5247.0;
        const A64: f64 = 49.0 / 176.0;
        const A65: f64 = -5103.0 / 18656.0;

        const A71: f64 = 35.0 / 384.0;
        const A73: f64 = 500.0 / 1113.0;
        const A74: f64 = 125.0 / 192.0;
        const A75: f64 = -2187.0 / 6784.0;
        const A76: f64 = 11.0 / 84.0;

        // Error coefficients (b_i - b_i*)
        const E1: f64 = 71.0 / 57600.0;
        const E3: f64 = -71.0 / 16695.0;
        const E4: f64 = 71.0 / 1920.0;
        const E5: f64 = -17253.0 / 339200.0;
        const E6: f64 = 22.0 / 525.0;
        const E7: f64 = -1.0 / 40.0;

        // Dense output coefficients (Hairer-Nørsett-Wanner DOPRI5)
        const D1: f64 = -12715105075.0 / 11282082432.0;
        const D3: f64 = 87487479700.0 / 32700410799.0;
        const D4: f64 = -10690763975.0 / 1880347072.0;
        const D5: f64 = 701980252875.0 / 199316789632.0;
        const D6: f64 = -1453857185.0 / 822651844.0;
        const D7: f64 = 69997945.0 / 29380423.0;

        let mut h = self.h.min(t_end - self.t).min(self.config.max_step);

        for _rejects in 0..64 {
            let mut y_tmp = [0.0; N];

            for i in 0..N {
                y_tmp[i] = self.y[i] + h * A21 * self.k1[i];
            }
            let k2 = rhs(self.t + C2 * h, &y_tmp);

            for i in 0..N {
                y_tmp[i] = self.y[i] + h * (A31 * self.k1[i] + A32 * k2[i]);
            }
            let k3 = rhs(self.t + C3 * h, &y_tmp);

            for i in 0..N {
                y_tmp[i] = self.y[i] + h * (A41 * self.k1[i] + A42 * k2[i] + A43 * k3[i]);
            }
            let k4 = rhs(self.t + C4 * h, &y_tmp);

            for i in 0..N {
                y_tmp[i] = self.y[i]
                    + h * (A51 * self.k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]);
            }
            let k5 = rhs(self.t + C5 * h, &y_tmp);

            for i in 0..N {
                y_tmp[i] = self.y[i]
                    + h * (A61 * self.k1[i]
                        + A62 * k2[i]
                        + A63 * k3[i]
                        + A64 * k4[i]
                        + A65 * k5[i]);
            }
            let k6 = rhs(self.t + h, &y_tmp);

            let mut y_next = [0.0; N];
            for i in 0..N {
                y_next[i] = self.y[i]
                    + h * (A71 * self.k1[i]
                        + A73 * k3[i]
                        + A74 * k4[i]
                        + A75 * k5[i]
                        + A76 * k6[i]);
            }
            let k7 = rhs(self.t + h, &y_next);

            // Scaled RMS error norm
            let mut err_sq = 0.0;
            for i in 0..N {
                let err_i = h
                    * (E1 * self.k1[i]
                        + E3 * k3[i]
                        + E4 * k4[i]
                        + E5 * k5[i]
                        + E6 * k6[i]
                        + E7 * k7[i]);
                let sc = self.config.atol + self.config.rtol * self.y[i].abs().max(y_next[i].abs());
                let ratio = err_i / sc;
                err_sq += ratio * ratio;
            }
            let err = (err_sq / (N as f64)).sqrt();

            if err <= 1.0 || h <= self.config.min_step {
                let t0 = self.t;
                let t1 = self.t + h;
                let y0 = self.y;

                // Dense output coefficients
                let mut r1 = [0.0; N];
                let mut r2 = [0.0; N];
                let mut r3 = [0.0; N];
                let mut r4 = [0.0; N];
                let mut r5 = [0.0; N];
                for i in 0..N {
                    let ydiff = y_next[i] - y0[i];
                    let bspl = h * self.k1[i] - ydiff;
                    r1[i] = y0[i];
                    r2[i] = ydiff;
                    r3[i] = bspl;
                    r4[i] = -h * k7[i] + ydiff - bspl;
                    r5[i] = h
                        * (D1 * self.k1[i]
                            + D3 * k3[i]
                            + D4 * k4[i]
                            + D5 * k5[i]
                            + D6 * k6[i]
                            + D7 * k7[i]);
                }

                // PI step-size controller (Gustafsson)
                let fac_pi = if err > 1e-16 {
                    0.9 * err.powf(-0.14) * self.err_old.powf(0.08)
                } else {
                    5.0
                };
                self.err_old = err.max(1e-4);
                self.h = (h * fac_pi.clamp(0.2, 5.0)).clamp(self.config.min_step, self.config.max_step);

                self.t = t1;
                self.y = y_next;
                self.k1 = k7; // FSAL reuse
                self.steps_taken += 1;

                return Some(OdeStep {
                    t0,
                    t1,
                    y0,
                    y1: y_next,
                    r1,
                    r2,
                    r3,
                    r4,
                    r5,
                });
            } else {
                // Reject step and shrink
                let fac = (0.9 * err.powf(-0.2)).clamp(0.1, 0.5);
                h = (h * fac).max(self.config.min_step);
            }
        }
        None
    }
}

/// Adaptive Tsitouras 5(4) (`Tsit5`) ODE integrator with FSAL reuse and 3rd-order Hermite dense output.
///
/// Same 7-stage FSAL cost as DOPRI5 but with ~2x smaller principal local truncation error constants,
/// enabling larger adaptive steps on oscillatory 6DOF epicyclic nutation trajectories!
pub struct Tsit5<const N: usize> {
    config: OdeConfig,
    t: f64,
    y: [f64; N],
    k1: [f64; N],
    h: f64,
    initialized: bool,
    steps_taken: usize,
    err_old: f64,
}

impl<const N: usize> Tsit5<N> {
    pub fn new(t0: f64, y0: [f64; N], config: OdeConfig) -> Self {
        Self {
            h: config.initial_step.clamp(config.min_step, config.max_step),
            config,
            t: t0,
            y: y0,
            k1: [0.0; N],
            initialized: false,
            steps_taken: 0,
            err_old: 1e-4,
        }
    }

    pub fn t(&self) -> f64 {
        self.t
    }

    pub fn y(&self) -> &[f64; N] {
        &self.y
    }

    pub fn steps_taken(&self) -> usize {
        self.steps_taken
    }

    /// Advance by one accepted adaptive `Tsit5` step with continuous cubic Hermite dense output.
    pub fn step<F>(&mut self, rhs: &mut F, t_end: f64) -> Option<OdeStep<N>>
    where
        F: FnMut(f64, &[f64; N]) -> [f64; N],
    {
        if self.t >= t_end || self.steps_taken >= self.config.max_steps {
            return None;
        }
        if !self.initialized {
            self.k1 = rhs(self.t, &self.y);
            self.initialized = true;
        }

        // Exact Tsitouras (2011) 5(4) Butcher tableau coefficients
        const C2: f64 = 0.161;
        const C3: f64 = 0.327;
        const C4: f64 = 0.9;
        const C5: f64 = 0.980_025_540_904_509_7;

        const A21: f64 = 0.161;

        const A31: f64 = -0.008_480_655_492_356_989;
        const A32: f64 = 0.335_480_655_492_357;

        const A41: f64 = 2.897_153_057_105_493_5;
        const A42: f64 = -6.359_448_489_975_075;
        const A43: f64 = 4.362_295_432_869_581_5;

        const A51: f64 = 5.325_864_828_439_257;
        const A52: f64 = -11.748_883_564_062_828;
        const A53: f64 = 7.495_539_342_889_836_5;
        const A54: f64 = -0.092_495_066_361_755_25;

        const A61: f64 = 5.861_455_442_946_42;
        const A62: f64 = -12.920_969_317_847_11;
        const A63: f64 = 8.159_367_898_576_159;
        const A64: f64 = -0.071_584_973_281_401;
        const A65: f64 = -0.028_269_050_394_068_383;

        const B1: f64 = 0.096_460_766_818_065_23;
        const B2: f64 = 0.01;
        const B3: f64 = 0.479_889_650_414_499_6;
        const B4: f64 = 1.379_008_574_103_742;
        const B5: f64 = -3.290_069_515_436_081;
        const B6: f64 = 2.324_710_524_099_774;

        // Error coefficients (b_i - b_i*)
        const E1: f64 = 0.001_780_011_052_225_777_1;
        const E2: f64 = 0.000_816_434_459_656_746_9;
        const E3: f64 = -0.007_880_878_010_261_995;
        const E4: f64 = 0.144_711_007_173_262_9;
        const E5: f64 = -0.582_357_165_452_555_2;
        const E6: f64 = 0.458_082_105_929_186_97;
        const E7: f64 = -1.0 / 66.0;

        let mut h = self.h.min(t_end - self.t).min(self.config.max_step);

        for _rejects in 0..64 {
            let mut y_tmp = [0.0; N];

            for i in 0..N {
                y_tmp[i] = self.y[i] + h * A21 * self.k1[i];
            }
            let k2 = rhs(self.t + C2 * h, &y_tmp);

            for i in 0..N {
                y_tmp[i] = self.y[i] + h * (A31 * self.k1[i] + A32 * k2[i]);
            }
            let k3 = rhs(self.t + C3 * h, &y_tmp);

            for i in 0..N {
                y_tmp[i] = self.y[i] + h * (A41 * self.k1[i] + A42 * k2[i] + A43 * k3[i]);
            }
            let k4 = rhs(self.t + C4 * h, &y_tmp);

            for i in 0..N {
                y_tmp[i] = self.y[i]
                    + h * (A51 * self.k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]);
            }
            let k5 = rhs(self.t + C5 * h, &y_tmp);

            for i in 0..N {
                y_tmp[i] = self.y[i]
                    + h * (A61 * self.k1[i]
                        + A62 * k2[i]
                        + A63 * k3[i]
                        + A64 * k4[i]
                        + A65 * k5[i]);
            }
            let k6 = rhs(self.t + h, &y_tmp);

            let mut y_next = [0.0; N];
            for i in 0..N {
                y_next[i] = self.y[i]
                    + h * (B1 * self.k1[i]
                        + B2 * k2[i]
                        + B3 * k3[i]
                        + B4 * k4[i]
                        + B5 * k5[i]
                        + B6 * k6[i]);
            }
            let k7 = rhs(self.t + h, &y_next);

            let mut err_sq = 0.0;
            for i in 0..N {
                let err_i = h
                    * (E1 * self.k1[i]
                        + E2 * k2[i]
                        + E3 * k3[i]
                        + E4 * k4[i]
                        + E5 * k5[i]
                        + E6 * k6[i]
                        + E7 * k7[i]);
                let sc = self.config.atol + self.config.rtol * self.y[i].abs().max(y_next[i].abs());
                let ratio = err_i / sc;
                err_sq += ratio * ratio;
            }
            let err = (err_sq / (N as f64)).sqrt();

            if err <= 1.0 || h <= self.config.min_step {
                let t0 = self.t;
                let t1 = self.t + h;
                let y0 = self.y;

                // Cubic Hermite dense output (r5 = 0 gives exact C1 cubic Hermite matching y0, y1, k1, k7!)
                let mut r1 = [0.0; N];
                let mut r2 = [0.0; N];
                let mut r3 = [0.0; N];
                let mut r4 = [0.0; N];
                let r5 = [0.0; N];
                for i in 0..N {
                    let ydiff = y_next[i] - y0[i];
                    let bspl = h * self.k1[i] - ydiff;
                    r1[i] = y0[i];
                    r2[i] = ydiff;
                    r3[i] = bspl;
                    r4[i] = -h * k7[i] + ydiff - bspl;
                }

                let fac_pi = if err > 1e-16 {
                    0.9 * err.powf(-0.14) * self.err_old.powf(0.08)
                } else {
                    5.0
                };
                self.err_old = err.max(1e-4);
                self.h = (h * fac_pi.clamp(0.2, 5.0)).clamp(self.config.min_step, self.config.max_step);

                self.t = t1;
                self.y = y_next;
                self.k1 = k7;
                self.steps_taken += 1;

                return Some(OdeStep {
                    t0,
                    t1,
                    y0,
                    y1: y_next,
                    r1,
                    r2,
                    r3,
                    r4,
                    r5,
                });
            } else {
                let fac = (0.9 * err.powf(-0.2)).clamp(0.1, 0.5);
                h = (h * fac).max(self.config.min_step);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonic_oscillator_accuracy_and_dense_output() {
        // y'' = -y, y(0) = 1, y'(0) = 0 -> y(t) = cos(t), y'(t) = -sin(t)
        let cfg = OdeConfig {
            rtol: 1e-10,
            atol: 1e-12,
            max_step: 0.5,
            ..Default::default()
        };
        let mut solver = DormandPrince5::new(0.0, [1.0, 0.0], cfg);
        let t_end = 10.0;
        let mut max_dense_err = 0.0_f64;
        while let Some(step) = solver.step(&mut |_t, y| [y[1], -y[0]], t_end) {
            let tm = 0.5 * (step.t0 + step.t1);
            let ym = step.interpolate(tm);
            max_dense_err = max_dense_err.max((ym[0] - tm.cos()).abs());
        }
        assert!((solver.y()[0] - t_end.cos()).abs() < 1e-8);
        assert!(max_dense_err < 1e-6, "Dense error was {max_dense_err}");
    }
}
