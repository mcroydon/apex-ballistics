//! Piecewise Cubic Hermite Interpolating Polynomial (PCHIP) spline.
//!
//! PCHIP preserves monotonicity and prevents Gibbs-like overshoot across sharp
//! transonic drag rises (Mach 0.85 - 1.15), making it ideal for aerodynamic tables.

#[derive(Debug, Clone)]
pub struct PchipSpline {
    xs: Vec<f64>,
    ys: Vec<f64>,
    ds: Vec<f64>, // derivatives at knots
}

impl PchipSpline {
    /// Construct a PCHIP spline from strictly increasing `xs` and corresponding `ys`.
    pub fn new(xs: Vec<f64>, ys: Vec<f64>) -> Result<Self, &'static str> {
        let n = xs.len();
        if n < 2 || n != ys.len() {
            return Err("PCHIP spline requires >= 2 matching (x, y) points");
        }
        for i in 0..(n - 1) {
            if !(xs[i + 1] > xs[i]) {
                return Err("PCHIP x knots must be strictly increasing");
            }
        }

        let mut h = vec![0.0; n - 1];
        let mut delta = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            h[i] = xs[i + 1] - xs[i];
            delta[i] = (ys[i + 1] - ys[i]) / h[i];
        }

        let mut ds = vec![0.0; n];
        if n == 2 {
            ds[0] = delta[0];
            ds[1] = delta[0];
        } else {
            // Fritsch-Carlson weighted harmonic mean for interior slopes
            for k in 1..(n - 1) {
                if delta[k - 1] * delta[k] > 0.0 {
                    let w1 = 2.0 * h[k] + h[k - 1];
                    let w2 = h[k] + 2.0 * h[k - 1];
                    ds[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
                } else {
                    ds[k] = 0.0;
                }
            }
            // Non-centered three-point shape-preserving endpoint slopes (Moler/MATLAB PCHIP)
            ds[0] = endpoint_slope(h[0], h[1], delta[0], delta[1]);
            ds[n - 1] = endpoint_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
        }

        Ok(Self { xs, ys, ds })
    }

    /// Construct directly from a slice of `(x, y)` pairs.
    pub fn from_pairs(pairs: &[(f64, f64)]) -> Result<Self, &'static str> {
        let mut xs = Vec::with_capacity(pairs.len());
        let mut ys = Vec::with_capacity(pairs.len());
        for &(x, y) in pairs {
            xs.push(x);
            ys.push(y);
        }
        Self::new(xs, ys)
    }

    /// Evaluate the spline at `x`, clamping cleanly to endpoint values outside the table domain.
    #[inline]
    pub fn eval(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.ys[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1];
        }
        let idx = self.find_interval(x);
        self.eval_at_interval(idx, x)
    }

    /// O(1) cached-index evaluation optimized for monotonically varying queries (such as Mach
    /// number or altitude inside ODE inner loops). Updates `hint` in place.
    #[inline]
    pub fn eval_cached(&self, x: f64, hint: &mut usize) -> f64 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            *hint = 0;
            return self.ys[0];
        }
        if x >= self.xs[n - 1] {
            *hint = n - 2;
            return self.ys[n - 1];
        }
        let mut idx = (*hint).min(n - 2);
        if !(x >= self.xs[idx] && x <= self.xs[idx + 1]) {
            // Fast 1-step neighbor check before binary search
            if idx > 0 && x >= self.xs[idx - 1] && x <= self.xs[idx] {
                idx -= 1;
            } else if idx + 2 < n && x >= self.xs[idx + 1] && x <= self.xs[idx + 2] {
                idx += 1;
            } else {
                idx = self.find_interval(x);
            }
            *hint = idx;
        }
        self.eval_at_interval(idx, x)
    }

    #[inline]
    fn eval_at_interval(&self, idx: usize, x: f64) -> f64 {
        let h = self.xs[idx + 1] - self.xs[idx];
        let t = (x - self.xs[idx]) / h;
        let t2 = t * t;
        let t3 = t2 * t;

        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;

        h00 * self.ys[idx]
            + h10 * h * self.ds[idx]
            + h01 * self.ys[idx + 1]
            + h11 * h * self.ds[idx + 1]
    }

    /// Evaluate both value `f(x)` and derivative `f'(x)` at `x`.
    #[inline]
    pub fn eval_with_deriv(&self, x: f64) -> (f64, f64) {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return (self.ys[0], 0.0);
        }
        if x >= self.xs[n - 1] {
            return (self.ys[n - 1], 0.0);
        }
        let idx = self.find_interval(x);
        let h = self.xs[idx + 1] - self.xs[idx];
        let t = (x - self.xs[idx]) / h;
        let t2 = t * t;
        let t3 = t2 * t;

        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;

        let val = h00 * self.ys[idx]
            + h10 * h * self.ds[idx]
            + h01 * self.ys[idx + 1]
            + h11 * h * self.ds[idx + 1];

        let dh00 = 6.0 * t2 - 6.0 * t;
        let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
        let dh01 = -6.0 * t2 + 6.0 * t;
        let dh11 = 3.0 * t2 - 2.0 * t;

        let deriv = (dh00 * self.ys[idx]
            + dh10 * h * self.ds[idx]
            + dh01 * self.ys[idx + 1]
            + dh11 * h * self.ds[idx + 1])
            / h;

        (val, deriv)
    }

    pub fn domain(&self) -> (f64, f64) {
        (self.xs[0], self.xs[self.xs.len() - 1])
    }

    pub fn knots(&self) -> (&[f64], &[f64]) {
        (&self.xs, &self.ys)
    }

    #[inline]
    fn find_interval(&self, x: f64) -> usize {
        // Binary search for largest i with xs[i] <= x
        let mut lo = 0usize;
        let mut hi = self.xs.len() - 1;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if self.xs[mid] <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

fn endpoint_slope(h0: f64, h1: f64, del0: f64, del1: f64) -> f64 {
    let mut d = ((2.0 * h0 + h1) * del0 - h0 * del1) / (h0 + h1);
    if d.signum() != del0.signum() {
        d = 0.0;
    } else if (del0.signum() != del1.signum()) && (d.abs() > (3.0 * del0).abs()) {
        d = 3.0 * del0;
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pchip_preserves_monotonicity_across_sharp_step() {
        // Mimics a sharp transonic drag rise
        let pairs = [
            (0.80, 0.12),
            (0.90, 0.15),
            (0.95, 0.28),
            (1.00, 0.38),
            (1.05, 0.40),
        ];
        let s = PchipSpline::from_pairs(&pairs).unwrap();
        let mut prev = s.eval(0.80);
        for i in 1..=250 {
            let x = 0.80 + 0.25 * (i as f64) / 250.0;
            let val = s.eval(x);
            assert!(
                val >= prev - 1e-12,
                "Non-monotone overshoot at x={x}: {val} < {prev}"
            );
            prev = val;
        }
    }
}
