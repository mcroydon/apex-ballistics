//! 3D vector, unit quaternion, and forward-mode automatic differentiation (`Dual`) math.

use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// 3-component `f64` vector.
///
/// Ballistic local coordinate convention used throughout the engine:
/// - `x`: Downrange (along horizontal projection of line of fire)
/// - `y`: Vertical Up (opposing gravity)
/// - `z`: Horizontal Right (forming a right-handed system: `x × y = z`)
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let n = self.norm();
        if n > 0.0 {
            self / n
        } else {
            Self::ZERO
        }
    }

    #[inline]
    pub fn lerp(self, rhs: Self, t: f64) -> Self {
        self + (rhs - self) * t
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Mul<Vec3> for f64 {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        Vec3::new(self * v.x, self * v.y, self * v.z)
    }
}

impl Div<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, s: f64) -> Self {
        let inv = 1.0 / s;
        Self::new(self.x * inv, self.y * inv, self.z * inv)
    }
}

/// Unit quaternion `[w, x, y, z]` representing 3D attitude without gimbal lock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Quat {
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline]
    pub const fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { w, x, y, z }
    }

    #[inline]
    pub fn from_axis_angle(axis: Vec3, angle_rad: f64) -> Self {
        let u = axis.normalized();
        let half = 0.5 * angle_rad;
        let (s, c) = half.sin_cos();
        Self::new(c, u.x * s, u.y * s, u.z * s)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let n = self.norm();
        if n > 0.0 {
            Self::new(self.w / n, self.x / n, self.y / n, self.z / n)
        } else {
            Self::IDENTITY
        }
    }

    #[inline]
    pub fn conjugate(self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    /// Rotate vector `v` from body frame to inertial frame: `q * (0, v) * q*`.
    #[inline]
    pub fn rotate_vec(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = 2.0 * qv.cross(v);
        v + self.w * t + qv.cross(t)
    }

    /// Quaternion time derivative `dq/dt = 0.5 * q ⊗ (0, omega_body)`.
    #[inline]
    pub fn derivative_body_omega(self, omega_body: Vec3) -> Self {
        let p = omega_body.x;
        let q = omega_body.y;
        let r = omega_body.z;
        Self::new(
            0.5 * (-self.x * p - self.y * q - self.z * r),
            0.5 * (self.w * p + self.y * r - self.z * q),
            0.5 * (self.w * q - self.x * r + self.z * p),
            0.5 * (self.w * r + self.x * q - self.y * p),
        )
    }
}

impl Mul for Quat {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        )
    }
}

/// First-order dual number `val + eps * der` for exact forward-mode automatic differentiation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Dual {
    pub val: f64,
    pub der: f64,
}

impl Dual {
    #[inline]
    pub const fn constant(val: f64) -> Self {
        Self { val, der: 0.0 }
    }
    #[inline]
    pub const fn variable(val: f64) -> Self {
        Self { val, der: 1.0 }
    }
    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        Self {
            val: s,
            der: if s > 0.0 { 0.5 * self.der / s } else { 0.0 },
        }
    }
    #[inline]
    pub fn sin(self) -> Self {
        Self {
            val: self.val.sin(),
            der: self.val.cos() * self.der,
        }
    }
    #[inline]
    pub fn cos(self) -> Self {
        Self {
            val: self.val.cos(),
            der: -self.val.sin() * self.der,
        }
    }
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.val.exp();
        Self {
            val: e,
            der: e * self.der,
        }
    }
    #[inline]
    pub fn powf(self, p: f64) -> Self {
        Self {
            val: self.val.powf(p),
            der: p * self.val.powf(p - 1.0) * self.der,
        }
    }
}

impl Add for Dual {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val + rhs.val,
            der: self.der + rhs.der,
        }
    }
}

impl Sub for Dual {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val - rhs.val,
            der: self.der - rhs.der,
        }
    }
}

impl Mul for Dual {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            val: self.val * rhs.val,
            der: self.val * rhs.der + self.der * rhs.val,
        }
    }
}

impl Div for Dual {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self {
            val: self.val / rhs.val,
            der: (self.der * rhs.val - self.val * rhs.der) / (rhs.val * rhs.val),
        }
    }
}

/// Stack-allocated vector forward-mode AD number carrying `val` and `K` simultaneous directional derivatives.
/// Enables computing an entire `K`-column Jacobian in a **single** ODE forward pass!
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualVec<const K: usize> {
    pub val: f64,
    pub der: [f64; K],
}

impl<const K: usize> DualVec<K> {
    #[inline]
    pub const fn constant(val: f64) -> Self {
        Self { val, der: [0.0; K] }
    }

    #[inline]
    pub fn variable(val: f64, idx: usize) -> Self {
        let mut der = [0.0; K];
        if idx < K {
            der[idx] = 1.0;
        }
        Self { val, der }
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        let scale = if s > 0.0 { 0.5 / s } else { 0.0 };
        let mut der = [0.0; K];
        for i in 0..K {
            der[i] = self.der[i] * scale;
        }
        Self { val: s, der }
    }

    #[inline]
    pub fn sin(self) -> Self {
        let (s, c) = self.val.sin_cos();
        let mut der = [0.0; K];
        for i in 0..K {
            der[i] = c * self.der[i];
        }
        Self { val: s, der }
    }

    #[inline]
    pub fn cos(self) -> Self {
        let (s, c) = self.val.sin_cos();
        let mut der = [0.0; K];
        for i in 0..K {
            der[i] = -s * self.der[i];
        }
        Self { val: c, der }
    }
}

impl<const K: usize> Add for DualVec<K> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut der = [0.0; K];
        for i in 0..K {
            der[i] = self.der[i] + rhs.der[i];
        }
        Self {
            val: self.val + rhs.val,
            der,
        }
    }
}

impl<const K: usize> Sub for DualVec<K> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut der = [0.0; K];
        for i in 0..K {
            der[i] = self.der[i] - rhs.der[i];
        }
        Self {
            val: self.val - rhs.val,
            der,
        }
    }
}

impl<const K: usize> Mul for DualVec<K> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut der = [0.0; K];
        for i in 0..K {
            der[i] = self.val * rhs.der[i] + self.der[i] * rhs.val;
        }
        Self {
            val: self.val * rhs.val,
            der,
        }
    }
}

impl<const K: usize> Div for DualVec<K> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = 1.0 / rhs.val;
        let inv2 = inv * inv;
        let mut der = [0.0; K];
        for i in 0..K {
            der[i] = (self.der[i] * rhs.val - self.val * rhs.der[i]) * inv2;
        }
        Self {
            val: self.val * inv,
            der,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::FRAC_PI_2;

    #[test]
    fn right_handed_cross() {
        assert_eq!(Vec3::X.cross(Vec3::Y), Vec3::Z);
        assert_eq!(Vec3::Y.cross(Vec3::Z), Vec3::X);
        assert_eq!(Vec3::Z.cross(Vec3::X), Vec3::Y);
    }

    #[test]
    fn quaternion_rotation_90_deg() {
        let q = Quat::from_axis_angle(Vec3::Z, FRAC_PI_2);
        let r = q.rotate_vec(Vec3::X);
        assert!(r.x.abs() < 1e-12);
        assert!((r.y - 1.0).abs() < 1e-12);
        assert!(r.z.abs() < 1e-12);
    }

    #[test]
    fn dual_derivative_accuracy() {
        let x = Dual::variable(2.0);
        // f(x) = x^2 * exp(x) -> f'(x) = (2x + x^2) * exp(x)
        let f = (x * x) * x.exp();
        let expected = (4.0 + 4.0) * 2.0_f64.exp();
        assert!((f.der - expected).abs() < 1e-12);
    }
}
