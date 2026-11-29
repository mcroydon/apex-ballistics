//! Core physical constants, unit conversions, 3D vector/quaternion math,
//! monotone PCHIP spline interpolation, dual numbers (forward-mode AD),
//! and adaptive Dormand-Prince 5(4) ODE integration with continuous dense output.
//!
//! All internal calculations use strict SI units (`m`, `kg`, `s`, `rad`, `K`, `Pa`).

pub mod math;
pub mod ode;
pub mod spline;
pub mod units;

pub use math::{Dual, DualVec, Quat, Vec3};
pub use ode::{DormandPrince5, OdeConfig, OdeStep, Tsit5};
pub use spline::PchipSpline;
pub use units::*;
