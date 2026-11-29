//! Exterior ballistics simulation engine supporting three selectable fidelity tiers:
//! 1. **3DOF Point Mass** (`SolverMode::PointMass3Dof`)
//! 2. **Modified Point Mass / 4DOF** (`SolverMode::ModifiedPointMass4Dof`, NATO STANAG 4355)
//! 3. **Full Non-Rolling Rigid-Body 6DOF** (`SolverMode::RigidBody6Dof`, McCoy Ch. 9)
//!
//! Includes adaptive Dormand-Prince 5(4) integration with dense-output target-plane crossing,
//! exact zeroing & firing-solution root-finding, aerodynamic jump, cant/incline geometry,
//! and real-time transonic gyroscopic (`Sg`) & dynamic (`Sd`) stability diagnostics.

pub mod field_tools;
pub mod solvers;
pub mod types;
pub mod zeroing;

pub use field_tools::{
    DangerSpaceReport, MovingTargetSolution, MpbrReport, compute_danger_space, compute_mpbr,
    solve_moving_target_lead,
};
pub use solvers::{simulate_trajectory, stability_at};
pub use types::{
    FiringSolution, LaunchConditions, SolverConfig, SolverMode, StabilityMetrics, Trajectory,
    TrajectoryPoint,
};
pub use zeroing::{
    solve_firing_solution, solve_firing_solution_with_zero_env, solve_zero, solve_zero_2d,
};
