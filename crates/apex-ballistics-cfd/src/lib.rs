//! High-fidelity axisymmetric compressible aerodynamics solver & pure-Rust multi-threaded
//! Physics-Informed Neural Network (PINN) surrogate trainer for Tier 3 6DOF aerodynamics.
//!
//! Components:
//! - `flow_solver`: 80-station body-of-revolution compressible aerodynamics solver combining
//!   tangent-cone / Prandtl-Meyer shock-expansion pressure integration, Whitcomb/Sears-Haack
//!   transonic area-rule wave drag, Van Driest II local boundary-layer skin friction,
//!   distributed slender-body / second-order crossflow loading (`CL_alpha`, `CM_alpha0`, `CM_q`),
//!   and rotating boundary-layer Magnus moment integration (`CM_p_alpha0`).
//! - `dataset`: Halton space-filling corpus generator across the full small-arms/ELR geometry
//!   envelope + authoritative BRL ground-truth anchors (G1, G7, BRL-MR-3733 168gr SMK).
//! - `trainer`: Exact analytical backpropagation + AdamW + cosine LR + Mach-smoothness physics
//!   regularization training `AeroResidualNet` (`9 -> 24 -> 24 -> 5`) across all CPU cores.

pub mod dataset;
pub mod flow_solver;
pub mod trainer;

pub use dataset::{
    AeroSample, CorpusSplit, RansRecord, append_rans_anchors, generate_corpus, load_rans_csv,
};
pub use flow_solver::{FlowSolution, solve_axisymmetric_flow};
pub use trainer::{TrainConfig, TrainReport, train_pinn_surrogate};
