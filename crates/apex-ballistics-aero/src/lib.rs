//! Aerodynamic models, standard BRL G1/G7 drag tables, Custom Drag Models (CDMs),
//! parametric bullet mass/inertia integration, McDrag/McCoy semi-empirical 6DOF
//! derivative synthesis, and literature reference projectile decks.

pub mod drag_tables;
pub mod fast_table;
pub mod geometry;
pub mod mcdrag;
pub mod presets;
pub mod surrogate;
pub mod synthesizer;

pub use drag_tables::{DragModel, StandardDragFunction, g1_cd, g7_cd};
pub use fast_table::FastAeroTable;
pub use geometry::{BulletConstruction, BulletGeometry, MassProperties};
pub use mcdrag::{
    McDragBreakdown, mcdrag_breakdown, mcdrag_breakdown_icao, reynolds_skin_friction_delta,
    wetted_area_ratio,
};
pub use presets::ReferenceProjectile;
pub use surrogate::{AeroResidual, AeroResidualNet, synthesize_with_surrogate};
pub use synthesizer::{AeroCoefficients, AeroDeck, FidelityTier, ProjectileModel};
