//! Parameter estimation, calibration, and uncertainty quantification:
//! - Regularized Bayesian Multi-Range Truing (Levenberg-Marquardt MAP + Laplace posterior uncertainty)
//! - Doppler radar velocity-decay drag curve (`Cd(M)`) extraction
//! - Quasi-Monte Carlo (Halton low-discrepancy) Weapon Employment Zone (WEZ) hit probability & error budget

pub mod doppler;
pub mod dual_ad;
pub mod gp_cdm;
pub mod truing;
pub mod wez;

pub use doppler::{DopplerTrackPoint, extract_cd_curve_from_doppler};
pub use dual_ad::{
    DualDropSensitivity, SensitivityParam, VectorDropSensitivity, dual_drop_sensitivities,
    dual_vec_drop_sensitivities,
};
pub use gp_cdm::{CdObservation, GpDragResidual};
pub use truing::{
    MultiSessionObservation, MultiSessionPriors, MultiSessionTruingResult, RangeObservation,
    TruingPriors, TruingResult, bayesian_multi_range_true, bayesian_multi_session_true,
};
pub use wez::{ErrorContribution, TargetShape, WezConfig, WezResult, WezUncertainty, run_wez_qmc};
