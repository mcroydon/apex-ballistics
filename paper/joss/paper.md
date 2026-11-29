---
title: 'APEX Ballistics: A Zero-Dependency Rust and WebAssembly Suite for 6DOF Exterior Ballistics, Multi-Fidelity Neural Aerodynamics, and Bayesian Trajectory Inference'
tags:
  - Rust
  - WebAssembly
  - exterior ballistics
  - 6DOF flight mechanics
  - computational fluid dynamics
  - physics-informed neural networks
  - Bayesian inference
authors:
  - name: Matt Croydon
    orcid: 0000-0003-4281-0223
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 29 November 2026
bibliography: paper.bib
---

# Summary

High-precision exterior ballistics for spin-stabilized projectiles couples compressible transonic and supersonic aerodynamics, gyroscopic rigid-body flight dynamics, moist-air atmospheric thermodynamics, and inverse statistical calibration [@mccoy1999modern; @carlucci2018ballistics]. **APEX Ballistics** is an open-source, zero-dependency Rust workspace (`apex-ballistics-*`) compiled simultaneously to a native command-line testbench (`apex-ballistics`) and a `362 KB` browser-native WebAssembly (`apex-ballistics-wasm`) + React/TypeScript workbench.

The library implements four selectable exterior trajectory solvers—3DOF Point Mass, Modified Point Mass (MPM/4DOF) [@lieske1966mpm], Non-Rolling Rigid-Body 6DOF [@mccoy1999modern], and Full Rolling Asymmetric 6DOF—alongside CIPM-2007 moist-air thermodynamics [@picard2008cipm], Cramer humid speed of sound [@cramer1993speed], WGS-84 curved-Earth geodesy, single-pass vectorized forward-mode automatic differentiation (`DualVec<K>`), 5-parameter multi-session Bayesian Maximum A Posteriori (MAP) truing, 12D Halton Quasi-Monte Carlo [@halton1960efficiency] Weapon Employment Zone (WEZ) analysis with spatially correlated AR(1) and bimodal wind fields, lumped-parameter interior ballistics with 12-element tapered barrel finite-element harmonics, and an embedded multi-fidelity Gray-Box Physics-Informed Neural Network (PINN) + online radial-basis-function (RBF) Gaussian Process aerodynamic engine [@raissi2019pinn; @rasmussen2006gp]. All aerodynamic models are verified against a 64-case axisymmetric compressible Menter SST $k$-$\omega$ Navier–Stokes RANS campaign in `SU2 v8.6.0` [@economon2016su2; @menter1994sst] and public-domain Ballistic Research Laboratory (BRL) spark-range datasets [@mccoy1981mcdrag; @mccoy1988brl3733].

# Statement of need

Aerospace researchers, applied physicists, and computational flight-mechanics practitioners studying spin-stabilized projectiles lack an auditable, high-performance, open-source platform that bridges simplified point-mass calculators and heavyweight CFD/6DOF defense codes. Two specific methodological gaps motivate this software:

1. **Interactive 6DOF and Multi-Fidelity Aerodynamics without Proprietary Lock-In:** Evaluating transonic dynamic stability—such as Murphy's stability margin [@murphy1963free] and Magnus-driven limit-cycle yaw growth for steep-boattail projectiles [@mccoy1988brl3733]—requires full 6DOF integration and Mach-dependent tables for up to ten aerodynamic derivatives. Existing public tools either stop at 3DOF point-mass equations or require expensive proprietary aerodynamic decks.
2. **Principled Inverse Calibration and Correlated Wind Uncertainty:** Conventional ballistic "truing" adjusts a single drag or velocity parameter from single-session observations [@litz2015applied], aliasing mechanical optic tracking errors and propellant temperature sensitivity into biased drag estimates. Similarly, standard WEZ hit-probability tools assume spatially uniform crosswind error along the entire flight path, mischaracterizing downrange turbulent correlation and canyon wind reversals.

APEX Ballistics fills these gaps by exposing reproducible 6DOF flight mechanics, multi-fidelity neural/Gaussian-Process aerodynamics, exact automatic differentiation, multi-session Bayesian truing, and correlated QMC WEZ simulation in a single zero-dependency Rust codebase that runs identically on native workstations and client-side web browsers.

# State of the field

Existing ballistics software falls into three distinct ecosystems, none of which unifies zero-dependency rigid-body 6DOF flight mechanics, multi-fidelity Navier–Stokes RANS + PINN aerodynamics, forward-mode automatic differentiation, and multi-session Bayesian inference:

- **Commercial and Closed-Source Ballistic Solvers** (e.g., *Applied Ballistics*, *Hornady 4DOF*, *PRODAS*, and *JBM Ballistics*): Widely used in precision shooting and defense engineering, these tools provide validated 3DOF, MPM, or proprietary 6DOF capabilities, but their source code, aerodynamic synthesis pipelines, and calibration algorithms are closed or restricted, precluding reproducible academic modification, automatic differentiation, or custom Bayesian likelihoods.
- **Open-Source Small-Arms Libraries** (e.g., `ballistics-engine` [@jokela2025ballisticsengine], `py-ballisticcalc` / `bclibc` [@omurphy2024pyballisticcalc], and standalone `McDrag` ports): `ballistics-engine` is a capable Rust library with WebAssembly, Python, and C bindings implementing 3DOF and 4DOF trajectory integration, G1/G7/custom drag curves, atmospheric models, and Monte Carlo dispersion, while `py-ballisticcalc` and its C++ core `bclibc` provide well-maintained 3DOF point-mass solvers across Python and embedded targets. However, these libraries do not implement full non-rolling or rolling asymmetric quaternion 6DOF rigid-body dynamics (for transonic limit-cycle yaw growth, Murphy dynamic stability, or CG-eccentricity dispersion), multi-fidelity RANS-anchored neural/Gaussian-Process aerodynamic synthesis, single-pass forward-mode automatic differentiation, multi-session Bayesian MAP truing, or spatially correlated AR(1) / bimodal QMC wind fields.
- **General-Purpose CFD and Rocketry Suites** (e.g., `SU2` [@economon2016su2], `OpenFOAM`, and 6DOF rocketry codes such as `MAPLEAF` [@stoldt2021mapleaf]): General CFD solvers provide high-fidelity flow solutions but require minutes per Mach point and do not perform interactive 6DOF trajectory integration or inverse calibration, while open 6DOF rocketry simulators target fin-stabilized launch vehicles rather than high-spin-rate projectiles dominated by transonic Magnus moments and boattail separation.

Rather than bolting an external Python optimization wrapper onto a 3DOF or 4DOF library, APEX Ballistics was architected from first principles in zero-dependency Rust so that identical double-precision 6DOF physics, L1-cached aerodynamic tables, forward-mode dual vectors, embedded multi-fidelity PINN weights, and Bayesian/QMC inference compile cleanly to both native binaries and a standalone WebAssembly workbench.

# Software design

APEX Ballistics is organized as a modular 10-crate Cargo workspace with **zero external Rust crate dependencies**, eliminating supply-chain fragility and simplifying reproducible builds and `wasm32-unknown-unknown` compilation:

- `apex-ballistics-units`: Strict SI unit conversions, 3D vectors, unit quaternions, stack-allocated forward-mode `Dual` and `DualVec<K>` numbers, monotone PCHIP splines [@fritsch1980pchip], and adaptive `DormandPrince5` / `Tsit5` ODE integrators [@tsitouras2011runge] with 4th-order dense output.
- `apex-ballistics-env`: CIPM-2007 moist-air density [@picard2008cipm], Cramer humid speed of sound [@cramer1993speed], vertical tropospheric lapse rates and radiosonde soundings, optical mirage estimation, terrain-conforming canyon atmospheric boundary-layer wind profiles, and WGS-84 curved-Earth gravity and Coriolis/Eötvös geodesy.
- `apex-ballistics-aero`: BRL G1/G7 drag tables, solid-of-revolution inertia integration, ARBRL-TR-02293 `McDrag` [@mccoy1981mcdrag] with Van Driest II Reynolds skin-friction scaling, L1-cached `FastAeroTable` (256 uniform Mach bins, `~20 KB`) for $O(1)$ ODE stage lookups, and the embedded `11.2 KB` multi-fidelity Gray-Box PINN (`AeroResidualNet`).
- `apex-ballistics-cfd`: An 80-station compressible axisymmetric reduced-order flow solver plus a multi-threaded pure-Rust AdamW PINN trainer supporting fidelity-separated per-output supervision masking to fuse low-fidelity flow derivatives with external `SU2` Navier–Stokes RANS CSV datasets.
- `apex-ballistics-exterior`: Unified 3DOF, 4DOF MPM, Non-Rolling 6DOF, and Full Rolling Asymmetric 6DOF solvers, 2D zeroing, moving-target lead, Danger Space, and Maximum Point-Blank Range utilities. Non-rolling 6DOF solves 1,000–2,000-yard trajectories in `11–20 ms` natively.
- `apex-ballistics-infer`: Single-pass `DualVec<4>` trajectory sensitivities, single- and multi-session regularized Gauss–Newton Bayesian MAP truing with Laplace posterior covariances, Doppler radar `C_d(M)` extraction, online RBF Gaussian Process `C_d(M)` residual learning, and 12D Halton QMC WEZ simulation.
- `apex-ballistics-internal` & `apex-ballistics-terminal`: Lumped-parameter thermodynamic internal ballistics, 12-element tapered Euler–Bernoulli barrel FEM with suppressor tip mass, transitional muzzle-plume coupling, chronograph powder-lot calibration, and civilian target-steel / gelatin terminal models.
- `apex-ballistics-cli` & `apex-ballistics-wasm`: Command-line benchmark/validation suite (`49` automated unit and physics verification tests across the workspace) and a zero-dependency WebAssembly `cdylib` (`362 KB`) powering the client-side Web Worker + React/TypeScript workbench (`web/`).

Key design trade-offs prioritized deterministic reproducibility, browser portability, and transparent uncertainty quantification: using an analytical `McDrag` baseline plus bounded `tanh` neural residuals guarantees physically sane asymptotics outside the training hull, while baking PCHIP splines into L1-resident tables enables interactive 6DOF execution inside a browser Web Worker without a backend server.

# Research impact statement

APEX Ballistics provides an immediately usable, end-to-end reproducible research platform for computational flight mechanics and scientific machine learning. Alongside the software repository, we provide a fully reproducible compressible RANS verification pipeline (`tools/cfd/`) comprising a 5-block conforming structured quadrilateral mesh generator, a three-level Roache (1998) Grid Convergence Index (GCI) verification study [@roache1998verification; @celik2008procedure] achieving $\mathrm{GCI}_{\mathrm{fine}} = 2.29\%$ at Mach `1.50` and `-2.34%` transonic peak agreement against BRL G7, and a 64-case axisymmetric SST $k$-$\omega$ RANS dataset spanning 8 projectile geometries across Mach `0.60–2.60` (matching the BRL-MR-3733 168-grain transonic peak within `0.95%`).

Using this dataset, our fidelity-separated output-masking ablation demonstrated that unmasked low+high-fidelity mixing degrades unseen-geometry RANS drag accuracy (`-21.2%`), whereas fidelity-separated masking reduces aggregate 64-case RANS $C_{D0}$ RMSE by `68.6%` ($0.0615 \to 0.0193$) and zero-shot unseen in-hull RMSE by `52.6%` ($0.0570 \to 0.0270$, further cut to `0.0038` with 4-point online GP adaptation). The accompanying `apex-ballistics paper-bench` command and automated PGFPlots pipeline reproduce every table and figure in our companion Zenodo preprint [@croydon2026apexpreprint] directly from the verified Rust engine.

# AI usage disclosure

Large-language-model coding and writing assistance (Google Antigravity / Gemini) was used to accelerate Rust crate scaffolding, TypeScript/React workbench implementation, SU2 automation scripts, and manuscript drafting. All governing physical equations, numerical schemes, SU2 RANS mesh and solver configurations, automated verification tests, and benchmark interpretations were directed, executed, inspected, and verified by the author, who assumes full responsibility for the software and manuscript.

# Acknowledgements

The author acknowledges the open-source `SU2` development team for providing an accessible, high-fidelity compressible RANS solver, as well as the foundational public-domain exterior ballistics reports published by the U.S.\ Army Ballistic Research Laboratory.

# References
