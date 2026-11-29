# APEX Ballistics — State-of-the-Art Precision Rifle & ELR 6DOF Ballistic Engine

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24657214.svg)](https://doi.org/10.5281/zenodo.24657214)
[![Crates.io](https://img.shields.io/crates/v/apex-ballistics-cli.svg)](https://crates.io/crates/apex-ballistics-cli)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A zero-dependency Rust workspace implementing a leading-edge exterior, internal, terminal, and inferential ballistics engine—built CLI-first for rigorous testing against literature & industry standards, and structured for zero-copy WebAssembly (`wasm32`) + TypeScript/React deployment.

> **Preprint:** Matt Croydon (2026), *Multi-Fidelity Physics-Informed Aerodynamics, Real-Time 6DOF Flight Mechanics, and Bayesian Trajectory Inference for Spin-Stabilized Projectiles in Zero-Dependency Rust and WebAssembly*, Zenodo, DOI: [10.5281/zenodo.24657214](https://doi.org/10.5281/zenodo.24657214).

![APEX Ballistics WebAssembly 6DOF Workbench](docs/workbench-screenshot.png)

## Workspace Architecture

| Crate | Purpose |
| :--- | :--- |
| `apex-ballistics-units` | Strict SI unit conversions, `Vec3`, `Quat`, forward-mode AD `Dual` numbers, monotone `PchipSpline`, adaptive `DormandPrince5` (DOPRI5) ODE solver with 4th-order dense output |
| `apex-ballistics-env` | CIPM-2007 moist air density (Picard et al., 2008), Cramer (1993) humid speed of sound, vertical tropospheric lapse rate, 3D wind fields (uniform, smooth multi-zone with updrafts, ABL log shear, 3D grid), WGS-84 Somigliana gravity & exact 3D Coriolis/Eötvös |
| `apex-ballistics-aero` | Standard BRL G1 & G7 drag tables, Custom Drag Models (CDMs), L1-cached `FastAeroTable`, parametric bullet geometry & solid-of-revolution inertia integrator, ARBRL-TR-02293 McDrag, embedded Tier 3 Gray-Box PINN v2 (`AeroResidualNet`), and literature reference decks |
| `apex-ballistics-cfd` | 80-station compressible axisymmetric flow solver (tangent-cone / Prandtl-Meyer shock-expansion, Whitcomb area-rule wave drag, Van Driest II skin friction, rotating boundary-layer Magnus) + pure-Rust multi-threaded AdamW PINN trainer |
| `apex-ballistics-exterior` | Three selectable solvers: **3DOF Point Mass**, **STANAG 4355 MPM (4DOF)**, and **Non-Rolling Rigid-Body 6DOF** (McCoy Ch. 9); exact zeroing & 2D firing-solution solver; gyroscopic (`Sg`) & Murphy dynamic (`Sd`) stability diagnostics |
| `apex-ballistics-infer` | Regularized **Bayesian multi-range truing** (Levenberg-Marquardt MAP + Laplace posterior uncertainty), **Doppler radar `Cd(M)` extraction**, and 7D Halton **Quasi-Monte Carlo WEZ** hit-probability & variance error-budget engine |
| `apex-ballistics-internal` | **STANAG 4367** lumped-parameter thermodynamics (Noble-Abel EOS + Vieille burn rate + Lagrange gradient) + Chris Long acoustic **OBT** nodes & Euler-Bernoulli barrel harmonic tip-off coupling |
| `apex-ballistics-terminal` | Expansion thresholds, **Poncelet / Kneubuehl** 10% gelatin penetration & temporary cavitation, and AR500 steel target impulse / DeMarre `V50` perforation evaluation |
| `apex-ballistics-cli` | Command-line testbench (`apex-ballistics`) for DOPE tables, 3DOF/4DOF/6DOF comparison, WEZ, Bayesian truing, internal/terminal coupling, and literature validation |
| `apex-ballistics-wasm` | Zero-dependency `wasm32-unknown-unknown` `cdylib` (`362 KB`) exposing all exterior 3DOF/4DOF/6DOF/Rolling6DOF, QMC WEZ, Bayesian truing, STANAG 4367 internal/FEM, terminal, and PINN v2 / GP endpoints over linear memory |

## Web Workbench (`web/`)

A Vite + React + TypeScript workbench executing the full Rust engine client-side inside a Web Worker via WebAssembly (`web/public/apex_ballistics_wasm.wasm`).

```bash
# Rebuild the Rust WASM binary and copy it to web/public/
cargo build -p apex-ballistics-wasm --target wasm32-unknown-unknown --release
cp target/wasm32-unknown-unknown/release/apex_ballistics_wasm.wasm web/public/apex_ballistics_wasm.wasm

# Install frontend dependencies and start the dev server
npm install --prefix web
npm run dev --prefix web

# Type-check & build production bundle
npm run build --prefix web
```

## Quick Start (CLI)

Install directly from [crates.io](https://crates.io/crates/apex-ballistics-cli) (zero external Rust dependencies, compiles in ~3s):

```bash
cargo install apex-ballistics-cli
apex-ballistics validate
```

Or build from source:

```bash
# Run full unit & physics validation suite
cargo test --workspace --release

# Build optimized CLI binary
cargo build --release --bin apex-ballistics

# Run literature & industry standards validation report
./target/release/apex-ballistics validate

# List built-in reference projectiles & 6DOF decks
./target/release/apex-ballistics presets

# 6DOF DOPE table for .308 Win 175gr SMK with Coriolis & 10 mph crosswind
./target/release/apex-ballistics dope --preset 308-175smk --mode 6dof --max-yd 1200 --wind-mph 10 --wind-clock 9 --lat 45 --azim 90

# Inspect first-principles ARBRL-TR-02293 McDrag component breakdown & Reynolds altitude drag shift
./target/release/apex-ballistics mcdrag

# Compare 3DOF vs MPM/4DOF vs Non-Rolling 6DOF vs Rolling Asymmetric 6DOF (with CG eccentricity & trim)
./target/release/apex-ballistics compare --preset 338lm-300 --max-yd 2000 --wind-mph 12 --wind-clock 3 --cg-offset-in 0.0005 --trim-cm0 0.005

# Terrain-conforming canyon ABL wind shear + optical mirage + Reynolds drag + curved Earth + scope tracking
./target/release/apex-ballistics dope --preset 338lm-300 --mode 6dof --max-yd 2000 --step-yd 250 --wind-mph 10 --canyon-depth-m 60 --mirage-grad -0.20 --reynolds --curved-earth --scope-tracking 1.015

# Spatially correlated AR(1) turbulent wind Quasi-Monte Carlo WEZ
./target/release/apex-ballistics wez --preset 65cm-140eldm --max-yd 1000 --target-in 18 --samples 1024 --wind-corr-m 250

# Dual-AD exact sensitivities, 5-parameter multi-session Bayesian truing & chronograph powder-lot calibration
./target/release/apex-ballistics multi-true-demo

# STANAG 4367 internal ballistics, 12-element tapered barrel FEM (with 14 oz suppressor) & transitional plume
./target/release/apex-ballistics internal --charge-gr 43.5 --barrel-in 24 --suppressor-oz 14

# Precision field tools: 2D zeroing, moving-target lead, Danger Space & MPBR
./target/release/apex-ballistics field-tools --preset 308-175smk --max-yd 600 --mover-mph 3 --mover-angle 90 --target-in 18

# Tier 3 Embedded Gray-Box PINN v2 aero surrogate benchmark & online Gaussian Process Cd(M) learner
./target/release/apex-ballistics surrogate

# Re-run the full 360-geometry 80-station compressible flow sweep & retrain Tier 3 PINN weights
./target/release/apex-ballistics train-pinn --geoms 360 --epochs 360 --hidden 24 --out crates/apex-ballistics-aero/data/pinn_surrogate_v2.weights

# Exterior -> Terminal gelatin cavitation & AR500 steel safety analysis
./target/release/apex-ballistics terminal --preset 308-175smk --max-yd 600
```
