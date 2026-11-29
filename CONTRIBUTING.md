# Contributing to APEX Ballistics

Thank you for your interest in contributing to **APEX Ballistics**! Contributions—including bug reports, physics validation benchmarks, documentation improvements, and pull requests—are warmly welcomed.

## Reporting Bugs & Requesting Features

- **Bug reports:** Open a GitHub issue with your operating system, Rust toolchain version (`rustc --version`), exact CLI command or web workbench parameters, expected physical result (with citation if applicable), and observed output.
- **Physics / benchmark issues:** Please cite open, publicly releasable literature or experimental datasets (e.g., Distribution Statement A BRL reports, published textbooks, or reproducible CFD configurations).
- **Support questions:** Open a GitHub Discussion or Issue tagged `question`.

## Development Setup

### Prerequisites
- Rust stable toolchain (`rustc` / `cargo`) with the WebAssembly target (`rustup target add wasm32-unknown-unknown`)
- Node.js 20+ and `npm` (for the React/TypeScript web workbench under `web/`)
- Optional: Python 3.10+ (`numpy`) and `SU2 v8.6.0` (for regenerating the compressible RANS dataset under `tools/cfd/`)

### Running Tests & Checks Locally

Before opening a pull request, please verify that all tests and builds pass cleanly:

```bash
# 1. Run the full Rust unit & physics validation test suite (all 10 crates)
cargo test --workspace --release

# 2. Verify CLI literature validation benchmarks
cargo run --release --bin apex-ballistics -- validate

# 3. Verify zero-dependency WebAssembly build
cargo build -p apex-ballistics-wasm --target wasm32-unknown-unknown --release

# 4. Verify TypeScript type-checking and Vite production bundle
npm ci --prefix web
npm run build --prefix web
```

### Reproducing CFD & Paper Artifacts

To reproduce the Roache GCI verification, 64-case axisymmetric `SU2` compressible RANS dataset, multi-fidelity PINN v3 training, and LaTeX manuscript figures/tables:

```bash
python3 tools/cfd/run_gci.py
python3 tools/cfd/run_rans_campaign.py
./target/release/apex-ballistics train-pinn --geoms 360 --epochs 420 --hidden 24 \
  --rans-csv paper/data/rans_dataset.csv --rans-weight 18.0 \
  --out crates/apex-ballistics-aero/data/pinn_surrogate_v2.weights
./target/release/apex-ballistics paper-bench --rans-csv paper/data/rans_dataset.csv --out-dir paper/data
python3 tools/paper/build_paper_assets.py
```

## Design Principles

1. **Zero external Rust dependencies:** Keep all `crates/apex-ballistics-*` libraries dependency-free so native and `wasm32` builds remain fast, portable, and fully auditable.
2. **Strict SI internals:** All physics modules operate exclusively in SI units (`m`, `kg`, `s`, `rad`, `Pa`, `K`), with imperial/field unit conversions confined to CLI and UI boundaries.
3. **Physics-first tests:** Every new physical model or numerical scheme should include a deterministic unit test checking conservation laws, analytical limits, or published literature benchmarks.

## Pull Request Process

1. Fork the repository and create a feature branch from `main`.
2. Make focused, well-documented commits with accompanying unit tests.
3. Ensure `cargo test --workspace --release`, the `wasm32` build, and `npm run build --prefix web` succeed with zero warnings.
4. Open a pull request describing the motivation, mathematical/physical basis, and test results.

## Community Standards

All participants are expected to maintain respectful, constructive, and scientifically rigorous discourse across issues, discussions, and pull requests.
