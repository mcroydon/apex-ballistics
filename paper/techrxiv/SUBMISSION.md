# TechRxiv Submission Checklist & Metadata (`APEX Ballistics`)

Use this copy-paste metadata sheet to submit the preprint to **TechRxiv** (`https://www.techrxiv.org/`). Moderation typically takes 2–4 business days and mints a permanent Crossref DOI indexed by Google Scholar.

## 1. Files to Upload
- **Primary Manuscript (PDF, required):** `paper/cs.CE/main.pdf` (`10 pages`, `~525 KB`)
- **Optional Supplementary Data:** `paper/data/rans_dataset.csv` (64 converged SU2 compressible `SST k-ω` RANS simulations)

## 2. Copy-Paste Metadata
- **Title:**
  `Multi-Fidelity Physics-Informed Aerodynamics, Real-Time 6DOF Flight Mechanics, and Bayesian Trajectory Inference for Spin-Stabilized Projectiles in Zero-Dependency Rust and WebAssembly`
- **Author:** `Matt Croydon`
- **ORCID:** `0000-0003-4281-0223`
- **Affiliation:** `Independent Researcher`
- **Recommended License:** `CC BY 4.0` *(you retain copyright; compatible with subsequent JOSS, AIAA, and arXiv submissions)*
- **Suggested Categories:**
  - Primary: `Computing and Processing` (or `Aerospace`)
  - Secondary: `General Topics for Engineers` / `Computational Engineering`
- **Keywords:**
  `exterior ballistics`, `6DOF flight mechanics`, `computational fluid dynamics`, `SU2 RANS`, `physics-informed neural networks`, `Gaussian processes`, `automatic differentiation`, `Bayesian inference`, `WebAssembly`, `Rust`
- **Abstract (192 words):**
  > A unified numerical framework is developed to couple compressible transonic and supersonic aerodynamics, six-degree-of-freedom rigid-body flight mechanics, forward-mode automatic differentiation, and Bayesian trajectory inference for spin-stabilized projectiles in zero-dependency Rust and WebAssembly. To overcome aerodynamic data scarcity across subsonic through supersonic flight regimes, a compact bounded residual neural network corrects an analytical drag and stability prior across five aerodynamic force and moment derivatives. Using fidelity-separated output masking, axial drag is anchored to 64 converged axisymmetric compressible Menter shear-stress transport Reynolds-averaged Navier–Stokes simulations verified via three-level grid convergence indexing alongside public spark-range data, while pitching, damping, and Magnus derivatives learn geometric invariants from a 360-geometry reduced-order corpus. An online radial-basis-function Gaussian process assimilates sparse empirical drag measurements with calibrated uncertainty. Across all 64 Navier–Stokes cases, the multi-fidelity surrogate cuts zero-yaw drag root-mean-square error by 68.6% relative to the analytical prior (0.0615 to 0.0193) and by 52.6% zero-shot on an unseen in-hull match projectile (further reduced to 0.0038 with four empirical points). Full rigid-body trajectories execute in 11–20 ms natively, reproduce transonic Magnus destabilization, and enable multi-session Bayesian calibration that reduces noisy drop error 37-fold while separating velocity, temperature sensitivity, optic tracking, and drag bias.

## 3. Compliance Notes (Already Included in PDF)
- **AI Disclosure:** Explicitly declared in the *Declarations* section on page 7, confirming full human verification and responsibility.
- **No AI Co-Authors:** Matt Croydon is the sole author.
- **Public Repository URL:** Once you push `apex-ballistics` publicly to GitHub, paste the repo URL into TechRxiv's *Code/Data Availability* field (and optionally add the URL to the footnote of `paper/cs.CE/main.tex` before uploading).

## 4. Wiring the Minted TechRxiv DOI into JOSS (`paper/joss/`)
As soon as TechRxiv approves the preprint and assigns your DOI (e.g., `10.36227/techrxiv.XXXXXXXX.v1`):

1. Append this entry to `paper/joss/paper.bib`:
```bibtex
@misc{croydon2026apexpreprint,
  author    = {Croydon, Matt},
  title     = {Multi-Fidelity Physics-Informed Aerodynamics, Real-Time 6DOF Flight Mechanics, and Bayesian Trajectory Inference for Spin-Stabilized Projectiles in Zero-Dependency Rust and WebAssembly},
  year      = {2026},
  publisher = {TechRxiv},
  doi       = {10.36227/techrxiv.REPLACE_WITH_DOI}
}
```
2. Cite `[@croydon2026apexpreprint]` in the `# Research impact statement` of `paper/joss/paper.md` (line 66).
3. Submit your public GitHub repository to JOSS at `https://joss.theoj.org/papers/new`.
4. After JOSS review / acceptance, request an arXiv `cs.CE` endorsement pointing endorsers to your live TechRxiv DOI + JOSS review thread + GitHub CI!
