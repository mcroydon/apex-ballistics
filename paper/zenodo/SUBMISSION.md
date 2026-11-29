# Zenodo Preprint & Software Archival Checklist (`APEX Ballistics`)

Use this copy-paste sheet to publish the **APEX Ballistics** preprint on **Zenodo** (`https://zenodo.org/`) and immediately receive a permanent DataCite DOI indexed by Google Scholar, then wire it directly into the JOSS submission.

---

## Step 1: Publish the Preprint on Zenodo (`Publication / Preprint`)

1. Sign in at `https://zenodo.org/` using your **ORCID** (`0000-0003-4281-0223`) or **GitHub** account.
2. Click **+ New upload** and upload:
   - **Primary manuscript:** `paper/cs.CE/main.pdf` (`10 pages`, `~508 KB`)
   - **Companion dataset (optional, recommended):** `paper/data/rans_dataset.csv` (64 converged SU2 compressible `SST k-ω` RANS simulations)
3. *(Optional pro tip)* Click **Reserve DOI** before publishing if you want to embed the DOI directly into `paper/cs.CE/main.tex` and re-upload the final PDF before clicking **Publish**.
4. Fill in the Zenodo metadata fields:
   - **Digital Object Identifier:** *No, I need one* (or use your reserved Zenodo DOI)
   - **Resource type:** `Publication` → `Preprint`
   - **Title:**
     `Multi-Fidelity Physics-Informed Aerodynamics, Real-Time 6DOF Flight Mechanics, and Bayesian Trajectory Inference for Spin-Stabilized Projectiles in Zero-Dependency Rust and WebAssembly`
   - **Publication date:** `2026-11-29`
   - **Creators:**
     - Family name: `Croydon`
     - Given name: `Matt`
     - ORCID: `0000-0003-4281-0223`
     - Affiliation: `Independent Researcher`
   - **Description (192 words):**
     > A unified numerical framework is developed to couple compressible transonic and supersonic aerodynamics, six-degree-of-freedom rigid-body flight mechanics, forward-mode automatic differentiation, and Bayesian trajectory inference for spin-stabilized projectiles in zero-dependency Rust and WebAssembly. To overcome aerodynamic data scarcity across subsonic through supersonic flight regimes, a compact bounded residual neural network corrects an analytical drag and stability prior across five aerodynamic force and moment derivatives. Using fidelity-separated output masking, axial drag is anchored to 64 converged axisymmetric compressible Menter shear-stress transport Reynolds-averaged Navier–Stokes simulations verified via three-level grid convergence indexing alongside public spark-range data, while pitching, damping, and Magnus derivatives learn geometric invariants from a 360-geometry reduced-order corpus. An online radial-basis-function Gaussian process assimilates sparse empirical drag measurements with calibrated uncertainty. Across all 64 Navier–Stokes cases, the multi-fidelity surrogate cuts zero-yaw drag root-mean-square error by 68.6% relative to the analytical prior (0.0615 to 0.0193) and by 52.6% zero-shot on an unseen in-hull match projectile (further reduced to 0.0038 with four empirical points). Full rigid-body trajectories execute in 11–20 ms natively, reproduce transonic Magnus destabilization, and enable multi-session Bayesian calibration that reduces noisy drop error 37-fold while separating velocity, temperature sensitivity, optic tracking, and drag bias.
   - **Licenses:** `Creative Commons Attribution 4.0 International (CC BY 4.0)` *(compatible with JOSS, AIAA, and arXiv)*
   - **Subjects / Keywords:**
     `exterior ballistics`, `6DOF flight mechanics`, `computational fluid dynamics`, `SU2 RANS`, `physics-informed neural networks`, `Gaussian processes`, `automatic differentiation`, `Bayesian inference`, `WebAssembly`, `Rust`
   - **Related works (after pushing to GitHub):**
     - Relation: `Is supplemented by`
     - Identifier: `https://github.com/<your-username>/apex-ballistics`
     - Scheme: `URL`
     - Resource type: `Software`
5. Click **Publish** — Zenodo mints your permanent DOI (`10.5281/zenodo.XXXXXXX`) immediately.

---

## Step 2: Wire the Zenodo Preprint DOI into JOSS (`paper/joss/`)

Once published, add the minted DOI to `paper/joss/paper.bib`:

```bibtex
@misc{croydon2026apexpreprint,
  author    = {Croydon, Matt},
  title     = {Multi-Fidelity Physics-Informed Aerodynamics, Real-Time 6DOF Flight Mechanics, and Bayesian Trajectory Inference for Spin-Stabilized Projectiles in Zero-Dependency Rust and WebAssembly},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.REPLACE_WITH_DOI}
}
```

Then cite `[@croydon2026apexpreprint]` in the `# Research impact statement` of `paper/joss/paper.md` (line 66), commit & push, and submit your GitHub repo at `https://joss.theoj.org/papers/new`.

---

## Step 3: Optional GitHub–Zenodo Software Archival (Required at JOSS Acceptance)

When JOSS accepts the software paper (or right now for `v0.1.0`):
1. Visit `https://zenodo.org/account/settings/github/` and flip the toggle ON for `apex-ballistics`.
2. Create a GitHub Release (`v0.1.0`) — Zenodo automatically archives the tarball and mints a permanent **Software DOI**.

---

## Step 4: Follow-Up to arXiv `cs.CE` (and/or AIAA)

Once your Zenodo preprint DOI and public JOSS review thread are live, share those links + your ORCID (`0000-0003-4281-0223`) when requesting an arXiv `cs.CE` endorsement (cross-listed to `physics.comp-ph`). Later, when a peer-reviewed paper is published, update the Zenodo record's *Related works* (`Is version of` / `Is identical to`) so Google Scholar links your preprint to the Version of Record.
