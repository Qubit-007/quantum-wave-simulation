# Wave-gen-with-FNO: Quantum Chunks — Open-World Multi-Particle TDSE Simulation

**Harshul Mehta** (`harshulmehta77@gmail.com` | GitHub: [@Qubit-007](https://github.com/Qubit-007))

> **[Read the Full Research Paper (PDF)](paper/Wave-gen-with-FNO.pdf)**

> [!NOTE]
> **Repository Scope & Private Engine Notice:** The active engine source code, C99 propagators, training pipelines, and trained model checkpoints (`Wave-gen-with-FNO`) are maintained in a private repository. This public showcase repository hosts the verified research paper, visual proof figures, benchmark results, and the early legacy v1 prototypes in [`Quantum_wave_simulation/`](Quantum_wave_simulation/).

---

## Overview

**Quantum Chunks** (`Wave-gen-with-FNO`) is a physics-anchored neural operator framework for accelerating the 2D Time-Dependent Schrödinger Equation (TDSE) across large open-world grids (`192×192`, decomposed into `3×3` spatial chunks of `64×64`). Rather than unrolling error-prone autoregressive steps, the engine executes **direct single-jump prediction (`T ≤ 0.50`)** in constant forward depth—combining fast **C99 Heller Gaussian hints**, an active-chunk **`S2_halo` split-step baseline**, quadratic **$T^2$ residual gating**, layer-specific ("personal") physics losses, and detached Gram–Schmidt orthogonal **Color Hats** for simultaneous multi-particle identity tracking.

---

## Key Verified Results (`N = 2..7`, `192×192` `3×3` Open World, `T ≤ 0.50`)

- **`0.061%`** mean world relative $L^2$ error at `T = 0.10` across `N = 2..7` (`0.033%` at `N = 2` to `0.099%` at `N = 7`; every particle count stays **below `0.10%`**).
- **`0.69%`** overall world relative $L^2$ error across `T ∈ {0.05, 0.10, 0.25, 0.50}`, outperforming **`1.34%`** (`S2_halo` Base, **`+48.5%`** error reduction) and **`10.31%`** (C99 Hint-Only, **`+93.3%`** error reduction).
- **`0.020%`** overall quantum infidelity and **`98.2%`** Color Hat particle identification accuracy overall (**`98.3%–99.6%`** at `T = 0.10`).
- **`7.0×–10.9×`** warm GPU speedup over an exact `192×192` Split-Step Fourier Method (SSFM) solver at `T = 0.50` (**`8.2×`** at `N = 7`), running in constant forward depth (**`43.5–86.7 ms`**).

### Horizon Benchmarks (`T ∈ {0.05, 0.10, 0.25, 0.50}`, Mean Across `N = 2..7`)

| Horizon `T` | Chunk FNO + `S2_halo` World $L^2$ | `S2_halo` Base World $L^2$ | C99 Hint-Only World $L^2$ | Gain vs. Base | Gain vs. Hint | Quantum Infidelity |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | **`0.017%`** | `0.028%` | `2.562%` | `+38.4%` | `+99.3%` | `0.00002%` |
| `0.10` | **`0.061%`** | `0.118%` | `5.075%` | `+48.0%` | `+98.8%` | `0.00006%` |
| `0.25` | **`0.473%`** | `0.928%` | `11.841%` | `+49.1%` | `+96.0%` | `0.00347%` |
| `0.50` | **`2.215%`** | `4.297%` | `21.763%` | `+48.5%` | `+89.8%` | `0.07599%` |
| **Overall** | **`0.692%`** | `1.343%` | `10.310%` | **`+48.5%`** | **`+93.3%`** | **`0.01989%`** |

### Multi-Particle Scaling (`N = 2..7`) & Warm GPU Runtime (`T = 0.50`)

| Particle Count `N` | `T = 0.10` World $L^2$ | `T ≤ 0.50` World $L^2$ | `S2_halo` Base (`T ≤ 0.50`) | C99 Hint (`T ≤ 0.50`) | `T = 0.10` Color Hat ID Acc | `T = 0.50` Runtime (FNO vs. `192×192` SSFM) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `N = 2` | **`0.033%`** | **`0.523%`** | `0.831%` | `9.570%` | `99.57%` | **`43.8 ms`** vs. `477.9 ms` (**`10.9×`**) |
| `N = 3` | **`0.048%`** | **`0.698%`** | `1.256%` | `12.356%` | `99.56%` | — |
| `N = 4` | **`0.049%`** | **`0.618%`** | `1.229%` | `10.045%` | `99.19%` | **`59.3 ms`** vs. `412.6 ms` (**`7.0×`**) |
| `N = 5` | **`0.063%`** | **`0.652%`** | `1.373%` | `9.077%` | `99.07%` | — |
| `N = 6` | **`0.076%`** | **`0.755%`** | `1.586%` | `9.707%` | `98.45%` | — |
| `N = 7` | **`0.099%`** | **`0.904%`** | `1.781%` | `11.106%` | `98.34%` | **`86.7 ms`** vs. `712.3 ms` (**`8.2×`**) |

---

## Visual Proof Gallery

### Open-World `3×3` Training Convergence & Horizon Error (`Exploration #3`)
![Exploration #3 Open-World Training Progress](paper/figures/fig3_exp3_training_progress.png)
*Training EMA convergence, validation trajectory down to `0.69%` overall World $L^2$ (`0.061%` at `T = 0.10`), per-`N` scaling (`N = 2..7`), horizon error growth over `T ∈ {0.05, 0.10, 0.25, 0.50}`, and a direct `192×192` SSFM vs. `3×3` Quantum Chunks comparison at `N = 4, T = 0.50`.*

### Side-by-Side `192×192` Visual Proof vs. Exact SSFM & Baselines
![Figure 4: Visual Proof on Exact 192x192 3x3 Open Worlds](paper/figures/fig4_3x3_visual_proof.png)
*Exact `192×192` SSFM ground truth compared against C99 Hint-Only, `S2_halo` Base, and `Chunk FNO + S2_halo` across challenging obstacle and chunk-boundary transitions (`chunk_wall` at `N=2, T=0.25`; `chunk_slit` at `N=4, T=0.50`; `chunk_inbound` at `N=7, T=0.50`), alongside spatial density error maps `|ρ_FNO - ρ_True|`.*

### Ablation Progression, Particle Scaling & Warm GPU Speedup
![Figure 5: Ablation Progression, Multi-Particle Scaling, and Warm GPU Runtime](paper/figures/fig5_ablation_scaling_speedup.png)
*(a) Ablation progression from early residual formulations (`5.64%`, `5.31%`) and baselines (`10.31%` Hint-Only, `1.34%` `S2_halo` Base) down to `0.69%` (`0.061%` at `T = 0.10`); (b) sub-`0.10%` `T = 0.10` World $L^2$ across all `N = 2..7`; (c) constant-depth single-pass runtime (`43.5–86.7 ms`) delivering `7.0×–10.9×` speedup at `T = 0.50`.*

### Earlier Research Milestones (`Exploration #1` & `Exploration #2`)
| Single-Particle Obstacle Collisions (`Exploration #1`) | Spin-Free Multi-Particle (`Exploration #2`, `N = 2..7`) |
| :---: | :---: |
| ![Exploration #1 Single-Particle Obstacles](paper/figures/fig1_exp1_single_particle.png) | ![Exploration #2 Multi-Particle](paper/figures/fig2_exp2_multiparticle.png) |
| *On-the-fly single-particle scattering across harmonic, wall, slit, pillar, and well-combo potentials (`T ≤ 2.0`), showing sharp obstacle reflection and tunneling vs. the analytic hint.* | *Spin-free multi-particle extension (`N = 2..7`) using orthogonal Color Hats (`RelL2 = 0.2365` vs. `Hint = 0.3804`, `+37.8%` gain), establishing multi-body phase separation prior to chunking.* |

---

## Architecture & Evolution Story (`1D → 2D → Quantum Chunks → N = 30 Server-Chunks`)

1. **Early 1D & 2D Autoregressive Prototypes (Legacy v1):** Initial experiments attempted to predict 1D/2D wave functions step-by-step via autoregressive FNO rollouts. Even when assisted by small-step Strang SSFM hints, iterative feedback accumulated phase and amplitude drift over long horizons.
2. **Direct Single-Jump Prediction + Physics Anchoring:** Shifting to **direct single-jump prediction (`T ≤ 0.50`)** eliminated autoregressive compounding error. Each jump is anchored by ultra-fast **C99 Heller Gaussian analytical hints** (`~4–7 ms`) combined with an active-chunk **`S2_halo` split-step baseline** and quadratic **$T^2$ gating** so the neural correction vanishes smoothly as $T \to 0$.
3. **Personal Physics Losses & Orthogonal Color Hats:** Layer-specific ("personal") physics losses supervise intermediate spectral representations directly, while **detached Gram–Schmidt orthogonal Color Hats** (evolved from earlier spinor/frequency-hat formulations, with spin temporarily isolated) maintain `98.2%` multi-particle identity separation (`98.3%–99.6%` at `T = 0.10`) without cross-particle entanglement leakage.
4. **Ongoing `N = 30` Server-Chunks Scale-Up (`server_chunks/`):** Inspired by Minecraft server chunk loading, the next-generation architecture dynamically activates only occupied `64×64` player chunks across `192×192` worlds in **one single pass**. Locally verified at **`2.05 GB` peak VRAM** (`B = 1, N = 30, bf16 + gradient checkpointing`), achieving **`0.03%` World $L^2$ at `T = 0.10`** (**`3.4×` faster**) and **`1.32%` World $L^2$ at `T = 0.50`** (**`8.2×` faster** than exact `192×192` SSFM), now scaling up on Colab GPUs.

---

## Potential 2D Applications & Roadmap to 3D

While the current engine targets 2D wave-packet dynamics, customized 2D surrogates have practical utility in:
- **2D Nanodevices & Electron Waveguides:** Rapid screening of quantum point contacts, Aharonov–Bohm rings, and barrier/slit geometries.
- **Spin-Polarized Ultracold Atoms in 2D Optical Traps:** Fast trajectory prototyping for multi-body trapped Bose/Fermi wave packets in effectively 2D pancakes.
- **Quantum Optimal Control Screening Surrogates:** Fast inner-loop evaluation for pulse/potential shaping before final high-precision verification.
- **2D Surface & Cluster Scattering Testbeds:** Preliminary wave-packet scattering exploration against structured obstacle arrays.
- **Interactive Quantum Education & Visualization Tools:** Real-time multi-particle tunneling and interference sandboxes.

**Roadmap to 3D:** True transformative real-world impact—realistic molecular scattering, 3D quantum dots, and volumetric multi-particle chemistry/physics—lies in **3D**. Extending the chunked operator framework to 3D is the primary long-term milestone once the `N = 30` 2D Server-Chunks engine is fully optimized.

---

## Code Availability, Legacy v1 Archive & Acknowledgments

### Code Availability
The active `Wave-gen-with-FNO` engine (chunked FNO architectures, C99 propagators, `server_chunks/` scaling scripts, and trained checkpoints) is kept private while research and `N = 30` scaling continue. Access to code or checkpoints may be requested for reasonable academic collaboration by contacting **Harshul Mehta** (`harshulmehta77@gmail.com`).

### Legacy v1 Archive (`Quantum_wave_simulation/`)
All early 1D/2D numerical SSFM scripts and initial FNO experiments remain preserved intact under [`Quantum_wave_simulation/`](Quantum_wave_simulation/) for historical continuity:
- `01_single_barrier.py`, `02_quantum_prisoner.py`, `03_wave_probability.py` — Early PyTorch SSFM numerical barrier/well wave-packet visualizers.
- `04_initial_psi.py`, `01_FNO_TRY.py`, `Data.py`, `Fine tune test.py`, `PsiAsInput.py`, `wave_generator_fno_03.pth`, `requirements.txt` — Early v1 FNO prototypes and initial wave-generation checkpoints.

### Acknowledgments
Developed by **Harshul Mehta** ([@Qubit-007](https://github.com/Qubit-007)) with engineering, benchmarking, and paper-drafting collaboration via **Google Antigravity** (`Orchestrator`).
