# OpenMM → Rust Port Roadmap

Two-stage port of OpenMM to Rust targeting **NVIDIA and Intel GPUs**:
- **Stage 1**: Correct, idiomatic translation behind a clean simulation seam, verified against upstream OpenMM.
- **Stage 2**: Profile-driven GPU & host optimization protected by Stage 1's test suite.

If you ever lose your place, check open `wayfinder:map` / spec issues on GitHub or run `/mattpocock-skills:ask-matt`.

---

## Phase 0: Architectural Wayfinding (Before Engine Code)

1. **Chart the map**: run `/mattpocock-skills:wayfinder` to create the Stage 1 `wayfinder:map` issue and initial decision tickets.
   - **Map destination**: locked core ADRs (`docs/adr/`), initial `GLOSSARY.md`, and the ordered list of Stage 1 milestone specs.
   - **Core decisions to resolve**:
     1. **Stage 1 scope boundary**: core engine (`System`, `Context`, `State`, standard forces, PME, constraints, integrators, XML) vs. `openmm.app`, plugins, and `Custom*Force` runtime JIT.
     2. **NVIDIA + Intel GPU stack & precision ADR**: evaluate candidates (`cubecl`, `wgpu`, `ash`/Vulkan, `opencl3`) via `wayfinder:research` + a hardware smoke-test `wayfinder:task` covering 64-bit integer atomic force accumulation, single/mixed vs. FP64 precision on Intel GPUs, subgroup shuffles, and 3D FFTs.
     3. **Deep simulation seam**: avoid 1:1 C++ OOP hierarchies (`ForceImpl`/`KernelImpl`); define one narrow public seam backed by a pure-Rust `f64` **Reference adapter** and the **GPU adapter** so Stage 2 kernel rewrites never break Stage 1 tests.
     4. **Upstream oracle**: Python `openmm` (`Reference` platform) fixture generator for non-tautological `/tdd` assertions.
2. **Work the map**: `/clear`, then run `/mattpocock-skills:wayfinder <map-issue-number>` repeatedly—**one decision ticket per session**, `/clear`ing between sessions—until all tickets close.

---

## Stage 1: Milestone-by-Milestone Translation

Do **not** write one giant spec for all of Stage 1. Run each milestone below as its own self-contained spec cycle:

1. **Milestone 1 (Tracer Bullet)**: Core domain types + periodic box + `HarmonicBondForce` + `VerletIntegrator` end-to-end on Reference + GPU adapters against OpenMM fixtures.
2. **Milestone 2 (Bonded Forces)**: Angles, periodic torsions, RB torsions, CMAP.
3. **Milestone 3 (Short-Range Nonbonded)**: Lennard-Jones + cutoff electrostatics, exclusions/1–4 exceptions, neighbor list on Reference + GPU.
4. **Milestone 4 (Long-Range Electrostatics)**: Ewald / PME + 3D FFT on Reference + GPU.
5. **Milestone 5 (Constraints, Virtual Sites & Thermostats/Barostats)**: `SETTLE`, `CCMA`/`SHAKE`, `LangevinMiddleIntegrator`, barostats.
6. **Milestone 6 (Serialization & Benchmark System)**: OpenMM XML ingestion running a real benchmark system (e.g., DHFR waterbox) end-to-end on NVIDIA and Intel GPUs.

### Per-Milestone Skill Loop

1. **Plan (one unbroken session)**:
   - `/mattpocock-skills:grill-with-docs` → `/mattpocock-skills:to-spec` → `/mattpocock-skills:to-tickets`
   - Slice tickets as **vertical tracer bullets** (Reference + GPU + oracle test per capability), never horizontal layers. (`/compact` only at a phase boundary if approaching ~150k tokens.)
2. **Build (fresh sessions)**:
   - `/clear`, then either:
     - `/mattpocock-skills:implement <ticket>` (one ticket per `/clear`ed session—best for Milestone 1, PME, Constraints), or
     - `/mattpocock-skills:implement-spec <spec>` (parallel subagents across the unblocked frontier—best for wide independent slices like Milestone 2).
   - Both run `/tdd` at the agreed seam and finish with `/code-review`.
3. **Tighten the environment**:
   - Before `/clear`ing after Milestone 1 (or any rocky session), run `/mattpocock-skills:retro` to turn lessons into CI checks and `CODING_STANDARDS.md` rules.

---

## Stage 2: Profile-Driven Optimization (Deferred Until Milestone 6 Runs)

Keep Stage 2 `Out of scope` until Milestone 6 produces baseline `ns/day` numbers on both NVIDIA and Intel hardware.

1. **Profile first**: capture real traces (Nsight Compute on NVIDIA, VTune/GPA on Intel) against upstream OpenMM on the same benchmark systems.
2. **Chart Stage 2**: open a Stage 2 `/mattpocock-skills:wayfinder` map ranked by measured bottlenecks (e.g., spatial sorting + 32-atom subgroup tiles, device-resident multi-step loops, kernel fusion, mixed-precision & PME FFT tuning).
3. **Deepen where needed**: run `/mattpocock-skills:improve-codebase-architecture` if internal seams force host-device copies or block kernel fusion.
4. **Execute & verify**: run each optimization through `/grill-with-docs` → `/to-spec` → `/to-tickets` → `/implement`, using Stage 1's test suite for physics parity and `/mattpocock-skills:diagnosing-bugs` (differential loop + perf branch) for numerical drift or vendor-specific regressions.
