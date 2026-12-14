# md-package

Molecular dynamics engine and Python package for simulating parameterized Amber condensed-phase and implicit-solvent systems across CPU, NVIDIA GPUs, and Intel GPUs.

## Language

**Amber Topology**:
A pre-parameterized molecular topology and force-field parameter dataset (`prmtop` / `parm7`) defining atoms, masses, charges, Lennard-Jones types, bonded terms, exclusions, and implicit-solvent radii/screening factors.
_Avoid_: Force-field template, unparameterized structure

**Amber Coordinates**:
A snapshot of atomic positions—and optionally velocities and periodic box dimensions (`inpcrd` / `rst7`)—paired with an Amber Topology to initialize a simulation.
_Avoid_: Structure file, PDB

**Condensed-Phase System**:
A bulk or explicit-solvent molecular system evolving within periodic boundary conditions with short-range nonbonded cutoffs and long-range electrostatics.
_Avoid_: Periodic box

**Implicit Solvent**:
A continuum aqueous solvation model (Generalized Born electrostatics paired with a nonpolar surface-area term) representing solvent effects analytically without explicit water molecules.
_Avoid_: Vacuum, continuum dielectric
