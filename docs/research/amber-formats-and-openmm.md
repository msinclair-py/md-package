# Primary-Source Audit: Amber `prmtop` / `rst7` Specifications, OpenMM System Mapping, and Permissive Rust Parsers

**Research Context**: Wayfinder ticket — *Audit Amber prmtop/rst7 specifications, OpenMM Amber mapping, and Rust parsers*  
**Primary Sources Consulted**:
- Official Amber File Formats Specification (`https://ambermd.org/FileFormats.php`)
- Official Amber NetCDF Trajectory & Restart Convention Specification (`https://ambermd.org/AmberNetcdf.php`, Convention v1.0)
- AmberTools / Amber Reference Manual (LEaP `saveAmberParm` / `saveAmberParmNetcdf`, `sander`/`pmemd` `&cntrl` `ntxo`, `igb=1,2,5,7,8`, `prmtop` specification)
- Upstream OpenMM (`https://github.com/openmm/openmm` & `https://docs.openmm.org/`):
  - `wrappers/python/openmm/app/amberprmtopfile.py` (`AmberPrmtopFile.createSystem`)
  - `wrappers/python/openmm/app/amberinpcrdfile.py` (`AmberInpcrdFile`)
  - `wrappers/python/openmm/app/internal/amber_file_parser.py` (`PrmtopLoader`, `readAmberSystem`, `readAmberCoordinates`)
  - `wrappers/python/openmm/app/internal/customgbforces.py` (`GBSAHCTForce`, `GBSAOBC1Force`, `GBSAOBC2Force`, `GBSAGBnForce`, `GBSAGBn2Force`)
  - OpenMM C++ API & Theory Guide (`GBSAOBCForce`, `CustomGBForce`, `NonbondedForce`, `CMAPTorsionForce`, Periodic Box Vectors)
- Foundational GBn / GBn2 papers referenced by OpenMM & Amber:
  - Mongan, Simmerling, McCammon, Case & Onufriev, *J. Chem. Theory Comput.* **2007**, 3 (1), 156–169 (`igb=7` / `GBn`)
  - Nguyen, Roe & Simmerling, *J. Chem. Theory Comput.* **2013**, 9 (4), 2020–2034 (`igb=8` / `GBn2` proteins)
  - Nguyen, Pérez, Bermeo & Simmerling, *J. Chem. Theory Comput.* **2015**, 11 (8), 3714–3728 (`igb=8` / `GBn2` nucleic acids)
- Rust Crates Registry & Documentation (`https://crates.io`, `https://docs.rs`, and upstream GitHub repositories)

---

## 1. Amber Topology (`prmtop` / `parm7`) Format Specification

Since Amber 7, the Amber Topology format (`prmtop` / `parm7`) uses a self-describing, extensible card-based ASCII layout (`https://ambermd.org/FileFormats.php#topo`). Sections may appear in any order after `%VERSION` (though `TITLE` and `POINTERS` conventionally appear first), and unrecognized `%FLAG` sections are skipped by compliant readers unless they alter the Hamiltonian (e.g., polarizable or CHAMBER flags).

### 1.1 Header Directives and Fortran `%FORMAT(...)` Grammar

1. **`%VERSION` Header**:
   - First line of every Amber 7+ `parm7` file:
     ```text
     %VERSION  VERSION_STAMP = V0001.000  DATE = MM/DD/YY  HH:MM:SS
     ```
   - Absence of `%VERSION` indicates a legacy pre-Amber 7 fixed-order topology (`oldprmtop`), which lacks `%FLAG` headers and per-dihedral `SCEE`/`SCNB` sections (`FileFormats.php`).
2. **`%COMMENT` Lines**:
   - Any line starting with `%COMMENT` may appear anywhere between or inside sections and must be ignored (`FileFormats.php`).
3. **`%FLAG <SECTION_NAME>`**:
   - Introduces a named data array. `<SECTION_NAME>` is an uppercase ASCII identifier (up to 80 characters, trimmed of trailing spaces).
4. **`%FORMAT(<fortran_spec>)`**:
   - Immediately follows `%FLAG` (ignoring any intervening `%COMMENT` lines). Case-insensitive Fortran format descriptor enclosed in parentheses:
     - **Integers (`nIw`)**: `n` integers per line, each occupying fixed width `w` columns (e.g., `10I8`, `12I6`, `3I8`, `6I8`, `1I8`).
     - **Scientific Floats (`nEw.d`)**: `n` floats per line, width `w` columns, `d` fractional digits (e.g., `5E16.8`, `3E24.16`).
     - **Fixed-Point Floats (`nFw.d`)**: `n` floats per line, width `w` columns, `d` fractional digits (e.g., `6F12.7`).
     - **Character Strings (`naw` / `nAw`)**: `n` fixed-width ASCII strings per line, each `w` bytes wide (e.g., `20a4` for atom/residue names, `1a80` for `TITLE` and `RADIUS_SET`).
   - **Critical Fixed-Width Parsing Requirement**: Parsers **must slice lines by exact column width `w`** rather than splitting on whitespace. In `20a4` blocks, adjacent 4-character atom names (e.g., `1HH12HH1`) or residue names contain **zero separating spaces**; similarly, negative 7-digit integers in `10I8` or negative floats can abut adjacent fields (`FileFormats.php`; `amber_file_parser.py`). Empty/blank payload lines for zero-length sections (e.g., when `NPHB == 0` or `NBONA == 0`) contain a single blank line before the next `%FLAG` and yield an empty array.

### 1.2 Complete `%FLAG POINTERS` Table (`%FORMAT(10I8)`)

`POINTERS` contains 31 integers (32 when `NCOPY` is present; indices below are 0-based into `POINTERS`) (`FileFormats.php`):

| 0-Idx | Name | Meaning & Invariants |
|---:|---|---|
| 0 | `NATOM` | Total number of atoms (including extra points / virtual sites). |
| 1 | `NTYPES` | Number of distinct Lennard-Jones atom types ($N_{\text{LJ}} = \text{NTYPES}(\text{NTYPES}+1)/2$). |
| 2 | `NBONH` | Number of bonds containing hydrogen. |
| 3 | `MBONA` | Number of bonds not containing hydrogen (unconstrained count; equals `NBONA` in standard `tleap` topologies). |
| 4 | `NTHETH` | Number of angles containing hydrogen. |
| 5 | `MTHETA` | Number of angles not containing hydrogen (equals `NTHETA` in standard `tleap` topologies). |
| 6 | `NPHIH` | Number of dihedrals (proper + improper terms) containing hydrogen. |
| 7 | `MPHIA` | Number of dihedrals (proper + improper terms) not containing hydrogen (equals `NPHIA` in standard topologies). |
| 8 | `NHPARM` | Unused legacy pointer (`0`). |
| 9 | `NPARM` | `1` if created by `addles` (LES), else `0`. |
| 10 | `NNB` | Total length of `EXCLUDED_ATOMS_LIST` ($\sum_{i=0}^{\text{NATOM}-1} \text{NUMBER\_EXCLUDED\_ATOMS}[i]$). |
| 11 | `NRES` | Number of residues. |
| 12 | `NBONA` | `MBONA` + number of constraint bonds without H (in modern `parm7`, `NBONA == MBONA`). |
| 13 | `NTHETA` | `MTHETA` + number of constraint angles without H (in modern `parm7`, `NTHETA == MTHETA`). |
| 14 | `NPHIA` | `MPHIA` + number of constraint dihedrals without H (in modern `parm7`, `NPHIA == MPHIA`). |
| 15 | `NUMBND` | Number of unique bond parameter types (`BOND_FORCE_CONSTANT`, `BOND_EQUIL_VALUE`). |
| 16 | `NUMANG` | Number of unique angle parameter types (`ANGLE_FORCE_CONSTANT`, `ANGLE_EQUIL_VALUE`). |
| 17 | `NPTRA` | Number of unique dihedral parameter types (`DIHEDRAL_*`, `SCEE_SCALE_FACTOR`, `SCNB_SCALE_FACTOR`). |
| 18 | `NATYP` | Number of atom types in legacy `SOLTY` array (unused in MD force evaluation). |
| 19 | `NPHB` | Number of distinct 10–12 H-bond pair types (`HBOND_ACOEF`, `HBOND_BCOEF`). |
| 20 | `IFPERT` | `1` if legacy perturbation records are present; **must be `0`** for standard fixed-charge MD. |
| 21–26 | `NBPER`, `NGPER`, `NDPER`, `MBPER`, `MGPER`, `MDPER` | Legacy perturbation counts (`0` when `IFPERT == 0`). |
| 27 | `IFBOX` | Periodic box type: `0` = none, `1` = orthorhombic, `2` = truncated octahedron, `3` = general triclinic (`FileFormats.php`; ParmEd/AmberTools). |
| 28 | `NMXRS` | Number of atoms in the largest residue. |
| 29 | `IFCAP` | `1` if a solvent cap was applied (`tleap` `solvateCap`); `0` for standard periodic/implicit systems. |
| 30 | `NUMEXTRA` | Number of extra points (massless virtual sites / lone pairs, e.g., `EPW` in 4-site OPC / TIP4P-Ew waters). |
| 31 | `NCOPY` | *(Optional 32nd integer)* Number of LES copies (`0` or omitted in standard topologies). |

### 1.3 Required & Optional `%FLAG` Sections, Indexing Rules, and Unit Conventions

All physical units inside `prmtop` follow the Amber internal unit system: lengths in **Ångströms ($\text{\AA}$)**, energies in **$\text{kcal/mol}$**, angles/phases in **radians** (except `OLDBETA` in degrees), masses in **atomic mass units ($\text{Da}$)**, and charges scaled by **`18.2223`** (`FileFormats.php`; `amber_file_parser.py`).

#### A. Per-Atom & Residue Metadata Sections

| `%FLAG` Name | Typical `%FORMAT` | Length | Specification, Units & Edge Cases |
|---|---|---|---|
| `TITLE` | `20a4` or `1a80` | $\ge 1$ | System title string (`FileFormats.php`). |
| `ATOM_NAME` | `20a4` | `NATOM` | 4-character atom names (e.g., `"N   "`, `"CA  "`, `"H1  "`). Used with `MASS`/`ATOMIC_NUMBER` for element fallback & water H/O/EP identification. |
| `CHARGE` | `5E16.8` | `NATOM` | **Scaled atomic charge**: $q_{\text{prmtop}} = 18.2223 \cdot q_{e}$, where $18.2223 = \sqrt{332.0522173\text{ kcal}\cdot\text{\AA}\cdot\text{mol}^{-1}\cdot e^{-2}}$. Divide raw float by exact literal **`18.2223`** to recover elementary charge $q_e$ (`FileFormats.php`; `amber_file_parser.py`). |
| `ATOMIC_NUMBER` | `10I8` | `NATOM` | *(Amber 12+)* IUPAC atomic number $Z$ (`0` or `-1` for extra points `EP`/`EPW`). If absent in legacy `parm7`, OpenMM infers element from `MASS` (`amber_file_parser.py`). |
| `MASS` | `5E16.8` | `NATOM` | Atomic mass in $\text{Da}$ ($\text{g/mol}$). Virtual sites / extra points have `MASS == 0.0`. |
| `ATOM_TYPE_INDEX` | `10I8` | `NATOM` | **1-based** LJ type index $t_i \in [1, \text{NTYPES}]$ for each atom. |
| `AMBER_ATOM_TYPE` | `20a4` | `NATOM` | Force-field atom type string (e.g., `"CT  "`, `"OW  "`, `"HW  "`). Informational / legacy GB typing. |
| `RESIDUE_LABEL` | `20a4` | `NRES` | 4-character residue names (e.g., `"ALA "`, `"WAT "`, `"HOH "`). |
| `RESIDUE_POINTER` | `10I8` | `NRES` | **1-based** starting atom index of each residue $r \in [0, \text{NRES}-1]$. Residue $r$ spans 0-based atoms `RESIDUE_POINTER[r] - 1` .. `RESIDUE_POINTER[r+1] - 1` (or `NATOM` for the last residue). |

#### B. Bond, Angle, and Dihedral Sections (The $\times 3$ Coordinate-Offset Convention)

For historical Fortran array-indexing speed (`CRD(IB+1), CRD(IB+2), CRD(IB+3)`), **all atom indices in `BONDS_*`, `ANGLES_*`, and `DIHEDRALS_*` are pre-multiplied by 3** (`FileFormats.php`):
$$\text{atom\_idx\_0based} = \frac{|\text{raw\_int}|}{3}, \qquad \text{atom\_idx\_1based} = \frac{|\text{raw\_int}|}{3} + 1$$
Parameter type pointers (`ICB`, `ICT`, `ICP`), by contrast, are **standard 1-based array indices** (not multiplied by 3): $\text{param\_idx\_0based} = \text{raw\_ptr} - 1$.

1. **Bonds**:
   - `BOND_FORCE_CONSTANT` (`5E16.8`, length `NUMBND`): $K_b$ in $\text{kcal}/(\text{mol}\cdot\text{\AA}^2)$. **Note**: Amber defines $E_{\text{bond}} = K_b (r - r_0)^2$ **without a $\frac{1}{2}$ prefactor** (`FileFormats.php`).
   - `BOND_EQUIL_VALUE` (`5E16.8`, length `NUMBND`): $r_0$ in $\text{\AA}$.
   - `BONDS_INC_HYDROGEN` (`10I8`, length `3 * NBONH`) and `BONDS_WITHOUT_HYDROGEN` (`10I8`, length `3 * NBONA`): flat triplets `(IB, JB, ICB)`.

2. **Angles**:
   - `ANGLE_FORCE_CONSTANT` (`5E16.8`, length `NUMANG`): $K_\theta$ in $\text{kcal}/(\text{mol}\cdot\text{rad}^2)$, where $E_{\text{angle}} = K_\theta (\theta - \theta_0)^2$ (**no $\frac{1}{2}$ prefactor**).
   - `ANGLE_EQUIL_VALUE` (`5E16.8`, length `NUMANG`): $\theta_0$ in **radians**.
   - `ANGLES_INC_HYDROGEN` (`10I8`, length `4 * NTHETH`) and `ANGLES_WITHOUT_HYDROGEN` (`10I8`, length `4 * NTHETA`): flat quadruplets `(IT, JT, KT, ICT)`.

3. **Dihedrals & Negative 3rd/4th Atom Sign Flags**:
   - `DIHEDRAL_FORCE_CONSTANT` (`5E16.8`, length `NPTRA`): barrier half-height $\text{PK} = V_n / 2$ in $\text{kcal/mol}$, where:
     $$E_{\text{dihed}}(\phi) = \text{PK} \cdot \left[1 + \cos(\text{PN} \cdot \phi - \text{PHASE})\right]$$
   - `DIHEDRAL_PERIODICITY` (`5E16.8`, length `NPTRA`): float periodicity $\text{PN}$ (cast/rounded to integer $n \ge 0$ in `PeriodicTorsionForce`).
   - `DIHEDRAL_PHASE` (`5E16.8`, length `NPTRA`): phase shift $\text{PHASE}$ ($\gamma$) in **radians**.
   - `DIHEDRALS_INC_HYDROGEN` (`10I8`, length `5 * NPHIH`) and `DIHEDRALS_WITHOUT_HYDROGEN` (`10I8`, length `5 * NPHIA`): flat quintuplets `(IP, JP, KP, LP, ICP)`:
     - **`KP < 0` (Negative 3rd atom index)**: **Suppresses 1–4 nonbonded (electrostatic and LJ) interactions** between end atoms `IP` and `LP` (`FileFormats.php`; `amber_file_parser.py`). `tleap` sets `KP < 0` in three cases:
       1. **Multi-term Fourier dihedrals** sharing the same 4 atoms: the first term has `KP >= 0` (generating the single 1–4 scaled pair), and all subsequent terms on that quartet have `KP < 0` so the 1–4 interaction is not double-counted.
       2. **Ring systems (4-, 5-, or 6-membered rings)** where atoms 1 and 4 are simultaneously 1–2 bonded, 1–3 angle-connected, or already bridged by another 1–4 path.
       3. **Improper torsions** (which have both `KP < 0` and `LP < 0`).
     - **`LP < 0` (Negative 4th atom index)**: Marks the term as an **improper torsion** (`FileFormats.php`). Amber impropers use the exact same $E = \text{PK}[1 + \cos(\text{PN}\cdot\phi - \text{PHASE})]$ potential as proper torsions, so both map to `PeriodicTorsionForce`.
     - **Atom 0 (`0 * 3 = 0`) Sign Invariant**: Because integer `-0 == 0` cannot carry a negative sign, `tleap` and `ParmEd` order dihedral quartets so that 0-based atom `0` (1-based atom `1`) is placed in `IP` or `JP` rather than a negated `KP` or `LP` slot.
   - **Per-Dihedral 1–4 Scaling Sections** *(Amber 11+)*:
     - `SCEE_SCALE_FACTOR` (`5E16.8`, length `NPTRA`): per-torsion-type 1–4 electrostatic divisor (standard Amber ff94–ff19SB / GAFF = `1.2`; GLYCAM06 carbohydrate torsions = `1.0`).
     - `SCNB_SCALE_FACTOR` (`5E16.8`, length `NPTRA`): per-torsion-type 1–4 Lennard-Jones divisor (standard Amber = `2.0`; GLYCAM06 = `1.0`).
     - **Fallback Rule**: If `SCEE_SCALE_FACTOR` or `SCNB_SCALE_FACTOR` is absent (pre-Amber 11 `parm7`) or an entry for a dummy/unused torsion type is `0.0`, OpenMM defaults to `scee = 1.2` and `scnb = 2.0` (`amber_file_parser.py`).

#### C. Nonbonded Lennard-Jones Tables and Exclusions

1. **`NONBONDED_PARM_INDEX` (`10I8`, length `NTYPES * NTYPES`)**:
   - Symmetric 2D lookup table mapping 1-based atom types $(t_i, t_j) \in [1, \text{NTYPES}]^2$ to a 1-based parameter index:
     $$\text{idx} = \text{NONBONDED\_PARM\_INDEX}\left[\text{NTYPES} \cdot (t_i - 1) + (t_j - 1)\right]$$
   - If $\text{idx} > 0$: 1-based index into `LENNARD_JONES_ACOEF` and `LENNARD_JONES_BCOEF`:
     $$E_{\text{LJ}}(r) = \frac{A_{ij}}{r^{12}} - \frac{B_{ij}}{r^6}$$
     where $A_{ij}$ is in $\text{kcal}\cdot\text{\AA}^{12}/\text{mol}$ and $B_{ij}$ is in $\text{kcal}\cdot\text{\AA}^{6}/\text{mol}$ (`FileFormats.php`).
   - If $\text{idx} < 0$: `-\text{idx}` indexes into `HBOND_ACOEF` and `HBOND_BCOEF` (legacy 10–12 H-bond potential $C/r^{12} - D/r^{10}$, unused in all modern Amber force fields where `HBOND_ACOEF`/`HBOND_BCOEF` are all zeros or `NPHB == 0`; `amber_file_parser.py` raises an error if non-zero 10–12 coefficients are active).
2. **`LENNARD_JONES_ACOEF` & `LENNARD_JONES_BCOEF` (`5E16.8`, length `NTYPES * (NTYPES + 1) / 2`)**:
   - Pairwise 12–6 coefficients. Diagonal entries ($t_i = t_j$) yield single-type parameters:
     - If $A_{ii} == 0$ or $B_{ii} == 0$ (e.g., TIP3P `HW` hydrogens or `EPW` virtual sites): $\sigma_i = 1.0\text{ \AA}$ ($0.1\text{ nm}$ placeholder in OpenMM) and $\epsilon_i = 0.0$.
     - Otherwise:
       $$\sigma_i = \left(\frac{A_{ii}}{B_{ii}}\right)^{1/6}\text{ \AA}, \qquad \epsilon_i = \frac{B_{ii}^2}{4 A_{ii}}\text{ kcal/mol}$$
       (Note: $R_{\min,ii} = 2^{1/6} \sigma_i = (2 A_{ii} / B_{ii})^{1/6}$).
3. **`NUMBER_EXCLUDED_ATOMS` (`10I8`, length `NATOM`) & `EXCLUDED_ATOMS_LIST` (`10I8`, length `NNB`)**:
   - Stores **upper-triangular ($j > i$)** excluded partners (all 1–2, 1–3, 1–4, and extra-point exclusions) using **1-based atom indices** (`FileFormats.php`).
   - **Critical Dummy-Zero Edge Case**: Fortran `sander` requires every atom $i$ to consume at least 1 slot in `EXCLUDED_ATOMS_LIST` (`NUMBER_EXCLUDED_ATOMS[i] >= 1`). When an atom has **no** excluded partners $j > i$ (for example, monoatomic ions $\text{Na}^+/\text{Cl}^-$ or the last atom in every water molecule!), `NUMBER_EXCLUDED_ATOMS[i] == 1` and its single entry in `EXCLUDED_ATOMS_LIST` is **`0`** (`FileFormats.php`; `amber_file_parser.py`). Parsers **must filter out `0` entries** rather than subtracting `1` blindly (which would underflow to `-1` / `usize::MAX`).

#### D. CMAP, Off-Diagonal LJ, and CHAMBER Sections

1. **Amber Native CMAP (`ff19SB` / `amber_file_parser.py`)**:
   - `CMAP_COUNT` (`2I8`): 2 integers `[num_cmap_terms, num_cmap_types]`.
   - `CMAP_RESOLUTION` (`20I4`): `num_cmap_types` integers specifying grid size $N$ along each axis (e.g., `24` for a $24 \times 24$ grid with $15^\circ$ spacing).
   - `CMAP_PARAMETER_01`, `CMAP_PARAMETER_02`, ... (`8F9.5`, length $N^2$ each): tabulated energy grid values in **$\text{kcal/mol}$** evaluated over $\phi, \psi \in [-180^\circ, +180^\circ)$ (`FileFormats.php`).
   - `CMAP_INDEX` (`6I8`, length `6 * num_cmap_terms`): 6 integers `(i, j, k, l, m, cmap_type_idx)` per coupled torsion $(i,j,k,l)$ and $(j,k,l,m)$. **Crucial difference from `BONDS_*`/`DIHEDRALS_*`**: `i, j, k, l, m` in `CMAP_INDEX` are **direct 1-based atom serial numbers (NOT multiplied by 3!)**, and `cmap_type_idx` is a 1-based map index (`ParmEd` `parmed/amber/_amberparm.py`; `amber_file_parser.py`).
2. **CHAMBER Extensions (`CTITLE`, `CHARMM_*`, `LENNARD_JONES_14_*`)**:
   - Topologies converted from CHARMM via `chamber` / `ParmEd` replace `TITLE` with `CTITLE` and add `CHARMM_UREY_BRADLEY_COUNT`, `CHARMM_UREY_BRADLEY`, `CHARMM_UREY_BRADLEY_FORCE_CONSTANT`, `CHARMM_UREY_BRADLEY_EQUIL_VALUE`, `CHARMM_NUM_IMPROPERS`, `CHARMM_IMPROPERS`, `CHARMM_NIMPHI`, `CHARMM_IMPROPER_FORCE_CONSTANT`, `CHARMM_IMPROPER_PHASE`, `LENNARD_JONES_14_ACOEF`, `LENNARD_JONES_14_BCOEF`, and `CHARMM_CMAP_*`.
   - **OpenMM Behavior**: Upstream OpenMM's native `AmberPrmtopFile` (`amber_file_parser.py`) **does not support `CHAMBER` (`CTITLE` / `CHARMM_UREY_BRADLEY` / `CHARMM_IMPROPER`) topologies** (users are directed to `CHARMMPsfFile` or `ParmEd`). Detecting `CTITLE` or `CHARMM_*` flags and returning a clear unsupported-format diagnostic matches upstream OpenMM (`github.com/openmm/openmm`).
   - Similarly, `%FLAG IPOL` (`1I8`, value `> 0`) or `POLARIZABILITY` indicates a polarizable topology, and `LENNARD_JONES_CCOEF` indicates a 12-6-4 ion potential; a fixed-charge engine must reject `IPOL > 0` / `IFPERT > 0` cleanly at parse time.

#### E. Periodic Box & Implicit-Solvent Sections

1. **Periodic Box & Molecule Grouping** (present when `IFBOX > 0`):
   - `SOLVENT_POINTERS` (`3I8`): `[IPTRES, NSPM, NSPSOL]` — final solute residue index (`IPTRES`), total molecule count (`NSPM`), and 1-based index of first solvent molecule (`NSPSOL`) (`FileFormats.php`).
   - `ATOMS_PER_MOLECULE` (`10I8`, length `NSPM`): contiguous atom counts per bonded molecule ($\sum = \text{NATOM}$).
   - `BOX_DIMENSIONS` (`5E16.8`, length `4`): `[OLDBETA, A, B, C]` — box angle `OLDBETA` (degrees) and edge lengths `A, B, C` ($\text{\AA}$). Marked **deprecated** in `FileFormats.php` because simulation box vectors are authoritative in the paired `inpcrd`/`rst7` file, though OpenMM's `AmberPrmtopFile` uses `BOX_DIMENSIONS` as a fallback default on `Topology` if `IFBOX > 0` (`amberprmtopfile.py`):
     - `IFBOX == 0`: Non-periodic.
     - `IFBOX == 1`: Orthorhombic ($\alpha = \beta = \gamma = 90^\circ$).
     - `IFBOX == 2`: Truncated octahedron ($\alpha = \beta = \gamma = \arccos(-1/3) \approx 109.471219^\circ$).
     - `IFBOX == 3`: General triclinic (angles supplied in `inpcrd`/`rst7` or `.ncrst`).
2. **Implicit-Solvent Generalized Born Sections**:
   - `RADIUS_SET` (`1a80`): human-readable radii set identifier written by `tleap` (e.g., `"Bondi radii (bondi)"`, `"amber6 modified Bondi radii (amber6)"`, `"modified Bondi radii (mbondi)"`, `"H(N)-modified Bondi radii (mbondi2)"`, `"ArgH and AspGluO modified Bondi2 radii (mbondi3)"`).
   - `RADII` (`5E16.8`, length `NATOM`): intrinsic atomic Born radii $\rho_i$ in **$\text{\AA}$** (`FileFormats.php`).
   - `SCREEN` (`5E16.8`, length `NATOM`): dimensionless pairwise overlap screening parameters $S_i$ used directly by `HCT` (`igb=1`), `OBC1` (`igb=2`), and `OBC2` (`igb=5`) (note: `GBn` and `GBn2` override `SCREEN` with element-specific screening constants; see §3.3).

---

## 2. Amber Coordinates & Restart Formats (`inpcrd` / `rst7` / `.ncrst`)

### 2.1 ASCII Coordinate / Restart Format (`inpcrd` / `rst7` / `restrt`)

Documented at `https://ambermd.org/FileFormats.php#restart`:

1. **Line 1 — Title**:
   - Arbitrary title line (`A80`, up to 80 characters; **may be completely empty/blank**). Note: Must **not** start with `CDF\x01`/`CDF\x02` (which identifies a binary NetCDF restart) or `%VERSION` (which identifies a `prmtop` accidentally passed as coordinates).
2. **Line 2 — Atom Count & Optional Time / Temperature**:
   - Legacy Fortran format: `(I5, 5E15.7)` for `NATOM < 100,000`, widened to `(I6, E15.7)` for `100,000 <= NATOM < 1,000,000`, and free whitespace-separated integers/floats for `NATOM >= 1,000,000` (`FileFormats.php`).
   - Token 1 (required): `NATOM` (must equal `prmtop` `POINTERS[0]`).
   - Token 2 (optional): simulation time $t$ in **picoseconds ($\text{ps}$)** (omitted in fresh `tleap` `inpcrd` files, present in `rst7` restarts).
   - Token 3 (optional): target replica temperature ($\text{K}$) in REMD restart files.
3. **Coordinates Block (`6F12.7`)**:
   - $\lceil \text{NATOM} / 2 \rceil = (\text{NATOM} + 1) / 2$ lines.
   - Each field is **fixed-width 12 columns** (`F12.7`, 7 decimal places) storing $x_1, y_1, z_1, x_2, y_2, z_2$ in **Ångströms ($\text{\AA}$)**. If `NATOM` is odd, the final coordinate line contains only 3 values (36 columns).
   - **Unit conversion to OpenMM**: $\mathbf{r}_{\text{nm}} = 0.1 \cdot \mathbf{r}_{\text{\AA}}$.
   - **Fixed-width overflow hazard**: Values outside `[-999.9999999, 9999.9999999]` overflow `F12.7` in Fortran writers into `************`, which must be rejected as a malformed/overflowed coordinate field (`FileFormats.php`).
4. **Optional Velocities Block (`6F12.7`)**:
   - Present in MD restart files (`rst7`); absent in energy-minimization restarts and `tleap` `inpcrd` files.
   - Immediately follows the coordinates block and occupies another $\lceil \text{NATOM} / 2 \rceil$ lines of `6F12.7`.
   - **Exact Velocity Scaling Factor (`20.455`)**: Amber stores raw velocities in units of $\text{\AA} / \tau_{\text{Amber}}$, where $\tau_{\text{Amber}} = \frac{1}{20.455}\text{ ps} \approx 48.88821\text{ fs}$ (`FileFormats.php`). Therefore, to convert raw file floats $v_{\text{raw}}$ into physical velocities:
     $$v_{\text{\AA/ps}} = 20.455 \cdot v_{\text{raw}}, \qquad v_{\text{nm/ps}} = \frac{20.455}{10} \cdot v_{\text{raw}} = 2.0455 \cdot v_{\text{raw}}$$
5. **Optional Periodic Box Line (`6F12.7` or `3F12.7`)**:
   - Final non-empty line of the file when periodic boundary conditions are present:
     - Standard `6F12.7` (72 columns): `A, B, C, alpha, beta, gamma` — box edge lengths $a, b, c$ in **$\text{\AA}$** and inter-axial angles $\alpha = \angle(\mathbf{b},\mathbf{c}), \beta = \angle(\mathbf{a},\mathbf{c}), \gamma = \angle(\mathbf{a},\mathbf{b})$ in **degrees**.
     - Legacy orthorhombic `3F12.7` (36 columns): `A, B, C` only, with $\alpha = \beta = \gamma = 90.0^\circ$.
6. **Exact Block Disambiguation Rule**:
   Let $L_{\text{blk}} = \lceil \text{NATOM} / 2 \rceil$, and let $L_{\text{data}}$ be the number of non-trailing-blank lines after Line 2 (`amber_file_parser.py`):
   - $L_{\text{data}} == L_{\text{blk}}$: coordinates only (no velocities, no box).
   - $L_{\text{data}} == L_{\text{blk}} + 1$: coordinates + periodic box line (unless `NATOM <= 2` and no box exists, disambiguated by checking 6 vs $3 \cdot \text{NATOM}$ fields and `IFBOX`).
   - $L_{\text{data}} == 2 L_{\text{blk}}$: coordinates + velocities (no box).
   - $L_{\text{data}} == 2 L_{\text{blk}} + 1$: coordinates + velocities + periodic box line.

### 2.2 Amber NetCDF Binary Restart Format (`.ncrst` / `AMBERRESTART`)

Documented at `https://ambermd.org/AmberNetcdf.php` (*Amber NetCDF Trajectory/Restart Convention v1.0*, Mongan & Roe):

- **Underlying Binary Container**: **NetCDF-3 Classic (`CDF\x01`) or 64-bit Offset (`CDF\x02`)** (big-endian XDR header + 4-byte-aligned big-endian IEEE-754 arrays; **not** HDF5/NetCDF-4).
- **Required Global Attributes**:
  - `Conventions = "AMBERRESTART"` (distinguishes single-frame restarts from multi-frame trajectories, which use `Conventions = "AMBER"`).
  - `ConventionVersion = "1.0"`.
  - Optional: `title`, `application`, `program`, `programVersion`.
- **Dimensions**:
  - `atom = NATOM`, `spatial = 3`, `cell_spatial = 3`, `cell_angular = 3`, `label = 5`. (No `frame` unlimited dimension in `AMBERRESTART`.)
- **Variables (stored in `NC_DOUBLE` / `f64` for full restart precision)**:
  - `double time` (`units = "picosecond"`): scalar simulation time.
  - `double coordinates(atom, spatial)` (`units = "angstrom"`): flat $N \times 3$ IEEE-754 `f64` array in $\text{\AA}$.
  - `double velocities(atom, spatial)` *(optional)* (`units = "angstrom/picosecond"`, **`scale_factor = 20.455f`**): raw values stored in Amber internal units; readers **must multiply by the variable's `scale_factor` attribute (`20.455`)** to obtain $\text{\AA}/\text{ps}$ (`AmberNetcdf.php`).
  - `double cell_lengths(cell_spatial)` *(optional)* (`units = "angstrom"`): `[a, b, c]`.
  - `double cell_angles(cell_angular)` *(optional)* (`units = "degree"`): `[alpha, beta, gamma]`.

### 2.3 Modern AmberTools & Amber Engine Defaults (ASCII vs NetCDF)

| Tool / Stage | Default Output Format | Command / Flag Controlling Format |
|---|---|---|
| **`tleap` / `xleap`** (AmberTools system preparation) | **ASCII** `prmtop` + **ASCII** `inpcrd`/`rst7` | `saveAmberParm unit top.parm7 crd.rst7` writes ASCII; NetCDF requires explicit `saveAmberParmNetcdf` (AmberTools Manual). |
| **`sander` / `pmemd` / `pmemd.cuda`** (Amber 16+ MD runs) | **NetCDF** `.ncrst` (`ntxo = 2`) & `.nc` (`ioutfm = 1`) | Since Amber 16, `ntxo` defaults to `2` (NetCDF-3 restart); `ntxo = 1` writes ASCII `rst7`. Both `-c` inputs auto-detect ASCII vs NetCDF via `CDF` magic bytes. |
| **`cpptraj` / `ParmEd`** | Extension-driven (`.rst7`/`.inpcrd` $\to$ ASCII; `.ncrst` $\to$ NetCDF-3) | Auto-detects on read; converts losslessly via `trajout out.rst7 restart` or `out.ncrst ncrestart`. |
| **Upstream OpenMM `AmberInpcrdFile`** | **ASCII** natively (NetCDF-3 via `scipy.io.netcdf` / `ParmEd`) | Benchmark fixtures and `tleap` outputs remain overwhelmingly ASCII `prmtop` + ASCII `inpcrd`/`rst7`, while mid-trajectory Amber restarts frequently use `.ncrst`. |

---

## 3. Upstream OpenMM Amber → `System` Mapping & Implicit Solvent Equations

### 3.1 Bonded, Constraint, Water (`SETTLE`), Virtual Site, and Nonbonded Mapping

In `openmm/app/amberprmtopfile.py` and `openmm/app/internal/amber_file_parser.py`, `AmberPrmtopFile.createSystem(...)` maps `prmtop` sections into an `openmm.System` using SI/OpenMM internal units (**$\text{nm}$**, **$\text{ps}$**, **$\text{Da}$**, **$e$**, **$\text{rad}$**, **$\text{kJ/mol}$**, with $1\text{ kcal} = 4.184\text{ kJ}$ exact):

1. **Particles & Hydrogen Mass Repartitioning (`hydrogenMass`)**:
   - Adds `NATOM` particles with `MASS[i]`.
   - If `hydrogenMass` is specified (e.g., `1.5*dalton` or `3.024*dalton` for $4\text{ fs}$ timesteps), for every non-water hydrogen ($Z = 1$) bonded to a heavy atom, $\Delta m = m_{\text{target}} - m_{\text{H}}$ is added to the hydrogen and subtracted from its parent heavy atom, keeping total molecular mass invariant (`amberprmtopfile.py`).
2. **Rigid Water Detection (`SETTLE`) and Extra Points**:
   - **Amber 3-site water convention**: In `tleap`, 3-site rigid water models (`TIP3P`, `SPC/E`, `OPC3`, etc.) contain **three bonds in `BONDS_INC_HYDROGEN`**: $\text{O–H}_1$, $\text{O–H}_2$, and an explicit **$\text{H}_1\text{–H}_2$ bond** (used by Amber's `SHAKE` to rigidify the water triangle, often paired with a zero-force-constant or omitted H–O–H angle).
   - When `rigidWater=True` (default), OpenMM identifies water residues (3 atoms: 1 O + 2 H, or 4/5 atoms with massless `EP` sites), **omits the internal water bonds and H–O–H angle from `HarmonicBondForce` / `HarmonicAngleForce`**, and adds **3 distance constraints** ($d_{\text{OH}_1}, d_{\text{OH}_2}, d_{\text{H}_1\text{H}_2}$) to `System`. OpenMM's constraint subsystem automatically recognizes any disjoint 3-atom, 3-constraint triangle as a **`SETTLE`** cluster (`amber_file_parser.py`; OpenMM User Guide).
   - If `rigidWater=False` and `constraints=None`, the artificial $\text{H}_1\text{–H}_2$ SHAKE bond in Amber TIP3P **must still be suppressed** only if flexible water parameters are intended; note that raw Amber `prmtop` TIP3P files literally carry a harmonic $\text{H–H}$ entry in `BONDS_INC_HYDROGEN` unless rigidified.
   - **4-site / 5-site waters (`NUMEXTRA > 0`, e.g., `TIP4P-Ew`, `OPC`)**: Massless particles (`MASS == 0.0`) within a 4-site water residue are attached via `ThreeParticleAverageSite` positioned along the $\text{H}_1\text{–O–H}_2$ bisector using the equilibrium O–EP distance from the topology (`amber_file_parser.py`).
3. **Bonds (`HarmonicBondForce`) & Bond Constraints (`HBonds`, `AllBonds`, `HAngles`)**:
   - OpenMM defines $E_{\text{bond}} = \frac{1}{2} k (r - r_0)^2$, whereas Amber omits the $\frac{1}{2}$:
     $$r_{0,\text{OMM}} = 0.1 \cdot r_{0,\text{Amber}}\text{ nm}, \qquad k_{\text{OMM}} = 2 \cdot 4.184 \cdot 100 \cdot K_{b,\text{Amber}} = 836.8 \cdot K_{b,\text{Amber}}\text{ kJ}/(\text{mol}\cdot\text{nm}^2)$$
   - Under `constraints=HBonds` (bonds from `BONDS_INC_HYDROGEN` or involving $Z=1$), `AllBonds`, or `HAngles`: constrained bonds call `system.addConstraint(i, j, r0_nm)` and are **excluded from `HarmonicBondForce`** unless `flexibleConstraints=True`.
4. **Angles (`HarmonicAngleForce`) & `HAngles`**:
   - OpenMM defines $E_{\text{angle}} = \frac{1}{2} k_\theta (\theta - \theta_0)^2$:
     $$\theta_{0,\text{OMM}} = \theta_{0,\text{Amber}}\text{ rad}, \qquad k_{\theta,\text{OMM}} = 2 \cdot 4.184 \cdot K_{\theta,\text{Amber}} = 8.368 \cdot K_{\theta,\text{Amber}}\text{ kJ}/(\text{mol}\cdot\text{rad}^2)$$
   - Under `constraints=HAngles`, angles of type $\text{H–X–H}$ or $\text{H–O–X}$ are replaced by a 1–3 distance constraint $d_{13} = \sqrt{d_{12}^2 + d_{23}^2 - 2 d_{12} d_{23} \cos\theta_0}$ (and omitted from `HarmonicAngleForce` unless `flexibleConstraints=True`).
5. **Dihedrals (`PeriodicTorsionForce`)**:
   - Both proper and improper (`LP < 0`) torsions use the identical cosine series:
     $$E_{\text{torsion}}(\phi) = k \left[1 + \cos(n\phi - \gamma)\right], \qquad k_{\text{OMM}} = 4.184 \cdot \text{PK}_{\text{Amber}}\text{ kJ/mol}, \quad n = \text{round}(\text{PN}), \quad \gamma = \text{PHASE}$$
   - Terms with $\text{PK} == 0.0$ are omitted from `PeriodicTorsionForce` to avoid wasted force evaluations, **but proper dihedrals with `PK == 0.0` and `KP >= 0` still register their 1–4 nonbonded exception** (`amber_file_parser.py`).
6. **Coupled Backbone Maps (`CMAPTorsionForce`)**:
   - Amber `CMAP_PARAMETER_*` stores $N \times N$ values in $\text{kcal/mol}$ over $[-\pi, \pi) \times [-\pi, \pi)$.
   - OpenMM `CMAPTorsionForce` expects energy in $\text{kJ/mol}$ ($\times 4.184$) over **$[0, 2\pi) \times [0, 2\pi)$**, requiring a cyclic shift of **`N // 2`** along both $\phi$ and $\psi$ grid axes (`(idx + N // 2) % N`), followed by `addTorsion(map_idx - 1, i-1, j-1, k-1, l-1, j-1, k-1, l-1, m-1)` (`CMAPTorsionForce` docs; `amber_file_parser.py`).
7. **Nonbonded Interactions (`NonbondedForce`), 1–4 Exceptions, Off-Diagonal LJ, and Cutoffs**:
   - **Per-particle parameters**: $q_i = \text{CHARGE}[i] / 18.2223$, $\sigma_i = 0.1 \cdot (A_{ii}/B_{ii})^{1/6}\text{ nm}$, $\epsilon_i = 4.184 \cdot \frac{B_{ii}^2}{4 A_{ii}}\text{ kJ/mol}$ (with $\sigma_i = 0.1\text{ nm}, \epsilon_i = 0$ when $A_{ii} = 0$ or $B_{ii} = 0$).
   - **Off-diagonal LJ detection**: OpenMM checks every pair $(t_1, t_2)$ in `LENNARD_JONES_ACOEF`/`BCOEF` against Lorentz-Berthelot combining rules ($\sigma_{12} = \frac{1}{2}(\sigma_1 + \sigma_2)$, $\epsilon_{12} = \sqrt{\epsilon_1 \epsilon_2}$). If off-diagonal overrides exist (e.g., Li/Merz 12-6 ion NBFIX pairs), OpenMM zeroes particle $\epsilon_i$ on `NonbondedForce` (keeping charges and 1–4 exceptions on `NonbondedForce`) and attaches a `CustomNonbondedForce` (`"a/r^12 - b/r^6"`) backed by two `Discrete2DFunction(NTYPES, NTYPES, ...)` tables (`amber_file_parser.py`).
   - **Exclusions & 1–4 Exceptions**:
     1. First, every non-zero pair $(i, j)$ in `EXCLUDED_ATOMS_LIST` is registered as a full exclusion (`chargeProd = 0`, `sigma = 0.1`, `epsilon = 0`). Note that `EXCLUDED_ATOMS_LIST` in Amber **includes** 1–4 pairs alongside 1–2 and 1–3 pairs (`FileFormats.php`).
     2. Next, every proper dihedral (`KP >= 0` and `LP >= 0`) whose end pair $(i, l)$ is **not** also 1–2 bonded or 1–3 angle-connected overwrites (`replace=True`) that pair's exception in `NonbondedForce` with scaled 1–4 parameters using `scee = SCEE_SCALE_FACTOR[ICP-1]` and `scnb = SCNB_SCALE_FACTOR[ICP-1]`:
        $$q_{\text{prod},14} = \frac{q_i q_l}{\text{scee}}, \qquad \sigma_{14} = 0.1 \cdot \left(\frac{A_{t_i t_l}}{B_{t_i t_l}}\right)^{1/6}\text{ nm}, \qquad \epsilon_{14} = \frac{4.184}{\text{scnb}} \cdot \frac{B_{t_i t_l}^2}{4 A_{t_i t_l}}\text{ kJ/mol}$$
   - **Nonbonded Methods & Dispersion Correction**:
     - `NoCutoff` $\to$ `NonbondedForce::NoCutoff`
     - `CutoffNonPeriodic` $\to$ `NonbondedForce::CutoffNonPeriodic`
     - `CutoffPeriodic` $\to$ `NonbondedForce::CutoffPeriodic` (uses Reaction Field with default $\varepsilon_{\text{rf}} = 78.3$ in explicit solvent; **forced to $\varepsilon_{\text{rf}} = 1.0$** when `implicitSolvent` is active so continuum electrostatics are not double-counted! (`GBSAOBCForce` docs; `amber_file_parser.py`)).
     - `Ewald` $\to$ `NonbondedForce::Ewald`, `PME` $\to$ `NonbondedForce::PME`, `LJPME` $\to$ `NonbondedForce::LJPME` (with `ewaldErrorTolerance = 0.0005` default).
     - **Switching Function**: enabled on `NonbondedForce` (and off-diagonal `CustomNonbondedForce`) when `0 < switchDistance < nonbondedCutoff`.
     - **Long-Range LJ Dispersion Correction**: `NonbondedForce.setUseDispersionCorrection(True)` is **enabled by default** in OpenMM (matching Amber's default `vdwmeth = 1` analytical isotropic continuum tail integral for energy and pressure).

### 3.2 Periodic Box Vector Conversion & Reduced Triclinic Form

Given lengths $(a, b, c)$ in $\text{nm}$ ($0.1 \times \text{\AA}$) and angles $(\alpha, \beta, \gamma)$ in radians from `inpcrd`/`rst7` (or `.ncrst`), the unreduced lower-triangular lattice vectors are (`amberinpcrdfile.py`; OpenMM Theory Guide):
$$\mathbf{a}_0 = (a, \; 0, \; 0)$$
$$\mathbf{b}_0 = (b \cos\gamma, \; b \sin\gamma, \; 0)$$
$$c_x = c \cos\beta, \qquad c_y = \frac{c (\cos\alpha - \cos\beta \cos\gamma)}{\sin\gamma}, \qquad c_z = \sqrt{c^2 - c_x^2 - c_y^2}, \qquad \mathbf{c}_0 = (c_x, \; c_y, \; c_z)$$
OpenMM requires periodic box vectors $(\mathbf{a}, \mathbf{b}, \mathbf{c})$ to satisfy **reduced lower-triangular invariants**:
$$a_x > 0, \quad b_y > 0, \quad c_z > 0, \qquad a_x \ge 2|b_x|, \quad a_x \ge 2|c_x|, \quad b_y \ge 2|c_y|$$
achieved via sequential integer lattice shifts:
1. $\mathbf{c} \leftarrow \mathbf{c} - \mathbf{b} \cdot \text{round}(c_y / b_y)$
2. $\mathbf{c} \leftarrow \mathbf{c} - \mathbf{a} \cdot \text{round}(c_x / a_x)$
3. $\mathbf{b} \leftarrow \mathbf{b} - \mathbf{a} \cdot \text{round}(b_x / a_x)$
(Crucial for Amber `IFBOX == 2` truncated octahedra, where $\alpha = \beta = \gamma = 109.471219^\circ \implies \cos\alpha = -1/3$, which lies right on the reduction boundary `|b_x| / a_x = 1/3 <= 1/2`!)

### 3.3 Implicit Solvent (`igb = 1, 2, 5, 7, 8`), Salt Screening (`kappa`), and ACE Surface Area

#### Architectural Split in Upstream OpenMM
- OpenMM's C++ `GBSAOBCForce` **only implements zero-salt `OBC2` (`igb=5` with $\alpha=1.0, \beta=0.8, \gamma=4.85$, $\kappa = 0$)** plus the ACE surface-area term (`GBSAOBCForce` API docs).
- Whenever `implicitSolvent` is `HCT` (`igb=1`), `OBC1` (`igb=2`), `GBn` (`igb=7`), `GBn2` (`igb=8`), **or whenever `implicitSolventSaltConc > 0` / `implicitSolventKappa > 0` (even for `OBC2`!)**, `amber_file_parser.py` instantiates a `CustomGBForce` constructed by `openmm/app/internal/customgbforces.py` (`GBSAHCTForce`, `GBSAOBC1Force`, `GBSAOBC2Force`, `GBSAGBnForce`, `GBSAGBn2Force`), while setting `NonbondedForce` `reactionFieldDielectric = 1.0`.
- **Implication for `md-package` Stage 1 Seam**: Supporting all five Amber `igb` models and Debye-Hückel salt screening **does not require a general `CustomGBForce` expression JIT**; all five models share one unified two-pass GB+ACE pipeline parameterized by `(offset, alpha_i, beta_i, gamma_i, screen_i, neck_scale, kappa, sasa_energy)`.

#### Pass 1: Effective Born Radii $R_i$

Let $r_i = 0.1 \cdot \text{RADII}[i]$ ($\text{nm}$) be the intrinsic atomic radius from `prmtop`, $r_{\text{off}}$ be the dielectric offset, $\tilde{\rho}_i = r_i - r_{\text{off}}$ be the offset radius (`or` in OpenMM), and $s_j = S_j \cdot \tilde{\rho}_j$ be atom $j$'s screened offset radius.

1. **HCT Pairwise Descreening Integral $I_{ij}^{\text{vdW}}(r_{ij}, \tilde{\rho}_i, s_j)$** (summed over all $j \ne i$, including 1–2/1–3/1–4 bonded neighbors! GB Born-radii integrals **do not exclude bonded pairs**):
   - If $r_{ij} \ge \tilde{\rho}_i + s_j$ (no overlap beyond $r_{ij} + s_j$, wait: non-overlapping spheres **still contribute**!):
     - Specifically, let $L_{ij} = \max\left(\tilde{\rho}_i, \; |r_{ij} - s_j|\right)$ and $U_{ij} = r_{ij} + s_j$:
     - For $r_{ij} + s_j \le \tilde{\rho}_i$ (atom $j$ completely inside $\tilde{\rho}_i$): $I_{ij}^{\text{vdW}} = 0$.
     - For $L_{ij} < U_{ij}$ (i.e., $r_{ij} + s_j > \tilde{\rho}_i$):
       $$I_{ij}^{\text{vdW}} = \frac{1}{2} \left[ \frac{1}{L_{ij}} - \frac{1}{U_{ij}} + \frac{r_{ij}}{4}\left(\frac{1}{U_{ij}^2} - \frac{1}{L_{ij}^2}\right) + \frac{1}{2 r_{ij}} \ln\left(\frac{L_{ij}}{U_{ij}}\right) + \frac{s_j^2}{4 r_{ij}}\left(\frac{1}{L_{ij}^2} - \frac{1}{U_{ij}^2}\right) \right]$$
       *(Note: when $\tilde{\rho}_i < s_j - r_{ij}$, i.e., atom $i$'s center lies deep inside sphere $j$, HCT/Amber adds the interior shell correction $2\left(\tilde{\rho}_i^{-1} - L_{ij}^{-1}\right)$ only if specified; in OpenMM `customgbforces.py`, `step(r + sr2 - or1)` uses $L = \max(\text{or}_1, |r - \text{sr}_2|)$ directly alongside `step(or1 - r - sr2)` handling.)*

2. **Neck Correction Integral $I_{ij}^{\text{neck}}$ (`GBn` / `igb=7` and `GBn2` / `igb=8` only)**:
   - Active only for pairs within neck reach: $r_{ij} < r_i + r_j + 2 r_w$, where $2 r_w = 0.28\text{ nm}$ ($2.8\text{ \AA}$) (Mongan et al. 2007; `customgbforces.py`):
     $$I_{ij}^{\text{neck}} = S_{\text{neck}} \cdot \frac{m_0(r_i, r_j)}{1 + 100\,(r_{ij} - d_0(r_i, r_j))^2 + 0.3 \times 10^6\,(r_{ij} - d_0(r_i, r_j))^6}$$
     *(in $\text{nm}$, where $100 = (10\text{ \AA/nm})^2$ and $10^6 = (10\text{ \AA/nm})^6$; in $\text{\AA}$ units the denominator is $1 + (r_{ij} - d_0)^2 + 0.3(r_{ij} - d_0)^6$ with $m_0$ in $\text{\AA}^{-1}$ and $d_0$ in $\text{\AA}$)*.
   - **`(d0, m0)` $21 \times 21$ Lookup Grid**: Tabulated in Mongan et al. 2007 (Table 1) and `openmm/app/internal/customgbforces.py` for intrinsic radii $r_i, r_j \in [1.00\text{ \AA}, 2.00\text{ \AA}]$ in increments of $0.05\text{ \AA}$ ($[0.10\text{ nm}, 0.20\text{ nm}]$ in $0.005\text{ nm}$ steps), interpolated via `Continuous2DFunction` (or discrete index lookup per atom radius in Amber `sander`/`pmemd`).

3. **Combining $I_i = \sum_{j \ne i} (I_{ij}^{\text{vdW}} + I_{ij}^{\text{neck}})$ into Effective Born Radius $R_i$**:
   - **For `HCT` (`igb=1`)**:
     $$R_i = \max\left(r_i, \; \frac{1}{\tilde{\rho}_i^{-1} - I_i}\right)$$
   - **For `OBC1` (`igb=2`), `OBC2` (`igb=5`), `GBn` (`igb=7`), and `GBn2` (`igb=8`)**:
     Let $\Psi_i = \tilde{\rho}_i \cdot I_i$. Then:
     $$R_i = \frac{1}{\tilde{\rho}_i^{-1} - r_i^{-1} \tanh\left(\alpha_i \Psi_i - \beta_i \Psi_i^2 + \gamma_i \Psi_i^3\right)}$$

#### Complete Five-Model Parameter Table (`customgbforces.py`, Mongan 2007, Nguyen 2013/2015)

| Model | Amber `igb` | Recommended `RADIUS_SET` | Offset $r_{\text{off}}$ ($\text{nm}$ / $\text{\AA}$) | Neck Scale $S_{\text{neck}}$ | $(\alpha, \beta, \gamma)$ | Screening $S_i$ Source |
|---|---:|---|---|---|---|---|
| **`HCT`** | `igb=1` | `mbondi` | `0.009` / `0.09` | `0` (none) | None (direct HCT) | `prmtop` `%FLAG SCREEN` |
| **`OBC1`** | `igb=2` | `mbondi2` | `0.009` / `0.09` | `0` (none) | `(0.8, 0.0, 2.909125)` | `prmtop` `%FLAG SCREEN` |
| **`OBC2`** | `igb=5` | `mbondi2` | `0.009` / `0.09` | `0` (none) | `(1.0, 0.8, 4.85)` | `prmtop` `%FLAG SCREEN` |
| **`GBn`** | `igb=7` | `bondi` | `0.009` / `0.09` | `0.361825` | `(1.09511284, 1.90792938, 2.50798245)` | Element table (`GBn` below) |
| **`GBn2`** | `igb=8` | `mbondi3` | `0.0195141` / `0.195141` | `0.826836` | Element table (`GBn2` below) | Element table (`GBn2` below) |

- **`GBn` (`igb=7`) Per-Element Screening $S_x$** (Mongan et al. 2007; `GBSAGBnForce`):
  - $\text{H}: 1.09085413$, $\text{C}: 0.48435382$, $\text{N}: 0.70014731$, $\text{O}: 1.06557401$, $\text{S}: 0.60225633$, fallback (other elements): $0.5$.
- **`GBn2` (`igb=8`) Per-Element $(\alpha_x, \beta_x, \gamma_x, S_x)$** (Nguyen et al. 2013 & 2015; `GBSAGBn2Force`):
  - **H**: $\alpha = 0.788440$, $\beta = 0.798699$, $\gamma = 0.437334$, $S_{\text{H}} = 1.425952$
  - **C**: $\alpha = 0.733756$, $\beta = 0.506378$, $\gamma = 0.205844$, $S_{\text{C}} = 1.058554$
  - **N**: $\alpha = 0.503364$, $\beta = 0.316828$, $\gamma = 0.192915$, $S_{\text{N}} = 0.733599$
  - **O**: $\alpha = 0.867814$, $\beta = 0.876635$, $\gamma = 0.387882$, $S_{\text{O}} = 1.061039$
  - **S**: $\alpha = 0.867814$, $\beta = 0.876635$, $\gamma = 0.387882$, $S_{\text{S}} = -0.703469$ *(note negative sign: parsers/validators must **not** clamp $S_i \ge 0$!)*
  - **P** *(nucleic acids)*: $\alpha = 0.418365$, $\beta = 0.290054$, $\gamma = 0.1064245$, $S_{\text{P}} = 0.5$ (fallback for unparameterized elements: $\alpha = 1.0, \beta = 0.8, \gamma = 4.85, S = 0.5$).

#### Pass 2: Polar GB Solvation Energy, Salt Screening ($\kappa$), and Nonpolar ACE Term

1. **Debye-Hückel Salt Screening Parameter $\kappa$**:
   - From `implicitSolventSaltConc` $I$ (in $\text{mol/L}$), `solventDielectric` $\varepsilon_{\text{solv}}$ (default `78.5`), and `temperature` $T$ (default `298.15 K`), OpenMM computes (`amber_file_parser.py`):
     $$\kappa = 0.73 \times \sqrt{\frac{2 N_A e^2 I \cdot 1000}{\varepsilon_0 \varepsilon_{\text{solv}} k_B T}} \approx 0.73 \times 50.33355 \sqrt{\frac{I}{\varepsilon_{\text{solv}} T}}\;\text{nm}^{-1}$$
     where **`0.73`** is Amber's empirical ion-exclusion scaling factor (`sander` / `pmemd`). Can also be overridden directly via `implicitSolventKappa`.
2. **Polar Generalized Born Energy** (summed over **all** pairs $(i, j)$ including $i = j$ self-terms and 1–2/1–3/1–4 bonded pairs!):
   $$f_{ij}^{\text{GB}} = \sqrt{r_{ij}^2 + R_i R_j \exp\left(-\frac{r_{ij}^2}{4 R_i R_j}\right)}$$
   $$E_{\text{GB}} = -\frac{1}{2} \, k_e \left[ \sum_{i} \left(\frac{1}{\varepsilon_{\text{solute}}} - \frac{e^{-\kappa R_i}}{\varepsilon_{\text{solv}}}\right) \frac{q_i^2}{R_i} + 2 \sum_{i < j} \left(\frac{1}{\varepsilon_{\text{solute}}} - \frac{e^{-\kappa f_{ij}^{\text{GB}}}}{\varepsilon_{\text{solv}}}\right) \frac{q_i q_j}{f_{ij}^{\text{GB}}} \right]$$
   where $k_e = \frac{e^2 N_A}{4\pi\varepsilon_0} = 138.935456\text{ kJ}\cdot\text{nm}\cdot\text{mol}^{-1}\cdot e^{-2}$ (OpenMM `ONE_4PI_EPS0`). If a cutoff $r_c$ is active (`CutoffNonPeriodic` / `CutoffPeriodic`), pairwise GB terms with $r_{ij} \ge r_c$ are truncated (or shifted by $1/r_c$ in OpenMM cutoff GB expressions).
3. **ACE Nonpolar Surface-Area Energy (`sasaMethod='ACE'`, default)**:
   $$E_{\text{ACE}} = E_{\text{SA}} \cdot 4\pi \sum_{i=1}^{\text{NATOM}} \left(r_i + r_{\text{probe}}\right)^2 \left(\frac{r_i}{R_i}\right)^6$$
   with solvent probe radius $r_{\text{probe}} = 0.14\text{ nm}$ ($1.4\text{ \AA}$) and default surface tension $E_{\text{SA}} = 2.25936\text{ kJ}/(\text{mol}\cdot\text{nm}^2) = 0.0054\text{ kcal}/(\text{mol}\cdot\text{\AA}^2)$ (`5.4 cal/(mol·Å²)`) (`GBSAOBCForce` docs; `customgbforces.py`). Setting `sasaMethod=None` disables the nonpolar term; `sasaMethod='LCPO'` adds an `LCPOForce` instead.

---

## 4. Permissive-Licensed Rust Ecosystem Audit

`md-package` is licensed under **MIT** (`LICENSE`), requiring all runtime dependencies to carry permissive licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`) with zero GPL/LGPL/BUSL contamination and minimal C/C++ build/FFI baggage.

### 4.1 Side-by-Side Audit of Existing Rust Crates

| Crate | Latest Version | License | Pure Rust vs FFI | Amber `prmtop` / `rst7` / `.ncrst` Capability & Disqualifiers |
|---|---|---|---|---|
| **`chemfiles`** (`chemfiles-rs`) | `0.10.x` | BSD-3-Clause | **C++17 FFI** (`libchemfiles` + CMake + C `netcdf-c` / `hdf5`) | **Does NOT parse Amber `prmtop` at all** (`chemfiles.org` format table). Only reads `.nc` trajectories (without topology/force-field parameters) and carries heavy C++/CMake FFI build overhead. |
| **`bio_files`** (`David-OConnor/bio_files`) | `0.5.5` | **MIT** | Pure Rust | Has `bio_files::prmtop` and `bio_files::inpcrd`, designed for the author's `molchanica` viewer/engine. Simplifies nonbonded parameters into single-atom $(\sigma, \epsilon)$ structs rather than preserving raw `NONBONDED_PARM_INDEX` off-diagonal `ACOEF`/`BCOEF` matrices, `CMAP_*` grids, full `IFBOX=0..3` semantics, `NUMBER_EXCLUDED_ATOMS` dummy-0 invariants, and `.ncrst` restarts. |
| **`molframe-traj`** / **`molio`** | `0.7.0` / `0.1.x` | **MIT** | Pure Rust | Parses `%FLAG` `prmtop` sections into `AmberTopology`, primarily targeting visualization/trajectory inspection (`molframe`) rather than full OpenMM-parity Hamiltonian ingestion (`CMAP_*`, off-diagonal LJ tables, `SCEE`/`SCNB` edge cases, `SETTLE` water triangle detection, `rst7` velocity scaling). Young `0.x` API coupled to `molframe`'s data model. |
| **`oxiphysics_io`** | `0.1.2` | Apache-2.0 $\to$ **BUSL-1.1 warning** | Pure Rust | **License disqualifier**: upstream `oxiphysics` ecosystem (COOLJAPAN OU) has published transitional notices migrating future releases to non-open-source **Business Source License 1.1 (BUSL-1.1)**. Unsuitable dependency. |
| **`pdbtbx`** (`douweschulte/pdbtbx`) | `0.10.x` / `0.12.x` | **MIT** | Pure Rust | Actively maintained crystallography parser strictly for **PDB and mmCIF/PDBx** files. Zero support for Amber `prmtop`, `rst7`, or force-field parameters. |
| **`molly`** | `0.3.x` | **LGPL-3.0** | Pure Rust | **License disqualifier (LGPL-3.0)** and GROMACS `.xtc` trajectory reader only (no Amber support). |
| **`xdrfile`** | `0.3.x` | **LGPL** | **C FFI** (`libxdrfile`) | **License disqualifier (LGPL)** + C FFI; GROMACS `.xtc`/`.trr` trajectories only. |
| **`groan_rs`** | `0.10.x` | **MIT** | Pure Rust (optional C FFI) | GROMACS analysis library (`.gro`, `.ndx`, `.tpr` metadata, `.xtc`, `.trr`); no Amber `prmtop`/`rst7` parser. |
| **`rstm`** | `0.1.6` | Apache-2.0 | Pure Rust | Unrelated crate on `crates.io` (Rust Turing Machine framework, not molecular topology). |
| **`netcdf3`** (`julienbt/netcdf3`) | `0.6.1` | **MIT OR Apache-2.0** | **100% Pure Rust** (zero C deps) | Clean, zero-FFI pure-Rust reader/writer for **NetCDF-3 Classic (`CDF\x01`) and 64-bit Offset (`CDF\x02`)** — the exact binary container specification used by Amber `.ncrst` (`AMBERRESTART`) and `.nc` (`AMBER`) files! |
| **`netcdf`** / **`hdf5-metno`** | `0.11.x` / `0.10.x` | MIT OR Apache-2.0 | **C FFI** (`libnetcdf` / `libhdf5` + CMake) | Heavy C/CMake system library bindings required only for HDF5/NetCDF-4, which Amber `AMBERRESTART` `.ncrst` files **do not use**. |

### 4.2 Build-vs-Buy Architectural Recommendation for `md-package`

1. **Write the Amber `prmtop` + ASCII `inpcrd`/`rst7` parser in-house in pure Rust (~350–500 LOC, zero external dependencies)**:
   - Both formats have small, frozen, completely specified grammars (`%VERSION` / `%FLAG` / fixed-column Fortran `%FORMAT(nTw)` slicer + `6F12.7` coordinate/velocity/box slicer).
   - Owning the parser directly inside `md-package` guarantees **100% fidelity against upstream OpenMM `amber_file_parser.py` edge cases** that general structure crates miss:
     - Fixed-column slicing (`20a4` abutting atom names, `10I8` negative indices, `F12.7` `************` overflow detection).
     - Exact literal constants (`CHARGE / 18.2223`, `velocity * 2.0455 nm/ps`, `4.184 kJ/kcal`).
     - Dihedral negative `KP`/`LP` flags, per-torsion `SCEE_SCALE_FACTOR`/`SCNB_SCALE_FACTOR` (with `1.2`/`2.0` fallback), dummy `0` filtering in `EXCLUDED_ATOMS_LIST`, off-diagonal `ACOEF`/`BCOEF` detection, `CMAP_*` `[0, 2π)` grid shifting, 3-site water $\text{H–H}$ SHAKE bond $\to$ `SETTLE` extraction, and negative `GBn2` sulfur screening (`Ss = -0.703469`).
     - Clean early rejection of out-of-scope topologies (`CTITLE`/`CHARMM_*` CHAMBER flags, `IPOL > 0` polarizable topologies, `IFPERT > 0` perturbation topologies, non-zero 10–12 `HBOND_ACOEF`).
2. **Support Binary `.ncrst` (`AMBERRESTART`) Restarts without C/HDF5 FFI**:
   - Auto-detect binary NetCDF restarts by checking the first 4 bytes for `b"CDF\x01"` or `b"CDF\x02"`.
   - Use either the permissive pure-Rust **`netcdf3`** crate (`MIT OR Apache-2.0`, zero C/FFI dependencies) or a ~150-LOC in-house big-endian XDR NetCDF-3 header reader to validate `Conventions == "AMBERRESTART"` and read `coordinates`, `velocities * scale_factor`, `cell_lengths`, and `cell_angles`.
3. **Implement Implicit Solvent (`igb = 1, 2, 5, 7, 8`) as a Unified Parameterized GB+ACE Force**:
   - Rather than porting OpenMM's runtime `CustomGBForce` expression JIT in Stage 1, implement one native parameterized two-pass GB+ACE force supporting all five fixed Amber `igb` models (`HCT`, `OBC1`, `OBC2`, `GBn`, `GBn2`), the $21 \times 21$ `(d0, m0)` neck table, Debye-Hückel $\kappa$ screening (`0.73` ion-exclusion factor), and ACE nonpolar solvation.
