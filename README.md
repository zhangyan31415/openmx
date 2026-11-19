# OpenMX CPU: Symmetry optimization

[简体中文](README.zh-CN.md) · English

This CPU version of [OpenMX](https://www.openmx-square.org/) adds symmetry-based block solvers, density-matrix optimizations and memory improvements. One executable contains both NSOC and SOC paths and uses ordinary OpenMX inputs and MPI launches.

The CPU implementation is on the `develop` branch.

[Installation](#1-get-and-build) · [NSOC → SOC](#3-nsoc-one-step-soc-and-hs-export) · [Tolerance and errors](cpu/docs/SYMMETRY_TOLERANCE.md)

## Measured speed and memory

On the **3,786-atom twisted MoTe₂** supercell with D₃ symmetry, the optimized
build reduced total wall time from **17.81 h to 1.24 h** (14.32× speedup) and
peak memory from **2,206 GiB to 218 GiB** (90.1% reduction).

![OpenMX benchmark: wall time in hours and peak memory in GiB versus atom count for seven material and symmetry series](cpu/docs/benchmarks/bigmem_20261119/scaling.svg)

The figure contains **50 matched comparisons** across five materials and seven
material, stacking, and symmetry combinations. Each pair used the same
structure, basis, and node with **128 MPI ranks × 1 thread, 150 Ry, and a
10⁻⁶ Ha SCF threshold**. Total wall time covers converged nonmagnetic NSOC
at Γ and one SOC step from each run’s own NSOC checkpoint. Peak memory is the
larger of the two stage peaks. Total-energy differences from original OpenMX
stay within **0.068 meV/atom** across all 50 pairs (median **0.8 µeV/atom**).

[Measurements by size and stage (CSV)](cpu/docs/benchmarks/bigmem_20261119/paired.csv) ·
[Benchmark setup and measurement definitions](cpu/docs/benchmarks/bigmem_20261119/README.md) ·
[Earlier 64-rank measurements](cpu/docs/benchmarks/regular256_20261110/README.md)

## Historical scaling across 25 materials

The earlier bigmem campaign covered **25 materials / 127 structures**, down to **3.89°**. The figure below shows the 122 structures passing its energy threshold (24 materials); five WTe₂ cases failed and remain in the data. It measures an **earlier specialized build**, with 128 MPI × 1 and an original-code reference on the same node per pair, separate from the 50-pair measurements above.

![Historical speedup versus atom count](cpu/docs/benchmarks/bigmem_historical_20261022/historical_speedup_scaling.svg)

Larger supercells generally show greater acceleration: MoTe₂ goes from **1.45× at 222 atoms to 3.97× at 1,302 atoms**, and GaTe reaches **4.56× at 1,736 atoms**. Historical memory logs used a different metric and are omitted here. [Data and reproduction](cpu/docs/benchmarks/bigmem_historical_20261022/README.md).

## Current CPU baseline

This branch builds on the validated **v6-clean** native SCF and memory baseline while preserving standard OpenMX integration cutoffs, SCF thresholds, and initial-density defaults. See [v6 baseline](cpu/docs/V6_BASELINE.md) · [Changes since the previous CPU branch](cpu/docs/CHANGES_V6.md).

## 1. Get and build

The tested build uses Linux, Intel oneAPI 2022.3 classic compilers, Intel MPI 2021.7.1 and MKL 2022.2.1. The supplied Python environment includes NumPy, SciPy, spglib and complex PETSc/SLEPc for targeted bands. The builder expects this oneAPI installation layout; see the [build guide (zh-CN)](cpu/docs/BUILD.zh-CN.md) for details.

Enabling `scf.Symmetry on` requires NumPy, SciPy and spglib in the Python environment. The MPI root process uses spglib during initialization to detect geometric symmetry; it is not called at every SCF iteration or linked into the OpenMX executable. Explicit `scf.Symmetry off` does not invoke these Python tools. The source builder itself still requires Python.

```bash
git clone --branch develop --single-branch \
  https://github.com/zhangyan31415/openmx.git openmx-cpu
cd openmx-cpu

conda env create -f cpu/environment.yml
conda activate openmx-cpu

# Set the actual oneAPI installation path; compile on a compute node.
OPENMX_ONEAPI=/path/to/oneapi
source "$OPENMX_ONEAPI/setvars.sh"
python cpu/build.py --profile unified \
  --oneapi-prefix "$OPENMX_ONEAPI" \
  --output "$(pwd)/build/cpu" --jobs 8 --execute
```

The output directory must not already exist. It will contain `openmx-cpu`, its companion `resources/`, logs and a build manifest. OpenMX and bundled ELPA are compiled from repository sources. Supply basis sets and pseudopotentials separately through the input's `DATA.PATH`.

## 2. Enable symmetry and run

Place the symmetry setting beside the other SCF controls, before long coordinate blocks. Start from your working material input and replace the control fields below; retain its complete species, basis, cell and coordinate blocks. For a fresh NSOC calculation:

```text
System.Name                    openmx
System.CurrrentDirectory        ./
DATA.PATH                      /path/to/DFT_DATA19
MD.Type                        Nomd
HS.fileout                     on
level.of.fileout                0
scf.SpinPolarization           off
scf.SpinOrbit.Coupling         off
scf.Symmetry                   on
scf.restart                    off
scf.EigenvalueSolver           Cluster
scf.eigen.lib                  elpa2
scf.Kgrid                      1 1 1
scf.Mixing.Type                rmm-diis
scf.Mixing.History             30
scf.Mixing.StartPulay           15
scf.energycutoff               150
scf.criterion                  1.0e-7
```

The optional `scf.Symmetry.Tolerance 1.0e-3` sets the maximum geometry matching tolerance in **Å**; the default with `on` is `5.0e-5`. The automatic scan includes the requested upper bound. If no usable subgroup is found, preparation stops before SCF and reports whether a larger-tolerance candidate was found, only the identity was validated, or mapping/group validation failed. Extra probes are diagnostic only and do not loosen the solve tolerance or change the geometry. [Tolerance settings and failure handling](cpu/docs/SYMMETRY_TOLERANCE.md).

Symmetry is off by default; `scf.Symmetry off` disables it explicitly. When enabled, the program detects and validates a supported subgroup, prepares its symmetry basis, and automatically enables the verified solver and memory optimizations compatible with the input, thread count and rank binding. No separate preparation command or user-written JSON is needed. At startup, rank zero writes a readable symmetry table to standard output and the front of `System.Name.out`: selected group, operation count, geometry residual and each rotation/translation. Residuals use scientific notation; rounding matrix noise affects display only. Invalid mappings or failed solver checks stop the run; raw spatial covariance defects are diagnostic when the general SOC solver explicitly projects H/S.

With the matching oneAPI runtime and Python environment available on the compute node, launch normally, for example **64 MPI ranks × 1 thread**:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mpirun -np 64 ./build/cpu/openmx-cpu input.dat -nt 1
```

Multi-node runs use the same executable with the site's MPI or scheduler settings for hosts, processes and binding. Keep the executable and adjacent `resources/` together when moving an installation, and retain the build-time Python environment.

## 3. NSOC, one-step SOC and H/S export

The tested workflow is **fixed geometry, nonmagnetic, Gamma point: converge NSOC, then run one SOC step from that run's own checkpoint**. Use `Cluster` or Gamma `Band`, with `scf.eigen.lib elpa1` or `elpa2`. Add `scf.Symmetry on` to both inputs. Keep geometry, basis, physical settings and MPI layout consistent, and use native C2N restart for SOC. See the [run guide (zh-CN)](cpu/docs/WORKFLOW.zh-CN.md) for input and restart requirements. One SOC step is not a self-consistent SOC calculation.

Request H/S files with the ordinary `HS.fileout on` setting. Supported symmetry paths export H/S consistent with the selected group projection. OpenMX orbitals are nonorthogonal; post-processing requires the matching S.

Use separate stage directories so the SOC output does not overwrite the NSOC result:

```text
case/
  nsoc/input.dat    # fresh NSOC; System.Name openmx
  soc/input.dat     # same material input, with the SOC controls below
```

Keep the same geometry, basis, physical settings and MPI/thread layout. In `case/soc/input.dat`, replace the corresponding NSOC controls with:

```text
System.Name                    openmx
System.CurrrentDirectory        ./
scf.SpinPolarization           NC
scf.SpinOrbit.Coupling         on
scf.Symmetry                   on
scf.restart                    c2n
scf.restart.filename           openmx
scf.maxIter                    1
```

Prepare these inputs first, with a **fresh SOC directory**. Use `System.CurrrentDirectory ./` so each stage writes inside its own directory (the spelling is the original OpenMX keyword). If your build is elsewhere, set `OPENMX_BIN` to its actual absolute path. From the repository root, using allocated compute cores:

```bash
OPENMX_BIN="$(pwd)/build/cpu/openmx-cpu"  # resolve before changing directory
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

(cd case/nsoc && mpirun -np 64 "$OPENMX_BIN" input.dat -nt 1 > stdout.log 2>&1)
```

After checking NSOC convergence and normal finish, continue in the same shell:

```bash
cp -a case/nsoc/openmx_rst case/soc/
(cd case/soc && mpirun -np 64 "$OPENMX_BIN" input.dat -nt 1 > stdout.log 2>&1)
```

Check `case/nsoc/stdout.log` for normal finish and actual convergence (`CPU_NSOC_SYM_FINAL ... converged=1`); reaching the iteration limit is not convergence. The SOC log must contain `<Restart> Found restart files`, exactly one SCF step and normal finish. Each directory retains its own `openmx.out`, `openmx.scfout` and `openmx_rst/`.

For fixed-geometry one-step SOC with `Cluster`, RMM-DIIS and one thread per MPI rank, `scf.Symmetry on` automatically selects compatible low-memory and streaming VNA paths for both specialized and general spinor solvers. This includes the horizontal-mirror groups `C3h`, `D3h`, `D2h` and `C2h`; no extra optimization switches are needed. The startup `.out` report shows **SOC memory policy**, **VNA streaming mode** and the selection reason.

The same report lists **Solver path**, **Geometry tolerance** and **Detected at**. Group selection, symmetry blocks and memory policy are prepared automatically; use the [run guide (zh-CN)](cpu/docs/WORKFLOW.zh-CN.md) for supported outputs and diagnostic overrides.

<details>
<summary>Common installation and restart problems</summary>

| Symptom | Action |
|---|---|
| A Python package is missing when symmetry is enabled | Make the build-time Python environment with NumPy/SciPy/spglib available on compute nodes. No moirekp installation is needed. |
| The program cannot find its preparation helper after moving an installation | Move the executable together with its adjacent `resources/`; keep the recorded Python environment accessible. |
| SOC cannot find a restart | Match `scf.restart.filename` to the NSOC `System.Name`, copy that run's `*_rst/` directory into the SOC directory, and keep the same MPI/thread layout. |
| The program finished but NSOC did not converge | Check the convergence marker and residuals; do not continue from an unconverged checkpoint. |
| A different solver path is selected | Read `Solver path` and `Path reason` at the front of `.out`; group/orientation, observables and advanced contracts affect eligibility. |
| Pulling new source did not change installed behavior | Rebuild into a new output directory: preparation resources are installed with the executable. Keep running installations unchanged. |

</details>

For band dispersion, keep the usual `Band.Nkpath` and `<Band.kpath` definitions and add:

```text
Band.dispersion       on
Band.Solver           Auto
Band.NumBands         20
Band.ReferenceEnergy  Fermi
```

This computes the 20 states nearest the reference at each k point using SLEPc, directly from native sparse H/S. `Fermi` is the default reference; a number specifies an absolute energy in **eV**. The normal `.Band` format and its **Hartree** energy units are retained. Zero or omitted `Band.NumBands` keeps the original full-spectrum path. Launch with the same `mpirun` command; no separate export, converter or moirekp installation is required. See the [band guide](cpu/docs/TARGETED_BANDS.md).

For **all bands**, set `Band.NumBands 0` and choose `Band.Solver EVR` or `Auto`.
`LAPACK`/`GVD`, `SLEPc` and `Legacy` are also selectable. GVD/EVR compute energies
without a full wavefunction matrix. An omitted method retains the earlier
count-dependent behavior; see the band guide for exact selection and limits.

## 4. Implementation and validation scope

- Supported groups include `C2/C3/C4/C6`, `D2/D3/D4/D6`, inversion `Ci`, mirror `Cs`, and joint rotation–mirror groups `C2h/C3h/D2h/D3h`. Horizontal mirrors are used in the symmetry basis and H/S projection, not only detected. See [symmetry inputs (zh-CN)](cpu/docs/INPUT_SYMMETRY.zh-CN.md).
- Symmetry projection symmetrizes the discretized operator and can change the SCF trajectory; check energy and force tolerances for new material families or force-sensitive workflows.
- The 50-pair performance dataset above records five materials and 150–3,786 atoms at its linked source snapshot. Native correctness checks use matching H/S, density and force comparisons separately from timing measurements.
- The shared SOC memory and mirror-group update passed 308 unit tests (one external H/S fixture skipped) and 11 SOC plus two fresh NSOC comparison pairs. Native cases cover HgI₂ D2/C2, a nine-atom MoTe₂ C3h motif and the legacy C3 path; [results and measured memory](cpu/docs/benchmarks/gsoc_mirror_20261120/README.md).

[Shared SOC memory and mirror groups](cpu/docs/GSOC_MIRROR_MEMORY.md) · [128-rank speed and memory benchmarks](cpu/docs/benchmarks/bigmem_20261119/README.md) · [Native switch validation (zh-CN)](cpu/docs/NATIVE_SYMMETRY_VALIDATION_20261106.md) · [Acceptance criteria (zh-CN)](cpu/docs/ACCEPTANCE.zh-CN.md)

## Source layout and credits

| Directory | Contents |
|---|---|
| `cpu/vendor/` | OpenMX and ELPA sources and licenses |
| `cpu/overrides/` | Optimized solvers and memory kernels |
| `cpu/geometry/` | Symmetry detection and representation construction |
| `cpu/tools/` | Workflow, comparison and benchmark tools |
| `cpu/tests/`, `cpu/docs/` | Tests and detailed documentation |

[CPU documentation](cpu/README.md). Original OpenMX and ELPA copyright notices and licenses are retained in the sources and `cpu/vendor/`; provenance is recorded in `cpu/vendor/ORIGINS.json`.

The GPU implementation comes from [dc1394/openmx4.0_gpu](https://github.com/dc1394/openmx4.0_gpu); please refer to that project.
