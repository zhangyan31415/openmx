# Shared SOC memory paths and horizontal mirrors

## What changed

The native symmetry input now supports complete `C2h`, `D2h` and `D3h`
subgroups alongside the existing `C3h` implementation. Auto selects the largest
supported closed operation set; User mode can still request a smaller subgroup.
All selected operations participate in the scalar/spinor bases and real-space
H/S projection and export.

| Group | Spatial operations | Maximum SOC sectors | Maximum independent solves |
|---|---:|---|---:|
| `Cs` | 2 | 2 complex | 1 |
| `C2h` | 4 | 4 complex | 2 |
| `C3h` | 6 | 6 complex | 3 |
| `D2h` | 8 | 4 real | 2 |
| `D3h` | 12 | 6 real | 3 |

Empty sectors are removed with partner indices remapped. Sector dimensions
come from the actual atomic orbits and PAO shells, not equal-size assumptions.
Scalar NSOC uses real isotypic blocks; their sizes likewise depend on the basis.

The orbital representation uses the physical spatial rotation/reflection `R`;
the spin representation uses the axial rotation `det(R) R`. A spinor mirror
squares to `-I`, so its eigenvalues are `+i` and `-i`. Joint rotation/mirror
labels distinguish time-reversed sectors, including the real rotation phase
`-1` in D3h. For D2h/D3h, the antiunitary `C2_perp T` preserves each joint
sector and squares to `+I`, allowing real reduced H **and** S. The partner
states and their occupations remain part of the full spinor space.

## Common memory policy

Memory eligibility now checks the effective compact-coefficient provider,
shared orbital grids, owner BLAS-3 DM/EDM and the physical workflow, instead of
whitelisting C3/D3 group names. Both the specialized and GSOC providers use:

- exact compact geometry/overlap indices;
- retirement of unused mixing history after its final native reader;
- orbital-grid suspension during the solve and exact rebuilding before the
  next density-grid reader;
- early native energy-weighted density construction, followed by any requested
  density audit and provider-specific coefficient release;
- allocator/MKL scratch reclamation at independent GSOC sector boundaries;
- pairwise streaming of VNA force derivatives, with raw projector values
  restored when needed and shared-window ownership retained through cleanup.

The automatic scope is fixed geometry, nonmagnetic Gamma, Cluster, RMM-DIIS
with `StartPulay >= 4`, C2N one-step SOC, uncontracted PAOs, fixed electronic
temperature, one thread per MPI rank, and compatible outputs. Ordinary H/S
export and restart writing are retained. Extra state/response outputs and
multithreaded configurations keep their existing layouts. The original
specialized C3/D3 numerical profile is unchanged.

For diagnostic A/B runs on an eligible input:

```bash
# Disable the shared SOC memory policy.
OPENMX_CPU_SOC_MEMORY=0 mpirun -np N /path/to/openmx-cpu input.dat -nt 1

# Enable lifetimes/indices/reclamation, without streaming VNA forces.
OPENMX_CPU_SOC_MEMORY=1 OPENMX_CPU_VNA_FORCE_STREAM=0 \
  mpirun -np N /path/to/openmx-cpu input.dat -nt 1

# Ordinary automatic policy: memory optimization and streaming mode 2.
mpirun -np N /path/to/openmx-cpu input.dat -nt 1
```

Use separate directories and the same converged NSOC checkpoint, basis,
physical input and MPI layout for such one-step SOC implementation comparisons.
`CPU_SOC_MEMORY_PROVIDER`, `CPU_SOC_GRID_REBUILD` and
`CPU_VNA_FORCE_STREAM` in the native log establish which work actually ran;
the startup policy alone is not a memory measurement.

Specialized layout selectors such as `LOCAL_HS/LOCAL_OLP`, `OWNER_SPARSE`,
`FORCE_DM_SHARED` and C3-specific band redistribution are not copied into
GSOC. They describe separate storage/communication contracts, not the common
lifetime/VNA policy above.

## Small-sector MPI layout

The current GSOC ELPA/BLACS backend requires nonempty local rows and columns
on every rank of each sector. A more complete mirror reduction can make a
small system's smallest sector too small for a previously used MPI grid.
The error identifies the sector, dimension, BLACS grid and local row/column
counts. Reduce MPI ranks; the solver does not discard states or silently
replace the requested group.

## Verification

Implementation snapshot: `619b24ebcc2b0f6fe9296cad0eb0c3698c601284`, built on
`56e6c46f` (existing C3h plus native convergence classification). This includes
the shared-VNA allocation admission for GSOC with ordinary full ghost H/S
storage; the separate `LOCAL_HS` optimization is not required.

The complete CPU test suite ran 309 tests: 308 passed and one external saved-H/S
fixture was skipped. Tests cover full nonidentity-S generalized spectra,
polar/axial representation conventions, time reversal, signed EDM weights,
zero-sector removal, rotated/translated geometries, wrong-mirror rejection,
closed operation sets, ordinary inputs, exports and compact-provider ownership.
The layout guard has compiled positive/negative tests for singleton sectors.

Independent checks additionally covered 10 canonical/rotated-and-shifted
s-orbital fixtures and 36 special-position orbital fixtures, including native
GSOC schema acceptance. These are synthetic algebra/integration tests.

The native regression set passed 11 same-input SOC pairs and two fresh NSOC
pairs, with 20 completed runs including references. It covers HgI₂ D2/C2,
full six-operation C3h on a nine-atom MoTe₂ motif, and the legacy C3 path with
both disabled and automatic memory policy. All numerical and native activation
checks passed. Enabling lifetimes plus VNA streaming reduced the candidate's
SOC cgroup peaks by 31.0%, 32.1% and 25.5% in the D2, C2 and C3h controls,
respectively (one measurement per configuration). See the
[native validation report](benchmarks/gsoc_mirror_20261120/README.md) and
[machine-readable results](benchmarks/gsoc_mirror_20261120/validation.json).

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m unittest discover -s cpu/tests -p 'test_*.py' -v
```

[Input settings](INPUT_SYMMETRY.zh-CN.md) ·
[NSOC/SOC workflow](WORKFLOW.zh-CN.md)
