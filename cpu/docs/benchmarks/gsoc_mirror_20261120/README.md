# GSOC memory and mirror regression · November 2026

**PASS:** 11 same-input SOC comparison pairs and two fresh NSOC comparison
pairs, with 20 completed runs including references. The candidate is
`619b24ebcc2b0f6fe9296cad0eb0c3698c601284`; baseline `56e6c46f` already
includes C3h. [Machine-readable results](validation.json).

## Cases and settings

- HgI₂ AA, 10.39°, 366 atoms: published qk/MLFF/cell-fix structure,
  Hg8.0-s3p2d2 and I7.0-s3p2d2; 6,954 scalar AOs and 3,904 electrons.
  D2 uses ordinary native Auto selection; C2 requests the explicit subgroup.
- MoTe₂: a periodic, untwisted nine-atom trilayer motif with C3h (all six
  operations), plus a separate legacy C3 check. Mo7.0-s3p2d1 and
  Te7.0-s3p2d2; 156 scalar AOs and 138 electrons. This is a native smoke
  test, not a production twisted trilayer calculation.

All use PBE, fixed geometry, Gamma/Cluster/ELPA2, 150 Ry, 300 K,
criterion 1e-6 Ha, History30 and StartPulay15. Node: test001, Xeon Gold
6430; moirekp Python 3.11.15, oneAPI 2022.3 / Intel MPI 2021.7.1
(shared-memory transport). HgI₂ uses 16 MPI × 1 thread, the motif 8 × 1.
Each SOC pair uses byte-identical checkpoint copies. C2 shares the D2
scalar seed and legacy C3 shares the C3h seed; these are SOC implementation
comparisons. Fresh NSOC is separately compared with the reference.

## Observed SOC peak memory

The three controls isolate disabled memory policy, enabled lifetimes
without VNA streaming, and enabled lifetimes with VNA streaming mode 2.
They use the same candidate binary, input, seed, rank layout and memory
probe setting. Each configuration has one measurement.

| Case | Memory off (GiB) | Lifetimes only (GiB) | With streaming (GiB) | Reduction |
|---|---:|---:|---:|---:|
| HgI₂ · D2 | 28.665 | 23.472 | 19.769 | 31.0% |
| HgI₂ · C2 | 29.368 | 23.607 | 19.926 | 32.1% |
| MoTe₂ motif · C3h | 1.574 | 1.490 | 1.172 | 25.5% |

The metric is the kernel peak of a dedicated cgroup, including file cache
and shared pages counted once—not a sum of MPI RSS. These are single-pair
regression observations; no speedup or large-system extrapolation is made.
Native logs confirm provider selection, exactly-once history/coefficient
retirement, grid rebuilding after EDM and actual mode-2 VNA contraction.
GSOC keeps LOCAL_HS/LOCAL_OLP disabled.

## Numerical agreement

Across all 13 comparison pairs, the largest differences were:

| Quantity | Maximum observed difference |
|---|---:|
| Total energy (Ha) | 4.366e-11 |
| Periodic H blocks (Ha) | 1.583e-12 |
| Overlap S | 4.441e-16 |
| Exported DM/iDM | 3.457e-13 |
| Force vector (meV/Å) | 5.142e-08 |

All pass the repository's strict implementation-equivalence gates
(1e-8 Ha energy, 1e-10 H/S/DM and 1e-3 meV/Å force), without using
the looser raw-versus-projected physical-comparison thresholds.
Electron-trace error is at most 3.593e-11.
Eight native eigenpairs are sampled per generic SOC solve; the maximum
relative solved-operator residual is 3.518e-14,
and S-orthogonality error 4.675e-14.
The tiny C3h audit also checks all DM/EDM components and both Tr(DS)
and signed Tr(EDMS), with trace-identity error ≤ 7.958e-13.

Fresh NSOC retained 34/34 steps for HgI₂ and 30/30 for the motif.
Legacy C3 passed both memory-off and ordinary automatic memory-on/stream-2
old/new comparisons, including actual provider and streaming activation.

New C2h/D2h/D3h group algebra is additionally covered by nonidentity-S
full-spectrum, special-orbit and native-schema tests; see
[implementation and unit verification](../../GSOC_MIRROR_MEMORY.md).

## Reproduction and retained attempts

Use the commands and eligibility settings in the linked implementation
guide; compare matching nonorthogonal H/S with `cpu/tools/acceptance.py`.
The C3h tiny DM/EDM audit uses the ordinary helper-generated profile through
the environment-only diagnostic entry; HgI₂ uses the ordinary native input entry.
The candidate binary SHA256, source-structure paths, rank pinning, input
hashes and run directories are recorded in validation.json.
Python environment: `/data/home/zy/mambaforge/envs/moirekp`.
The retained native archive is:
`/data/work/zy/software/2.mp_openmx/results/gsoc_mirror_memory_20261120_0450/native`.
It contains `harness/` and `jobs/` (commands), `provenance/INPUTS.json`,
`build_baseline/` and `build_candidate_v2/` (binaries/manifests), and
`validation/NATIVE_REPORT.json`, `NATIVE_RUNS.csv` and per-run native logs.

Original attempts are retained separately: the stock writer's absolute-argv
failure, a manual-profile trial cleared by explicit Symmetry off, and the
pre-fix VNA allocation rejection. None contributes to the accepted results.
Earlier pre-fix candidate runs are also excluded. The 50-pair performance
figure elsewhere remains tied to its original source snapshot.
