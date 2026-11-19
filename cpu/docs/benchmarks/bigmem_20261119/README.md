# CPU performance benchmark · November 2026

[Scaling figure](scaling.svg) · [Paired measurements (CSV)](paired.csv)

The 50 comparisons pair original OpenMX 4.0 with the optimized CPU build
from [the same source snapshot](https://github.com/zhangyan31415/openmx/tree/81cf3fa3b116d1e3f7a8b7631308a84a48a703ef).
The original build uses the vendored OpenMX sources. The optimized build
uses the unified CPU profile with the symmetry group shown in the figure.
Each pair uses the same structure, PAO basis, pseudopotentials, and compute
node. All runs use one 128-core Intel Xeon Gold 6448H node with 128 MPI ranks
and one thread per rank, Intel MPI 2021.7.1, and MKL 2022.2.1.

| Material and stacking | Symmetry | Pairs | Atoms | Cell height (Å) | OpenMX basis |
|---|---|---:|---:|---:|---|
| MoTe₂ AA | D₃ | 9 | 222–3,786 | 27.0 | Mo7.0-s3p2d1, Te7.0-s3p2d2 |
| BiTeI TeI/AA | C₃ | 4 | 222–762 | 30.0 | Bi8.0-s3p2d2, Te7.0-s3p2d2, I7.0-s3p2d2 |
| CdI₂ AA | C₃ | 8 | 222–1,986 | 30.0 | Cd7.0-s3p2d1, I7.0-s3p2d2 |
| HgI₂ AA | C₂ | 6 | 366–1,878 | 30.0 | Hg8.0-s3p2d2, I7.0-s3p2d2 |
| ZnCl₂ AB | C₂ | 8 | 366–2,526 | 22.75934 | Zn6.0S-s2p1d1, Cl7.0-s2p2d1 |
| HgI₂ AA | D₂ | 6 | 366–1,878 | 30.0 | Hg8.0-s3p2d2, I7.0-s3p2d2 |
| ZnCl₂ AA | D₂ | 9 | 150–1,878 | 22.75934 | Zn6.0S-s2p1d1, Cl7.0-s2p2d1 |

The calculations use fixed, previously relaxed bilayer structures,
PBE at Γ, a 150 Ry real-space integration cutoff, a 10⁻⁶ Ha SCF
threshold, mixing history 30, and StartPulay 15. Each workflow converges
nonmagnetic NSOC and then runs one SOC step from its own checkpoint.
HgI₂ C₂ uses a subgroup of the AA geometry’s D₂ symmetry. Some HgI₂ C₂
and D₂ pairs share the original measurement when the physical input and
node agree. Larger BiTeI geometries that failed the requested C₃ check
are outside the plotted series.

Total wall time sums NSOC and SOC, including stage setup and checkpoint
copy. Speedup divides original time by optimized time. Peak memory is
the larger of the separate Slurm-stage cgroup peaks, including shared
pages charged once and file cache. The memory reduction factor divides
the original peak by the optimized peak. The figure shows the percentage
reduction, calculated as 100 × (1 − optimized peak / original peak).
The CSV gives total time in hours, stage times in seconds, and memory in
GiB. `scalar_AO` counts localized orbitals before spin doubling.

The figure uses independent log scales for each panel. Lines connect
measured sizes, and labels mark each series’ largest measured size.
Each configuration has one measurement. The optimized profile includes
solver and memory changes, and total-time speedup includes any change in
NSOC iteration count (on the 3,786-atom MoTe₂ pair, both builds
converged in 50 NSOC iterations). Across all 50 pairs, NSOC and one-step
SOC total energies agree with original OpenMX within 0.068 meV/atom
(median 0.8 µeV/atom).
