# OpenMX CPU performance benchmark

[Direct-angle figure](scaling.svg) · [61 direct-angle pairs (CSV)](paired.csv) ·
[Full figure](scaling-all.svg) · [64 pairs including repeated cells (CSV)](paired-all.csv)

Each pair uses the same structure, PAO basis, pseudopotentials and compute
node. The original executable uses the vendored OpenMX 4.0 sources. The
optimized measurements span the source revisions recorded in the CSV.
The CPU builds use Intel oneAPI 2022.3, Intel MPI and MKL on single
128-core Xeon Gold 6448H nodes with 128 MPI ranks and one thread per rank.
The fixed-geometry calculations use PBE at Γ, a 150 Ry integration cutoff,
an SCF threshold of 10⁻⁶ Ha, mixing history 30 and StartPulay 15. Each arm
runs converged NSOC followed by one SOC step from its own NSOC checkpoint.

| Material and stacking | Symmetry | Direct-angle pairs | Atoms in direct-angle series | PAO basis |
|---|---|---:|---:|---|
| MoTe₂ AA | D₃ | 9 | 222–3,786 | Mo7.0-s3p2d1, Te7.0-s3p2d2 |
| BiTeI TeI/AA | C₃ | 6 | 222–2,382 | Bi8.0-s3p2d2, Te7.0-s3p2d2, I7.0-s3p2d2 |
| CdI₂ AA | C₃ | 10 | 222–2,814 | Cd7.0-s3p2d1, I7.0-s3p2d2 |
| HgI₂ AA | C₂ | 8 | 366–2,190 | Hg8.0-s3p2d2, I7.0-s3p2d2 |
| HgI₂ AA | D₂ | 8 | 366–2,190 | Hg8.0-s3p2d2, I7.0-s3p2d2 |
| ZnCl₂ AA | D₂ | 11 | 150–3,270 | Zn6.0S-s2p1d1, Cl7.0-s2p2d1 |
| ZnCl₂ AB | C₂ | 9 | 366–2,526 | Zn6.0S-s2p1d1, Cl7.0-s2p2d1 |

Total wall time sums both stages, including stage setup and checkpoint copy.
Peak memory is the larger of the two separate Slurm-step cgroup peaks.
The cgroup accounts for shared pages once and includes attributed file cache.
The CSV reports total time in hours, stage time in seconds, and memory in
GiB. Speedup divides original time by optimized time. Each point uses one
measurement per stage. The original-versus-optimized force difference is a
separate diagnostic from the performance measurement.

Diamonds mark the 3.48° and 2.88° BiTeI structures, whose published
relaxed coordinates were averaged over C₃ before use in both arms.
Their maximum displacements were 0.00172 Å and 0.00192 Å. The full
figure also includes same-angle repeats of BiTeI at 5.09° (3,048 atoms)
and ZnCl₂ AA and AB at 4.58° (3,756 atoms each). Rows with a retained
NSOC measurement identify its revision and step separately from SOC.

The 3,786-atom MoTe₂ speedup uses the same-node pair on bigmem002. A
candidate-only run on bigmem003 measured 1.23 h and 218.2 GiB across
the two stages. The earlier [50-pair baseline](../bigmem_20261119/README.md)
records the original campaign.

## C₃ SOC time-reversal reuse

Set `OPENMX_CPU_C3_SOC_TR=1` for the SOC stage to opt in. The supported
route uses one-step C2N SOC with a validated specialized C₃ basis and
native time-reversal check. For nonmagnetic Γ-point runs, it solves
one sector of a time-reversed pair and reconstructs the partner
coefficients. The third sector is solved in full.

In same-binary BiTeI comparisons at 222 and 3,048 atoms on bigmem001,
both arms used the same converged NSOC checkpoint. The 222-atom
sampled band energies agreed at all seven path samples. The 3,048-atom
case had identical exported H/S, a maximum density-matrix element
difference of 1.95×10⁻¹³, and a maximum force-vector difference of
5.14×10⁻⁸ meV/Å. Its SOC executable wall time went from 35.51 to
24.76 min and its cgroup peak from 339.65 to 295.38 GiB.
