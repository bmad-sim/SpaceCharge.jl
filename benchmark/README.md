# Benchmark runner

One invocation writes one JSON file containing the selected measurements on the
current machine. By default each sample times the public particle `solve!` followed by the
three-output electric `field!` at the evaluation points defined by the case.

From the repository root, install the benchmark environment once:

```sh
julia --startup-file=no --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
```

Run the standard suite with no selectors, or select a subset:

```sh
julia --startup-file=no --threads=1 --project=benchmark benchmark/run.jl
julia --startup-file=no --threads=1 --project=benchmark benchmark/run.jl --case gaussian-1k --backend cpu,cuda --precision Float32,Float64 --samples 3
julia --startup-file=no --threads=1 --project=benchmark benchmark/run.jl --solver IGF3D --case gaussian-100k --configuration potential-fd-64 --measurement igf3d.deposit,igf3d.grid_solve,igf3d.interpolate
```

The default is CPU, Float64, five samples and `end_to_end`. The solver, case,
configuration, backend, precision and measurement selectors accept comma-separated
names. The runner loads SIMD.jl so GaussianSC, BarnesHutSC and DirectSC use
the package's SIMD methods for dense CPU vectors. Records include the SIMD.jl
version. Unsupported names, empty selections and an explicitly requested unavailable
CUDA device are errors. Use `--suite FILE` for a custom suite or `--help` for all flags.

## Standard Gaussian suite

The cases draw independent zero-mean Gaussian x, y and z coordinates with
1 mm RMS width on each lab-frame axis. They use gamma 10, total charge +1 nC
distributed equally, and evaluate E at the source particles. Each particle count
starts a CPU `MersenneTwister(42)` and draws Float64 coordinates in x/y/z order.
Float32 runs round that same realization. Each backend receives the same host
data. The representative 100k-particle, 64³ IGF case follows the previous suite.

| Solver | Named configurations | Particle counts |
| --- | --- | --- |
| IGF3D | `direct-64`, `potential-fd-64` | 1k, 10k, 100k, 1M, 10M |
| IGF3D | `direct-32`, `potential-fd-32`, `direct-128`, `potential-fd-128` | 1M |
| BarnesHutSC | `depth3-order2` | 1k, 10k, 100k, 1M, 10M |
| BarnesHutSC | `depth2-order2`, `depth3-order0` | 100k |
| GaussianSC | `fit` | 1k, 10k, 100k, 1M, 10M |
| DirectSC | `pairwise` | 1k, 10k |

The cases are `gaussian-1k`, `gaussian-10k`, `gaussian-100k`, `gaussian-1m`
and `gaussian-10m`. All four solvers overlap at 1k and 10k. DirectSC uses zero
softening and stops at 10k because evaluating N sources at N particles takes
quadratic work. The other three solvers overlap through 10M.

IGF varies particle count on a fixed 64-cells-per-axis mesh. At 1M, both field
methods also vary mesh resolution at fixed particle count, with fitted bounds
in free space and Green caching disabled. Barnes–Hut varies either depth or
multipole order at 100k, holding `max_roots=64` and `softening_fraction=0.5`
fixed. GaussianSC uses its public fit. The optional 10M point extends particle
scaling for IGF, Barnes–Hut and GaussianSC. Use the A100 for a bounded 10M
tree run. Accuracy comparisons require independent
evidence.

### Optional IGF measurements

Each diagnostic gets its own solver and an untimed particle solve to prepare
geometry, charge and field. The runner then warms and samples the selected
operation using the same timing and device-completion rules as `end_to_end`.

| Measurement | Timed public operation |
| --- | --- |
| `igf3d.deposit` | `deposit!` clears and refills the charge grid on established geometry. |
| `igf3d.grid_solve` | `solve!(mesh, gamma)` on a deposited grid. This includes uncached Green-spectrum construction and the FFT solve for the selected field method. |
| `igf3d.interpolate` | `field!` writes E at the prescribed points from a prepared mesh. |

End-to-end timing includes bounds fitting. Diagnostics are independent trials.
When selecting several solvers and measurements, IGF diagnostics apply only to
IGF configurations.

## Reproducible selections

Run the examples from the repository root. Each uses `benchmark/run.jl` and the
same grouped JSON format.

### Fixed version-history suite

| Solver | Particles | Configuration |
| --- | ---: | --- |
| IGF3D | 10M | `direct-64` and `potential-fd-64` on a 64³ mesh |
| GaussianSC | 10M | `fit` |
| BarnesHutSC | 100k | `depth3-order2` |
| DirectSC | 10k | `pairwise` |

This CPU command runs the five pairs with both precisions. One invocation writes
one grouped JSON file with ten end-to-end measurements and five raw timings per
measurement.

```sh
julia --startup-file=no --threads=1 --project=benchmark benchmark/run.jl \
    --suite benchmark/history.jl --backend cpu --fft-threads 1 \
    --precision Float32,Float64 --measurement end_to_end --samples 5
```

For official history, use the [Perlmutter batch jobs](#perlmutter-batch-jobs).
Submit only complete records from the two reference profiles to `bench-history`
for separate review. Compare matching workloads, device, affinity and precision
across commits. Plot both precisions as separate series on the same chart.

### Cross-solver comparison

To compare all four solvers on the same 10k source particles and evaluation
points, hold backend, precision and threads fixed.

```sh
julia --startup-file=no --threads=1 --project=benchmark benchmark/run.jl \
    --case gaussian-10k --configuration potential-fd-64,depth3-order2,fit,pairwise \
    --backend cpu --fft-threads 1 --precision Float64
```

### Scaling

For a private particle-count sweep, hold the mesh and field method fixed. For a
mesh sweep, hold the particle count and field method fixed.

```sh
julia --startup-file=no --threads=1 --project=benchmark benchmark/run.jl \
    --case gaussian-1k,gaussian-10k,gaussian-100k,gaussian-1m,gaussian-10m \
    --configuration potential-fd-64 --backend cpu --fft-threads 1 --precision Float64

julia --startup-file=no --threads=1 --project=benchmark benchmark/run.jl \
    --case gaussian-1m --configuration potential-fd-32,potential-fd-64,potential-fd-128 \
    --backend cpu --fft-threads 1 --precision Float64
```

For a private thread comparison, allocate 8 or 64 physical cores on one socket.
Choose one allowed Linux CPU ID per physical core using `lscpu -p=CPU,CORE,SOCKET,NODE`
and the task's `Cpus_allowed_list`. For example, if CPUs 0–7 give eight such cores:

```sh
taskset -c 0-7 julia --startup-file=no --threads=8 --project=benchmark benchmark/run.jl \
    --case gaussian-1m --configuration potential-fd-64 --backend cpu --fft-threads 8 --precision Float64
```

For the optional 1/2/4/8/16/32/64 thread sweep, change the affinity list and
both thread counts together. Keep IGF stages, cross-solver comparisons and
scaling results private. [NERSC process binding](https://docs.nersc.gov/jobs/affinity/)

In earlier scalar-path diagnostics, GaussianSC CPU field evaluation failed during
compilation at 8 and 64 Julia/FFTW threads on Perlmutter with Julia 1.11.7
and FFTW.jl 1.10.0. The single-thread CPU job completed.

## Suite definitions

A suite is a trusted Julia file whose last expression returns a named tuple
with two fields. It may include other Julia files relative to its location.

* `cases` maps a case name to a function of the precision type `T`. It generates
  deterministic host data and returns `(; sources=(x, y, z, charge), points=(xp, yp, zp), gamma)`.
  The vectors have element type `T`. A case defines beam geometry, particle count
  and evaluation points. It can reuse the source coordinates as evaluation points.
* `configurations` contains named tuples `(; solver, name, settings, cases)`.
  The solver is its public Julia constructor. Settings are a named tuple of its
  actual constructor keywords, excluding the runner-supplied `T` and `backend`.
  `cases` lists the physical case names for which this configuration is declared.
  Use `(;)` for a solver with no numerical settings. Every IGF3D configuration
  explicitly sets `cache_green=false`.

The runner generates a physical case once per precision and shares its inputs
across selected solvers. It places arrays, constructs solvers and preallocates
outputs before timing. Five explicit warmup calls precede BenchmarkTools sampling. BenchmarkTools also
discards its trial warmup. Each sample performs one complete operation (`evals=1`)
and waits for CUDA completion before stopping the clock. Each trial has a
two-second budget. Further trials fill the requested sample count. The runner
converts raw nanoseconds to milliseconds. FFT plans and work buffers can be
reused. The IGF solver rebuilds Green spectra during each solve.

## Perlmutter batch jobs

| Script | Reference allocation |
| --- | --- |
| [history-cpu.sbatch](perlmutter/history-cpu.sbatch) | One pinned physical core on an AMD EPYC 7763 CPU node, with SIMD enabled by the runner. |
| [history-cuda.sbatch](perlmutter/history-cuda.sbatch) | One A100 40 GB on a GPU node, with one visible GPU and one pinned host core. |

Prepare the benchmark environment once on a login node, from a checkout visible
to the compute nodes. The validated jobs used Julia 1.11.7, CUDA.jl 5.9.6 and
the site GPU toolkit 13.2. For a fresh checkout, install the packages into a
shared depot and keep the same benchmark manifest and depot for both jobs.

```sh
module load julia/1.11.7 cudatoolkit/13.2
export JULIA_DEPOT_PATH="$SCRATCH/spacecharge-julia-depot:${JULIA_DEPOT_PATH:-}"
julia --startup-file=no --project=benchmark -e \
    'using Pkg; Pkg.instantiate(; allow_autoprecomp=false); Pkg.pin(Pkg.PackageSpec(name="CUDA", version="5.9.6")); Pkg.precompile()'
```

Submit from the repository root in the same shell. Set `CPU_ACCOUNT` and
`GPU_ACCOUNT` to the corresponding accounts for your NERSC allocation. Slurm
writes the job logs to scratch. The optional `--label` after the script name
is passed to the runner.

```sh
sbatch -A "$CPU_ACCOUNT" -o "$SCRATCH/spacecharge-%j.log" benchmark/perlmutter/history-cpu.sbatch --label "v1.4.0"
sbatch -A "$GPU_ACCOUNT" -o "$SCRATCH/spacecharge-%j.log" benchmark/perlmutter/history-cuda.sbatch --label "v1.4.0"
```

Each script requests 15 minutes of debug time and runs one process with one
Julia thread and one FFTW thread. It writes one JSON file under
`$SCRATCH/spacecharge-benchmarks/$SLURM_JOB_ID/`. Use an existing runner flag
after the script name to narrow a run. For example, this private check selects
the two IGF methods in both precisions:

```sh
sbatch -A "$GPU_ACCOUNT" -o "$SCRATCH/spacecharge-%j.log" benchmark/perlmutter/history-cuda.sbatch --solver IGF3D
```

[ImpactX reference profiles](https://github.com/BLAST-ImpactX/impactx-benchmarks/blob/837d7dfd8365c027e3357a88031784a9b01568a0/machines/PERLMUTTER.md) · [NERSC job resources and accounts](https://docs.nersc.gov/systems/perlmutter/running-jobs/)

## Result file

The runner prints the output path. By default it writes to
`scratchspaces/spacecharge-benchmarks` under the first Julia depot. It writes a
fresh file after the selected matrix completes. Shared metadata includes the
full commit of the loaded SpaceCharge checkout, the last commit touching
`benchmark/`, working-tree state, CPU model and resources, Julia/FFTW threads, and loaded package versions. CUDA runs also
record the selected device, visible device count, memory and driver/runtime
versions. Keep an external suite alongside its records. The standard suite lives
under `benchmark/` so its changes are identified by the suite commit.

Use `--label "v1.4.0"` or `--label "PR #31"` to add a human-readable
top-level `label` string to a run. Omitting the option leaves the field absent.
Schema version 1 uses the source and suite commits to identify the revision.

Each measurement contains `case` (name and source particle count), `solver`,
`configuration` (name and constructor settings together), `backend`, `precision`,
`measurement` and repeated `samples_ms`. Compute medians or
other summaries from the samples. Change only one dimension for a matched
comparison.

The previous TSV timing commands are retired. The existing
`benchmark/full_pipeline_profile.jl --help` documents the separate IGF profiler.
Physics accuracy and correctness checks live in `test/`.
