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
tree run. Routine history uses the 1M tree. Accuracy comparisons require independent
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

Use these selectors with the same runner and JSON format. In the examples below,
`N` is the Julia and FFTW thread count and `CPU_LIST` contains the pinned Linux
CPU IDs for the compute-node task. Set `BACKEND=cpu` or `BACKEND=cuda` and
allocate the reference resources described below. Use `N=1` for a GPU run.

```sh
RESULTS="$SCRATCH/spacecharge-benchmarks"
bench() {
    taskset -c "$CPU_LIST" julia --startup-file=no --threads="$N" --project=benchmark \
        benchmark/run.jl --fft-threads "$N" --backend "$BACKEND" "$@"
}
```

### Proposed version-history selections

Set `N=1` for both public Perlmutter profiles. Use `BACKEND=cpu` on one EPYC
7763 core or `BACKEND=cuda` on one A100 40 GB with one pinned host core.
Run the same physical case for each solver on both profiles and record
Float32 and Float64 as separate series on the same CPU/GPU comparison plots.

| Solver | Candidate particle count | Configuration |
| --- | --- | --- |
| IGF3D | 10M | Both field methods on a 64-cells-per-axis mesh |
| GaussianSC | 10M | Gaussian fit |
| BarnesHutSC | 1M | Depth 3, order 2 |
| DirectSC | 10k | Unsoftened pairwise sum |

These particle counts are provisional pending review of Perlmutter scaling
measurements. Once accepted, each public row will contain five raw end-to-end
timings. Compare the same case, settings,
hardware, affinity and precision across source commits.

```sh
bench --case gaussian-10m --configuration direct-64,potential-fd-64,fit --precision Float32,Float64 --measurement end_to_end --samples 5 --out "$RESULTS/history"
bench --case gaussian-1m --configuration depth3-order2 --precision Float32,Float64 --measurement end_to_end --samples 5 --out "$RESULTS/history"
bench --case gaussian-10k --configuration pairwise --precision Float32,Float64 --measurement end_to_end --samples 5 --out "$RESULTS/history"
```

### Cross-solver comparison

Run the four solvers on the same 10k source particles and evaluation points.
Keep backend, precision and thread layout fixed. This compares the cost of
evaluating different models on one input. Keep these records in the analysis
directory.

```sh
bench --case gaussian-10k --configuration potential-fd-64,depth3-order2,fit,pairwise --precision Float64 --out "$RESULTS/comparison"
```

### Scaling

Hold the other dimensions fixed for each question. These are optional analysis
runs. Change the particle count with a fixed IGF mesh, or change the mesh size
at 1M with a fixed field method:

```sh
bench --case gaussian-1k,gaussian-10k,gaussian-100k,gaussian-1m,gaussian-10m --configuration potential-fd-64 --precision Float64 --out "$RESULTS/scaling"
bench --case gaussian-1m --configuration potential-fd-32,potential-fd-64,potential-fd-128 --precision Float64 --out "$RESULTS/scaling"
```

For CPU thread scaling, choose `BACKEND=cpu` and repeat this command for each
of 1, 2, 4, 8, 16, 32 and 64 cores. Set `N` and the matching `CPU_LIST` before
each invocation. The other canonical configurations need no thread sweep.

```sh
bench --case gaussian-1m --configuration potential-fd-64 --precision Float64 --out "$RESULTS/scaling"
```

After the reference counts are accepted, submit only the fixed official
end-to-end history records to `bench-history` for
separate review and acceptance. Keep IGF diagnostics, cross-solver comparisons
and scaling results in private scratch.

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

## Perlmutter reference hardware

Public history uses exactly two resource profiles:

| Profile | Placement |
| --- | --- |
| CPU | One physical core of one AMD EPYC 7763 socket on a Perlmutter CPU node. |
| GPU | One NVIDIA A100 40 GB on a Perlmutter GPU node, with one visible GPU and one pinned physical host core. |

Both use one process, one Julia thread and one FFTW thread. Keep host affinity
fixed across versions. Use a CPU allocation with `-C cpu`, or a GPU allocation
with `-C 'gpu&hbm40g'` and one GPU. Start a compute-node task inside the
allocation and run the fixed history commands above in that task.
[ImpactX reference profiles](https://github.com/BLAST-ImpactX/impactx-benchmarks/blob/837d7dfd8365c027e3357a88031784a9b01568a0/machines/PERLMUTTER.md) · [Perlmutter architecture](https://docs.nersc.gov/systems/perlmutter/architecture/)

```sh
# CPU history
srun -N1 -n1 -c1 --hint=nomultithread --cpu-bind=cores --pty bash
# GPU history
srun -N1 -n1 -c1 --hint=nomultithread --cpu-bind=cores --gpus-per-task=1 --pty bash
```

Within the task, use `lscpu -p=CPU,CORE,SOCKET,NODE` and the allowed CPU list
to identify the allocated CPU ID for `CPU_LIST`. Keep the topology and binding
in the job log. Records include hardware, Julia/FFTW threads and the Linux
process's allowed CPU list when available.

The standard **private** threaded checks use 8 or 64 physical cores on one
CPU socket with matching Julia/FFTW thread counts. For example, if the allowed
first hardware threads on that socket are CPU IDs 0-63, use `N=8` with
`CPU_LIST=0-7`, or `N=64` with `CPU_LIST=0-63`. For optional thread scaling
select the same case and configuration throughout the 1/2/4/8/16/32/64 sweep.
[NERSC process binding](https://docs.nersc.gov/jobs/affinity/)

## Result file

The runner prints the output path. By default it writes to
`scratchspaces/spacecharge-benchmarks` under the first Julia depot. It writes a
fresh file after the selected matrix completes. Shared metadata includes the
full commit of the loaded SpaceCharge checkout, the last commit touching
`benchmark/`, working-tree state, CPU model and resources, Julia/FFTW threads, and loaded package versions. CUDA runs also
record the selected device, visible device count, memory and driver/runtime
versions. Keep an external suite alongside its records. The standard suite lives
under `benchmark/` so its changes are identified by the suite commit.

Each measurement contains `case` (name and source particle count), `solver`,
`configuration` (name and constructor settings together), `backend`, `precision`,
`measurement` and repeated `samples_ms`. Compute medians or
other summaries from the samples. Change only one dimension for a matched
comparison.

The previous TSV timing commands are retired. The existing
`benchmark/full_pipeline_profile.jl --help` documents the separate IGF profiler.
Physics accuracy and correctness checks live in `test/`.
