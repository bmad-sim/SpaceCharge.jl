# Benchmark runner

One invocation writes one JSON file containing the selected measurements on the
current machine. Each sample times the public particle `solve!` followed by the
three-output electric `field!` at the evaluation points defined by the case.

From the repository root, install the benchmark environment once:

```sh
julia --startup-file=no --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
```

Run all declared case/configuration pairs, or select a subset:

```sh
julia --startup-file=no --threads=1 --project=benchmark benchmark/run.jl --suite /path/to/suite.jl
julia --startup-file=no --threads=1 --project=benchmark benchmark/run.jl --suite /path/to/suite.jl --solver IGF3D --case CASE --configuration CONFIG --backend cuda --precision Float32 --samples 5 --out /path/to/results
```

The default is CPU, Float64 and five samples. The solver, case, configuration,
backend and precision selectors each accept comma-separated names. Use
`--backend cpu,cuda` to measure both in the same record. Unsupported names,
empty intersections and an explicitly requested unavailable CUDA device are
errors. `--help` lists all flags. When the project has adopted its standard
cases, `benchmark/suite.jl` will be the default. Until then, supply `--suite`.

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
and waits for CUDA completion before stopping the clock. A trial has a two-second
budget; if it ends early the runner collects the remaining samples in another
trial. Raw nanosecond timings are converted to milliseconds. FFT plans and work buffers can be
reused. Green spectra are rebuilt on every IGF solve. CPU FFTW uses one thread;
set Julia threads at startup. Run cases serially on an idle machine.

## Result file

The runner prints the output path. By default it writes to
`scratchspaces/spacecharge-benchmarks` under the first Julia depot. It writes a
fresh file after the selected matrix completes. Shared metadata includes the
full commit of the loaded SpaceCharge checkout, the last commit touching
`benchmark/`, working-tree state, CPU model
and resources, Julia/FFTW threads, and loaded package versions. CUDA runs also
record the selected device, visible device count, memory and driver/runtime
versions. Keep the external suite alongside private smoke records. Keep standard suite definitions
under `benchmark/` so their changes are identified by the suite commit.

Each measurement contains `case` (name and source particle count), `solver`,
`configuration` (name and constructor settings together), `backend`, `precision`,
`measurement` (`end_to_end`) and repeated `samples_ms`. Compute medians or
other summaries from the samples. Change only one dimension for a matched
comparison. Comparing physical models also requires appropriate accuracy evidence.

The previous TSV timing commands are retired. The existing
`benchmark/full_pipeline_profile.jl --help` documents the separate IGF profiler.
Physics accuracy and correctness checks live in `test/`.
