# Working on SpaceCharge.jl

Start with the [manual](docs/src/index.md) and [examples](examples/). The [module](src/SpaceCharge.jl) lists exports, [src/solvers/](src/solvers/) holds the four models, and [ext/](ext/) adds CUDA and SIMD specializations.

## Design

Use the names, units, and ownership rules in the [user interface guide](docs/src/interface.md) and [solver implementation guide](docs/src/implementing.md). Each solver owns the state prepared by `solve!`. Both `field!` overloads evaluate it into caller-owned vectors. Keep model-specific operations on the concrete solver.

Callers establish input preconditions at setup. Avoid repeating those checks or conversions in hot kernels. Preserve the solver's backend and element type, and use one working precision per kernel. Surface invalid options and broken invariants explicitly.

Keep changes small and direct. Add abstractions or guards only for demonstrated needs. Prefer a structural fix or deterministic check for recurring mistakes.

## Test policy

Extend an end-to-end physics workflow or the [public contract tests](test/public_interface.jl) to check observable behavior. Add a separate regression case only for an observed failure those workflows would miss. Exclude standalone unit tests and assertions on private state.

Use realistic distributions and [independent physical references](test/references.jl). Choose tolerances for the model and precision, with a relative allowance against the reference and a near-zero floor in the observable's units.

Run the package suite from the repository root.

```sh
julia --threads=2 --project=. -e 'using Pkg; Pkg.test()'
```

The [test runner](test/runtests.jl) exercises scalar CPU, CPU with SIMD loaded, and available CUDA in `Float32` and `Float64`, including both IGF3D methods (`:direct` and `:potential_fd`). Pass `test_args=["--require-cuda"]` to `Pkg.test` when GPU execution is required, and report any CUDA skip. [CI](.github/workflows/ci.yml) runs CPU tests on Ubuntu with Julia 1.10 and latest stable 1.x for pushes and PRs to `dev` or `main`.

## Benchmarking

For code review, benchmark only the affected solvers and configurations. Compare baseline and candidate end-to-end medians with matched inputs, settings, suite revision, hardware, software, threads, and affinity. Use stage timings to explain differences.

After [benchmark setup](benchmark/README.md), this command times one IGF3D configuration from the repository root.

```sh
julia --startup-file=no --threads=1 --project=benchmark benchmark/run.jl \
    --solver IGF3D --case gaussian-100k --configuration potential-fd-64
```

Keep scaling, cross-solver, threading, and stage diagnostics outside the checkout. Official history runs the [fixed suite](benchmark/history.jl) on Perlmutter using [one pinned EPYC 7763 core](benchmark/perlmutter/history-cpu.sbatch) or [one visible A100 40 GB with a pinned host core](benchmark/perlmutter/history-cuda.sbatch). Both profiles use one Julia and one FFTW thread. An official run may select just the affected configurations and precisions from the fixed suite. Keep the prescribed case and all five `end_to_end` samples for each selection. IGF3D rebuilds Green spectra each solve.

For official runs from clean checkouts, [submit the original grouped JSON](dashboard/README.md#submit-a-run) under `runs/` in a separate PR to `benchmarks`. Identify source and suite commits. Use `--label` for an optional annotation.

## Contribution

| Change | Review evidence |
| --- | --- |
| Algorithm or computational path | Applicable physics tests and matched baseline/candidate benchmarks, even when the API is unchanged. |
| Public interface | Tests for the changed contract. Include the algorithm evidence when the computational path also changes. |
| Documentation only | Verify links, symbols, and commands against the source. Numerical runs are unnecessary. |

Target `dev` for code and docs. Report revisions, commands, results, failures, and skipped checks. For numerical runs, include Julia version, devices, backends, and precisions. Link timing records and give medians with units. Ask before expanding scope. Report known regressions and leave accuracy or performance tradeoffs to the maintainer.
