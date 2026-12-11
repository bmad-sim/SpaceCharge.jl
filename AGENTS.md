# Working on SpaceCharge.jl

Use the [README](README.md) and [examples](examples/) to choose and run a solver. The [solver guide](docs/solver-interface.md), [interface definitions](src/interface.jl), and [module exports](src/SpaceCharge.jl) define the public API. The [solver sources](src/solvers/) implement the models. The [package extensions](ext/) add CUDA and SIMD specializations. See the [test runner](test/runtests.jl), [benchmark guide](benchmark/README.md), and [dashboard guide](dashboard/README.md) for verification and run records.

`solve!` prepares the state owned by the solver. Both `field!` overloads evaluate it into caller-owned vectors. Callers establish input preconditions at setup.

## Skills

- [Design philosophy](.agents/skills/design-philosophy/SKILL.md) for code structure, precision, and backends.
- [Test audit](.agents/skills/test-audit/SKILL.md) for running and writing tests.
- [Benchmarking](.agents/skills/benchmark/SKILL.md) for diagnostics and Perlmutter history runs.
- [Contributing](.agents/skills/contribute/SKILL.md) for evidence, review summaries, and branches.
