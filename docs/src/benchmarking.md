# Benchmarks

## Comparing solvers and revisions

By default, each timing includes one call to `solve!` to prepare the field and one call to `field!` to evaluate the electric field at the particles. The benchmark runner saves five timings per configuration in a JSON file.

To compare revisions, use the median time for the same inputs, solver settings, precision, hardware, software, thread counts and CPU affinity. The runner guide in `benchmark/README.md` in the SpaceCharge.jl source tree explains how to select a solver, vary the particle count and run a comparison locally.

## Benchmark history

Compare measured CPU and GPU runtimes across revisions on the [SpaceCharge.jl benchmark dashboard](https://bmad-sim.github.io/SpaceCharge.jl/benchmarks/).

The dashboard uses a fixed set of workloads on reference hardware. To contribute a measurement, follow the **Fixed version-history suite** instructions in `benchmark/README.md` and **Submit a run** in `dashboard/README.md`.
