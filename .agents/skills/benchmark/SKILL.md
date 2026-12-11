---
name: benchmark
description: Run SpaceCharge.jl diagnostic or Perlmutter history benchmarks, compare timings, and prepare benchmark records.
---

# Benchmarking

Use the [benchmark guide](../../../benchmark/README.md) for environment preparation and full run parameters. Run all commands from the repository root. Without selectors, the runner uses the [standard suite](../../../benchmark/suite.jl). The [fixed history suite](../../../benchmark/history.jl) measures a commit or release.

## Running benchmarks

Use direct Julia commands through the [benchmark runner](../../../benchmark/run.jl) for targeted private diagnostics, such as IGF3D stage timings.

```sh
julia --startup-file=no --threads=1 --project=benchmark benchmark/run.jl \
    --solver IGF3D --case gaussian-100k --configuration potential-fd-64 \
    --measurement igf3d.deposit,igf3d.grid_solve,igf3d.interpolate
```

Submit official Perlmutter history runs with the stock [CPU batch script](../../../benchmark/perlmutter/history-cpu.sbatch) and [GPU batch script](../../../benchmark/perlmutter/history-cuda.sbatch).

```sh
sbatch -A "$CPU_ACCOUNT" -o "$SCRATCH/spacecharge-%j.log" benchmark/perlmutter/history-cpu.sbatch
sbatch -A "$GPU_ACCOUNT" -o "$SCRATCH/spacecharge-%j.log" benchmark/perlmutter/history-cuda.sbatch
```

## Official profile and private diagnostics

Official runs use one pinned AMD EPYC 7763 core on a CPU node or one visible NVIDIA A100 40 GB with a pinned host core on a GPU node. Both use one Julia thread and one FFTW thread. Record five `end_to_end` samples per selection in each of `Float32` and `Float64`. IGF3D rebuilds the Green spectra during each timed solve.

Compare baseline and candidate revisions using the same inputs, settings, benchmark revision, hardware, software stack, thread counts, and affinity. Compare matched full-pipeline medians, using stage timings to explain differences.

Private records for particle or configuration scaling, cross-solver comparisons, multithreading, or stage breakdowns may support code PRs and stay outside the checkout. For each complete official profile run from a clean checkout, submit the runner's original grouped `run-<uuid>.json` under `runs/` in a separate PR targeting `benchmarks`. Identify the source and suite commits. Use `--label` for an optional release or PR annotation. See the [submission guide](../../../dashboard/README.md#submit-a-run).
