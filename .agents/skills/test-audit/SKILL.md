---
name: test-audit
description: Run the SpaceCharge.jl test suite, add physics or interface coverage, and audit test quality.
---

# Test audit

Run the package suite from the repository root.

```sh
julia --threads=2 --project=. -e 'using Pkg; Pkg.test()'
```

Pass `test_args=["--require-cuda"]` to `Pkg.test` to fail when no functional GPU is available. The [test suite](../../../test/runtests.jl) runs public-interface and solver workflows on scalar CPU, CPU with `SIMD` loaded, and functional CUDA (with scalar indexing disabled) in `Float32` and `Float64`. Claim GPU coverage only when CUDA was loaded and functional. [CI](../../../.github/workflows/ci.yml) runs CPU tests on Ubuntu with Julia 1.10 and latest stable 1.x for pushes to `dev` or `main` and PRs targeting either branch.

## Writing coverage

Extend the [public contract tests](../../../test/public_interface.jl) or the relevant solver workflow. Add a separate regression case only for an observed bug they would miss. Exclude standalone unit tests and assertions on private state. Assert observable fields and public contracts from the [interface definitions](../../../src/interface.jl) and [solver guide](../../../docs/solver-interface.md), including solver element type and backend preservation.

Use realistic particle distributions and compare their fields against [independent physical references](../../../test/references.jl). Justify tolerances from the model and precision. Scale relative error to the reference and express the near-zero floor in the observable's units (V/m or tesla). Exercise both IGF3D field methods, `:direct` and `:potential_fd`, across the supported backends and precisions.
