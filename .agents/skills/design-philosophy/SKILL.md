---
name: design-philosophy
description: Apply SpaceCharge.jl design, precision, backend, and scope principles when designing, implementing, or reviewing code changes.
---

# Design philosophy

Keep changes small and direct so each diff has one clear purpose. Match the names, units, and ownership boundaries in the [interface definitions](../../../src/interface.jl) and [solver guide](../../../docs/solver-interface.md) when changing public behavior. Keep model-specific stages on the concrete solver.

Surface invalid options and broken invariants explicitly. Preserve the solver element type and backend, keep one working precision per kernel and avoid silently promoting `Float32` arithmetic to `Float64`. Keep scalar CPU, SIMD, and CUDA behavior consistent across [solver sources](../../../src/solvers/) and [package extensions](../../../ext/).

Add abstractions or guards only for a demonstrated need, and fix recurring issues structurally or with a deterministic check.
