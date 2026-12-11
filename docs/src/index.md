# SpaceCharge.jl

SpaceCharge.jl calculates the electric and magnetic fields that a charged particle bunch produces. You describe the bunch with a set of macroparticles. Each macroparticle represents a group of particles and carries their combined signed charge.

All four solvers use the same [two-step interface](interface.md). Call `solve!` to prepare the field from the bunch, then call `field!` to evaluate it at the particles or at separate observation points. You can repeat the second step as long as the bunch stays the same.

## Installation

Run the following in Julia 1.10 or later.

```julia
using Pkg
Pkg.add("SpaceCharge")
```

## Quick start

```julia
using SpaceCharge

# Define two particles by position (m) and signed charge (C).
x = [-0.001, 0.001]
y = [0.0, 0.0]
z = [0.0, 0.0]
charge = [0.5e-9, 0.5e-9]

sc = DirectSC()  # Use direct summation.

# solve!(solver, x, y, z, charge, gamma; mask=nothing)
# Prepare the field for particles at rest (gamma = 1).
solve!(sc, x, y, z, charge, 1.0)

# Allocate electric field output vectors.
Ex, Ey, Ez = similar(x), similar(y), similar(z)

# field!(Ex, Ey, Ez, solver, x, y, z; mask=nothing)
# Evaluate the field at the particle positions.
field!(Ex, Ey, Ez, sc, x, y, z)
println(Ex)  # x component in V/m
```

## Choosing a solver

| Solver | Model | When to use it |
| --- | --- | --- |
| [`IGF3D`](igf3d.md) | Particle-in-cell method with FFT convolution | Resolve a 3D bunch on a mesh, optionally with a cathode at `z = 0` |
| [`GaussianSC`](gaussian.md) | Bassetti–Erskine formula with a Gaussian line density | Long Gaussian bunches where only transverse fields are needed |
| [`BarnesHutSC`](barnes-hut.md) | Fixed-depth rest-frame octree with multipole expansions | Approximate fields of bunches with arbitrary shapes |
| [`DirectSC`](direct.md) | Exact rest-frame pairwise Coulomb sum with optional Plummer softening | Small bunches and reference calculations |

See the [API reference](api.md) for method signatures and the [benchmarks guide](benchmarking.md) for runtime comparisons.

## Citation

For background on the three-dimensional space-charge calculation in Bmad, see Christopher Mayes, Robert Ryne and David Sagan, [“3D Space Charge in Bmad”](https://doi.org/10.18429/JACoW-IPAC2018-THPAK085), IPAC 2018. The original Fortran implementation is available in [OpenSpaceCharge](https://github.com/RobertRyne/OpenSpaceCharge).
