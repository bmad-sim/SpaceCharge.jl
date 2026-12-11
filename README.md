# SpaceCharge.jl

[![DOCUMENTATION](https://img.shields.io/badge/DOCUMENTATION-4063D8?style=for-the-badge)](https://bmad-sim.github.io/SpaceCharge.jl/)

SpaceCharge.jl is a Julia package for modeling space charge in particle accelerators. It calculates the electric and magnetic fields produced by a bunch of charged particles, both at the particles themselves and at other points of interest.

Four solvers share the same interface on CPUs and NVIDIA GPUs. You can switch between a particle-in-cell method, the Bassetti–Erskine formula for Gaussian beams, a Barnes–Hut tree and direct summation while keeping the same particle data.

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

## License

[MIT License](LICENSE).
