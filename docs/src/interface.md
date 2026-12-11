# Solver interface

[`IGF3D`](igf3d.md), [`GaussianSC`](gaussian.md), [`BarnesHutSC`](barnes-hut.md), and [`DirectSC`](direct.md) implement the same `solve!` and `field!` contract.

## Solver construction

All four solvers accept the following keyword arguments alongside their solver-specific settings.

| Keyword | Default | Effect |
|:--------|:--------|:-------|
| `T` | `Float64` | Set the floating-point precision to `Float32` or `Float64`. |
| `backend` | `CPU()` | Select the execution backend. See [Precision and backends](@ref) for CPU and GPU examples. |

```julia
using SpaceCharge

# Use the defaults for double precision on the CPU.
solver = IGF3D()

# Use single precision and more grid nodes along z.
solver = IGF3D(; T=Float32, grid_size=(32, 32, 64))
```

You pass particle arrays to `solve!` after construction, so the constructor cannot infer precision or backend from them. Use coordinate, charge, and field vectors that match the solver's precision and backend.

## Solve and field workflow

Call `solve!` to prepare the active sources. The solver stores the result, so you can call either form of `field!` as often as needed. Call `solve!` again when the source distribution changes.

```julia
solve!(solver, x, y, z, charge, gamma; mask=nothing)
field!(Ex, Ey, Ez, solver, x, y, z; mask=nothing)
field!(Ex, Ey, Ez, Bx, By, Bz, solver, x, y, z, beta; mask=nothing)
```

In `solve!`, `x, y, z` are source positions. In `field!`, they are evaluation points, which can differ from the source positions.

Both forms of `field!` compute the same electric field in V/m. The six-output form also computes the magnetic field in tesla. Each call overwrites and returns the supplied output vectors in argument order.

## Input expectations and masks

Supply simultaneous lab-frame Cartesian positions in metres and signed macroparticle charges in coulombs. The longitudinal axis is `z`. The Lorentz factor `gamma` must be finite and at least 1. For magnetic output, pass the corresponding signed longitudinal velocity fraction `beta = v_z/c`.

Use one-based vectors of equal length within each call. Active inputs must be finite. Supply at least one active source and choose evaluation points within the solver's domain.

The default `mask=nothing` includes every row. A Boolean mask on the same backend can exclude sources or evaluation points independently. Solvers skip inactive rows before reading their values, so these rows can contain `NaN`. At an inactive evaluation point, every output component is zero.

## Precision and backends

Installing and loading `SIMD` enables explicit SIMD field evaluation for dense CPU vectors with `GaussianSC`, `BarnesHutSC`, and `DirectSC`.

This CPU example skips one source and evaluates the prepared field at nine separate points.

```julia
using SpaceCharge
using SIMD  # Enable SIMD field evaluation on the CPU.

# The source mask skips the second particle, so its values can be NaN.
x_src = [-1e-3, NaN, 1e-3]
y_src = [0.0, NaN, 0.0]
z_src = [-2e-3, NaN, 2e-3]
charge = [5e-10, NaN, 5e-10]
src_mask = [true, false, true]
gamma = 2.0
beta = sqrt(1 - 1 / gamma^2)

# Prepare the two active sources in double precision.
sc = DirectSC(; T=Float64)
solve!(sc, x_src, y_src, z_src, charge, gamma; mask=src_mask)

# Place nine probes along the x-axis.
x = collect(range(-2e-3, 2e-3, length=9))
y = zeros(Float64, 9)
z = zeros(Float64, 9)
eval_mask = [i != 5 for i in 1:9]

# Allocate field output vectors with the same precision and length as the probes.
Ex, Ey, Ez = similar(x), similar(y), similar(z)
Bx, By, Bz = similar(x), similar(y), similar(z)

# Evaluate the electric field, setting all components to zero at probe 5.
field!(Ex, Ey, Ez, sc, x, y, z; mask=eval_mask)

# Evaluate both fields at all nine probes, overwriting the electric field.
field!(Ex, Ey, Ez, Bx, By, Bz, sc, x, y, z, beta)
```

For NVIDIA GPUs, install `CUDA` and pass `backend=CUDABackend()` to the solver.

```julia
using SpaceCharge, CUDA

# Copy single-precision source positions and charges to the GPU.
x_src = CuArray(Float32[-1e-3, 1e-3])
y_src = CuArray(Float32[-5e-4, 5e-4])
z_src = CuArray(Float32[-2e-3, 2e-3])
charge = CuArray(Float32[5e-10, 5e-10])

# Match the solver to the source arrays and include both probes in the mesh.
sc = IGF3D(; grid_size=(32, 32, 32), T=Float32, backend=CUDABackend())
bounds = ((-0.005, -0.005, -0.005), (0.005, 0.005, 0.005))
solve!(sc, x_src, y_src, z_src, charge, 2f0; bounds)  # gamma = 2 in Float32

# Keep the probe coordinates and electric field output vectors on the GPU.
x = CuArray(Float32[0.0, 2e-3])
y = CUDA.zeros(Float32, 2)
z = CUDA.zeros(Float32, 2)
Ex, Ey, Ez = similar(x), similar(y), similar(z)

# Evaluate on the GPU, then wait for completion before copying Ex to the CPU.
field!(Ex, Ey, Ez, sc, x, y, z)
CUDA.synchronize()
Array(Ex)   # x-component of the electric field at both probes, in V/m
```
