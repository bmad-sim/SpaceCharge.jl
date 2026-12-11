# IGF3D

`IGF3D` uses the particle-in-cell (PIC) method on a uniform Cartesian mesh. It distributes each macroparticle's charge among the eight nodes of its cell using trilinear weights. Each node holds charge in coulombs.

In the bunch rest frame, IGF3D convolves nodal charge with cell-integrated Green functions using FFTs. It evaluates antiderivatives at the cell corners to compute the integrals and returns the interpolated field in the lab frame.

## Settings

Use `IGF3D()` for the defaults or pass keyword arguments to the constructor, for example `IGF3D(; grid_size=(32, 32, 64), at_cathode=true)`.

| Keyword | Default | Effect |
|:--------|:--------|:-------|
| `grid_size` | `(32, 32, 32)` | Number of nodes along `x`, `y`, and `z`. Each axis needs at least two nodes. |
| `field_method` | `:potential_fd` | Compute the electric field from the grid potential or integrate the field directly with `:direct`. |
| `at_cathode` | `false` | Use free space by default. Set to `true` to include opposite-sign image charges across a conducting plane at `z = 0`. |
| `cache_green` | `true` | Reuse Green function spectra when the grid spacing, Lorentz factor, and image offset stay the same. |
| `fft_flags` | `FFTW.MEASURE` | Control FFT planning on the CPU. |
| `T` | `Float64` | Set the precision to `Float32` or `Float64`. |
| `backend` | `CPU()` | Choose the execution backend. See the [solver interface](interface.md) for GPU setup. |

### Field methods

- `:potential_fd` integrates the potential kernel over each cell, then takes finite differences of the grid potential to obtain the electric field.
- `:direct` integrates the electric-field kernel over each cell. It still uses the mesh. [DirectSC](direct.md) sums contributions from individual sources at each probe.

## Solve from particles (recommended)

For most simulations, pass the particles directly to `solve!` each time their positions or charges change.

```julia
solve!(sc, x, y, z, charge, gamma; mask=nothing, bounds=nothing)
```

This call sets the mesh bounds, deposits the active particles' charges, and solves for the grid field at Lorentz factor `gamma`. By default, each call fits the mesh to the active sources.

To include probes outside the bunch or keep the mesh fixed across calls, pass `bounds=((xmin, ymin, zmin), (xmax, ymax, zmax))`. All active sources and probes must lie within these bounds. Along an axis with `n` nodes, the spacing is `(hi - lo)/(n - 1)`.

## Evaluating the field

```julia
# Electric field (V/m)
field!(Ex, Ey, Ez, sc, x, y, z; mask=nothing)

# Electric field (V/m) and magnetic field (T)
field!(Ex, Ey, Ez, Bx, By, Bz, sc, x, y, z, beta; mask=nothing)
```

Both calls interpolate the prepared field at the probe positions `(x, y, z)` and return the updated output vectors. Here `mask` selects probes. In `solve!` and `deposit!`, it selects sources.

For magnetic output, pass the signed longitudinal velocity fraction `beta = v_z/c` consistent with `gamma`. With `at_cathode=true`, the solver uses the opposite velocity for the image charges.

## Example

```julia
using SpaceCharge

x = [-1e-3, 1e-3]
y = [-1e-3, 1e-3]
z = [2e-3, 4e-3]
charge = [5e-10, 5e-10]
gamma = 2.0
beta = sqrt(1 - 1 / gamma^2)

# Include the cathode image when solving for the grid field.
sc = IGF3D(; grid_size=(32, 32, 32), at_cathode=true)
solve!(sc, x, y, z, charge, gamma)

# Evaluate both fields at the particle positions.
Ex, Ey, Ez, Bx, By, Bz = ntuple(_ -> similar(x), 6)
field!(Ex, Ey, Ez, Bx, By, Bz, sc, x, y, z, beta)
```

## Manual deposition and mesh reuse

These calls reuse the mesh established by a previous particle-based `solve!`.

**Combining particle batches.** Use `deposit!` for the first batch to replace the existing charge. Pass `clear=false` for each additional batch, then call `solve!(sc, gamma)` once. All batches must fit within the existing bounds.

```julia
deposit!(sc, x, y, z, charge; mask=nothing, clear=true)
solve!(sc, gamma)
```

**Changing only the Lorentz factor.** Call `solve!(sc, gamma)` alone to reuse the deposited charge.
