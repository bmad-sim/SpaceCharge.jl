# BarnesHutSC

`BarnesHutSC` computes the 3D rest-frame electrostatic field and transforms it to the lab frame without assuming a bunch shape. Cubic root cells tile the rest-frame bunch, accommodating elongated beams, and each root refines into a fixed-depth octree. Far cells use Cartesian multipole expansions. Each of the 3 × 3 × 3 nearby leaves is approximated by a Plummer-softened charge at its center of charge.

Leaf softening smooths fine structure in the near field. Evaluation points should lie inside the source box from `solve!` (outside points clamp to the nearest leaf and are approximate). `solve!` builds the tree on the host and copies it to `backend`.

## Settings

Use `BarnesHutSC()` for the defaults or pass keyword arguments to the constructor, for example `BarnesHutSC(; depth=4, order=3)`.

| Keyword | Default | Effect |
|:--------|:--------|:-------|
| `depth` | `3` | Set the number of refinement levels under each root. Each root has `8^depth` leaves. Use an integer of at least 1. |
| `order` | `2` | Set the far-field multipole expansion order to an integer from 0 through 3. |
| `max_roots` | `64` | Limit the number of cubic root cells. Use an integer of at least 1. |
| `softening_fraction` | `0.5` | Set the minimum near-field softening length as a positive fraction of the leaf side length. |
| `T` | `Float64` | Set the precision to `Float32` or `Float64`. |
| `backend` | `CPU()` | Choose the backend for tree storage and field evaluation. See the [solver interface](interface.md) for GPU setup. |

## Example

```julia
using Random, SpaceCharge

rng = MersenneTwister(2)
n = 128
x = 1.0e-3 .* randn(rng, n)
y = 1.0e-3 .* randn(rng, n)
z = 2.0e-3 .* randn(rng, n)
charge = fill(1.0e-9 / n, n)

sc = BarnesHutSC(; depth=3, order=2, max_roots=64, softening_fraction=0.5)
solve!(sc, x, y, z, charge, 2.0)

Ex, Ey, Ez = similar(x), similar(y), similar(z)
field!(Ex, Ey, Ez, sc, x, y, z)
```
