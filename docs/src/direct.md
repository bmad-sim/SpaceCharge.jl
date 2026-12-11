# DirectSC

`DirectSC` evaluates the exact pairwise Coulomb sum in the bunch rest frame (`r' = (x, y, gamma*z)`), with optional Plummer softening, and transforms the result to the lab frame (`E_perp = gamma * E'_perp`, `E_z = E'_z`). `solve!` stores the active sources on `backend`. The sum skips every source at exactly the probe coordinates, including distinct particles at the same position.

Evaluation requires `O(N_sources)` pairwise terms per target point (`O(N^2)` on `N` particles), so `DirectSC` is suited to small bunches and reference checks.

## Settings

Use `DirectSC()` for the defaults or pass keyword arguments to the constructor, for example `DirectSC(; softening_length=1.0e-5)`.

| Keyword | Default | Effect |
|:--------|:--------|:-------|
| `softening_length` | `0` | Set the Plummer softening length in rest-frame metres. Zero disables softening. Use a positive value to smooth the field near sources. |
| `T` | `Float64` | Set the precision to `Float32` or `Float64`. |
| `backend` | `CPU()` | Choose the backend for source storage and field evaluation. See the [solver interface](interface.md) for GPU setup. |

If you also use [BarnesHutSC](barnes-hut.md), its `softening_fraction` specifies the minimum softening length in units of the leaf side length.

## Example

```julia
using SpaceCharge

x = [-1.0e-3, 0.0, 1.0e-3]
y = [0.0, 0.5e-3, 0.0]
z = [-2.0e-3, 0.0, 2.0e-3]
charge = [0.2e-9, 0.2e-9, 0.2e-9]

sc = DirectSC(; softening_length=1.0e-5)
solve!(sc, x, y, z, charge, 2.0)

Ex, Ey, Ez = similar(x), similar(y), similar(z)
field!(Ex, Ey, Ez, sc, x, y, z)
```
