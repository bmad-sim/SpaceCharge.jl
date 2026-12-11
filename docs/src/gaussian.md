# GaussianSC

`GaussianSC` uses the **Bassetti–Erskine formula** to calculate the transverse electric field of a long Gaussian bunch with an elliptical cross section. For nearly round beams, it uses the round-beam formula.

`solve!` fits a tilted transverse ellipse (principal rms sizes `sig_u >= sig_v`) and a Gaussian line density `lambda(z)` to the active particles, weighted by charge. `field!` scales the transverse field by the local line density, giving `E_perp(x, y, z) = lambda(z) * E2D(x, y)`. In this approximation, `E_z = 0` and the transverse field is independent of `gamma`.

The fit requires nonzero total active charge and nonzero transverse and longitudinal extent. For a transversely flat beam, it floors the minor rms size at `1e-6 * sig_u`.

## Settings

Use `GaussianSC()` for the defaults or pass keyword arguments to the constructor, for example `GaussianSC(; T=Float32)`.

| Keyword | Default | Effect |
|:--------|:--------|:-------|
| `T` | `Float64` | Set the precision to `Float32` or `Float64`. |
| `backend` | `CPU()` | The constructor checks the backend. The fit stores only scalars, so `field!` runs on the backend of the probe arrays. See the [solver interface](interface.md) for GPU setup. |

## Example

```julia
using Random, SpaceCharge

rng = MersenneTwister(1)
n = 256
x = 1.0e-3 .* randn(rng, n)
y = 0.5e-3 .* randn(rng, n)
z = 5.0e-2 .* randn(rng, n)
charge = fill(1.0e-9 / n, n)

sc = GaussianSC()
solve!(sc, x, y, z, charge, 10.0)

Ex, Ey, Ez = similar(x), similar(y), similar(z)
field!(Ex, Ey, Ez, sc, x, y, z)
```
