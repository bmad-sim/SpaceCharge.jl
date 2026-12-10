# Implementing a solver

Every solver must implement `solve!` and both `field!` overloads defined in
[`src/interface.jl`](../src/interface.jl). Constructors, physical models and
supported devices are specific to each solver.

## Required methods

```julia
solve!(solver, x, y, z, charge, gamma; mask=nothing)
field!(Ex, Ey, Ez, solver, x, y, z; mask=nothing)
field!(Ex, Ey, Ez, Bx, By, Bz, solver, x, y, z, beta; mask=nothing)
```

`solve!` prepares a solution from the particle positions, charges and Lorentz
factor `gamma`. It returns `nothing`. Callers can use either `field!` overload
repeatedly on different point sets without preparing the solution again.

Both overloads overwrite and return the supplied output vectors in argument
order. They must yield the same electric field at the same points. The
six-output form also computes the magnetic field for signed longitudinal
`beta = v_z/c` in the solver frame, consistent with `gamma`.

Each solver computes B according to its physical model. For example, IGF3D
uses opposite velocities for the bunch and its cathode image, so total E
alone cannot determine B.

## Arrays and physical conventions

- Particle inputs are one-dimensional `x`, `y`, `z`, and `charge` arrays with
  matching axes. Evaluation coordinates and outputs form a separate group with
  matching axes; its length may differ from the particle count.
- Positions are simultaneous lab-frame Cartesian coordinates in meters, with
  z along the beam's longitudinal direction.
- `charge[i]` is signed macroparticle charge in coulombs, including its weight.
  Do not renormalize surviving particles or apply another total-charge factor.
- Outputs are lab-frame electric fields in V/m and magnetic fields in tesla.
- Arrays must have compatible precision and backend placement. Document the
  types and devices the solver supports.

## Masks and input requirements

`mask=nothing` includes every entry. Otherwise, `mask` is a Boolean vector
with the same axes and compatible backend as its particle or evaluation group.
`true` includes an entry and `false` skips it.
Skip inactive particles before reading their coordinates or charges. Their
values may be nonfinite. For inactive evaluation points, return zero fields
without reading their coordinates. An empty evaluation batch succeeds.

Zero charge does not make a particle inactive. Net charge zero does not
imply a zero field. Document the solver's behavior for empty or all-inactive
particle batches, along with its physical domain restrictions.

## Ownership and reuse

The solver owns the state needed to evaluate its prepared field. Once preparation
has completed, changing the original particle arrays must not change that field.
Reuse solver storage across calls where practical. Evaluation writes into the
provided outputs and does not implicitly prepare a new solution.

Callers must call `solve!` successfully before evaluation. Calling `field!` before
a successful `solve!` is undefined behavior.

Device work may continue after a method returns. Keep inputs alive and unchanged
until queued reads complete, order preparation before evaluation, and synchronize
before host access when required. Do not solve or mutate a solver concurrently
with its evaluation.

## Implementing the methods

The following method sketch assumes a concrete `MySolver` and private
`_prepare!` and `_evaluate!` routines that handle its numerical work and masks. No common base type or internal storage layout is required.

```julia
import SpaceCharge: solve!, field!

function solve!(solver::MySolver, x, y, z, charge, gamma; mask=nothing)
    _prepare!(solver, x, y, z, charge, gamma; mask)
    return nothing
end

function field!(Ex, Ey, Ez, solver::MySolver, x, y, z; mask=nothing)
    _evaluate!(Ex, Ey, Ez, solver, x, y, z; mask)
    return Ex, Ey, Ez
end

function field!(Ex, Ey, Ez, Bx, By, Bz, solver::MySolver, x, y, z, beta; mask=nothing)
    _evaluate!(Ex, Ey, Ez, Bx, By, Bz, solver, x, y, z, beta; mask)
    return Ex, Ey, Ez, Bx, By, Bz
end
```

Keep algorithm-specific options and extra operations on the concrete solver.
They do not become requirements for other implementations.

## Validation

- Check physical reference cases, units, signed-charge behavior, and gamma
  dependence within the model's assumptions.
- Compare E from both overloads on the same prepared solution. Check B for
  both signs of `beta` against the solver's physical model.
- Check return values, complete output overwriting, different evaluation counts,
  repeated evaluation, and independence from particle-input mutation after
  preparation completes.
- Check masks with unreadable or nonfinite inactive entries, zero-charge
  particles, empty evaluation arrays, and documented particle-batch policies.
- Check supported precision, views, and devices, including actual GPU
  execution when GPU support is claimed. Check constructor errors.
- Measure preparation and evaluation separately after compilation and setup.
  Check storage reuse and unintended copying or allocation; synchronize GPU
  timings at measurement boundaries.
