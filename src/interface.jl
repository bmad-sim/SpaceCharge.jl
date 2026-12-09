"""
    solve!(solver, x, y, z, charge, gamma; mask=nothing)

Prepare a frozen field solution from particles. Positions are
simultaneous lab-frame Cartesian coordinates in metres, with z along the longitudinal
direction. `charge` contains signed macroparticle charges in coulombs. The required
positional argument `gamma` must be finite and >= 1; pass `1` for stationary calculations.
Optional `mask` is a Boolean vector: true includes an entry, false skips it
before its coordinates or charge are read. Returns `nothing`.

Callers supply matching one-based vectors on the solver backend, using the
solver precision for coordinates, charges and fields. Supply finite active
inputs, at least one active source and valid geometry for the chosen model.
These preconditions are assumed on every call.
"""
function solve! end

"""
    field!(Ex, Ey, Ez, solver, xt, yt, zt; mask=nothing)
    field!(Ex, Ey, Ez, Bx, By, Bz, solver, xt, yt, zt, beta; mask=nothing)

Call solve! first. The six-output form also writes B in tesla and returns
all six vectors. Supply the signed longitudinal beta = v_z/c in the solver
frame, consistent with the Lorentz factor used to prepare the field.

The electric form evaluates the prepared field, overwriting and returning
`(Ex, Ey, Ez)` in V/m. Inactive evaluation points receive zero without reading
their coordinates.
Active evaluation points must be finite and inside the solver's closed bounds.
"""
function field! end
