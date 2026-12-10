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
    field!(Ex, Ey, Ez, solver, x, y, z; mask=nothing)
    field!(Ex, Ey, Ez, Bx, By, Bz, solver, x, y, z, beta; mask=nothing)

Every solver must implement both overloads. After `solve!`, use either form
to evaluate the prepared field. Both overwrite and return the supplied output
vectors in argument order. The first three contain the same electric field
in V/m for either call.

The six-output form also writes B in tesla. Supply signed longitudinal
`beta = v_z/c` in the solver frame, consistent with the Lorentz factor used
to prepare the field.

Both forms zero every output at inactive points without reading their
coordinates. Active points must be finite and within the solver's domain.
"""
function field! end
