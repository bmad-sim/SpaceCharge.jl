const COULOMB_K = inv(4pi * EPS_0 * E_CHARGE)

# Like ImpactX examples/expanding/analysis_expanding.py: compare each value
# to its reference, with a relative allowance plus an absolute floor in the
# observable's own units. At a single physical probe we also compare the norm
# of the vector error to the analytical magnitude, so symmetry-zero components
# share the physical accuracy budget of that probe.
allclose(actual, reference; rtol, atol) =
    all(abs.(actual .- reference) .<= atol .+ rtol .* abs.(reference))

function on_backend(backend, a)
    copyto!(KernelAbstractions.allocate(backend, eltype(a), size(a)), a)
end

function electric_field(sc, points)
    out = map(similar, points)
    field!(out..., sc, points...)
    return Array.(out)
end

# Lab-frame field of signed point charges, with optional rest-frame Plummer radius.
# Evaluate in Float64 from the same rounded inputs that the caller supplied.
function coulomb_field(sources, probe, gamma; softening=0.0)
    ex = ey = ez = 0.0
    for (x, y, z, q) in zip(sources...)
        dx, dy, dz = Float64.(probe) .- Float64.((x, y, z))
        dz *= gamma
        r2 = dx^2 + dy^2 + dz^2
        iszero(r2) && continue
        w = q / (r2 + softening^2)^1.5
        ex += w * dx
        ey += w * dy
        ez += w * dz
    end
    return COULOMB_K .* (gamma * ex, gamma * ey, ez)
end

function spherical_bunch(n, seed)
    rng = MersenneTwister(seed)
    sigma, charge = 1e-3, 1e-9
    xyz = ntuple(_ -> sigma .* randn(rng, n), 3)
    return (xyz..., fill(charge / n, n))
end

# Gauss's law for the original isotropic 1 nC, 1 mm Gaussian reference bunch.
function spherical_field(p)
    r = sqrt(sum(abs2, p))
    iszero(r) && return (0., 0., 0.)
    u = r / 1e-3
    enclosed = 1e-9 * (erf(u / sqrt(2)) - sqrt(2/pi) * u * exp(-u^2/2))
    return (COULOMB_K * enclosed / r^3) .* p
end
