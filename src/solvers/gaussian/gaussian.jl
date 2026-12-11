# Gaussian space-charge solver.
#
# The bunch is fitted by a Gaussian whose transverse cross-section is a tilted
# ellipse (principal axes u, v; sig_u >= sig_v) and whose line density is
# Gaussian in z. The field is the long-bunch result
#     E_perp(x, y, z) = lambda(z) * E2D(x, y)
#     E_z             = 0          (not part of this model)
# with E2D from Bassetti-Erskine, or the exact round-beam field when the beam is
# (nearly) round. In this limit the lab-frame transverse field does not depend
# on gamma; gamma is stored for completeness.
#
# solve! stores the fit in `sc.params`, an immutable isbits `GaussianSCParams`.
# The per-point evaluation `gaussian_sc_field(params, x, y, z)` is branch free
# and generic over the number type, so the same code runs for scalars, inside
# GPU kernels, and on SIMD.Vec lanes (the SIMD select and the SIMD field! loop
# live in ext/SpaceChargeSIMDExt.jl). `params` can be passed directly into an
# external tracking kernel.

const GSC_ROUND_TOL  = 1e-4   # relative sig_u^2 - sig_v^2 below which the round formula is used
const GSC_FLAT_FLOOR = 1e-6   # minimum sig_v/sig_u (keeps a perfectly flat beam finite)

"""
    GaussianSCParams{T}

Gaussian fit produced by `solve!(::GaussianSC, ...)`: total charge `Q` [C],
centroid `(x0, y0, z0)` [m], principal-axis rotation `(cos_t, sin_t)` with
`u = cos_t*(x-x0) + sin_t*(y-y0)` along the major axis, rms sizes
`sig_u >= sig_v` and `sig_z` [m], and the Lorentz factor `gamma`.
"""
struct GaussianSCParams{T<:AbstractFloat}
    Q::T
    x0::T
    y0::T
    z0::T
    cos_t::T
    sin_t::T
    sig_u::T
    sig_v::T
    sig_z::T
    gamma::T
end

GaussianSCParams{T}() where {T} = GaussianSCParams{T}(ntuple(_ -> zero(T), 9)..., one(T))

"""
    GaussianSC(; T=Float64, backend=CPU())

Compute transverse fields with the Bassetti–Erskine formula for elliptical
Gaussian beams and the round-beam formula for nearly round beams.

`solve!(sc, x, y, z, charge, gamma; mask=nothing)`
fits the active particles and stores the fit in `sc.params`;
`field!(Ex, Ey, Ez, sc, x, y, z; mask=nothing)` evaluates the lab-frame
field in V/m. Works with CPU and GPU arrays. With SIMD.jl loaded, dense CPU
vectors are evaluated SIMD lanes at a time.

The fitted model can also be evaluated point by point, e.g. inside a tracking
kernel, with `SpaceCharge.gaussian_sc_field(sc.params, x, y, z)`.
"""
mutable struct GaussianSC{T<:AbstractFloat}
    params::GaussianSCParams{T}
end

function GaussianSC(; T::Type{<:AbstractFloat}=Float64, backend=CPU())
    T in (Float32, Float64) || throw(ArgumentError("GaussianSC supports Float32 and Float64"))
    # The fit contains only scalars. Evaluation follows the target arrays.
    backend isa Union{CPU,GPU} || throw(ArgumentError("unsupported backend"))
    return GaussianSC{T}(GaussianSCParams{T}())
end

Base.show(io::IO, sc::GaussianSC{T}) where {T} =
    print(io, "GaussianSC{", T, "}()")

# Branch before loading an inactive element, including on device.
@inline _masked_value(keep, i, a) = keep ? (@inbounds a[i]) : zero(eltype(a))
_masked_values(a, mask) = _masked_value.(mask, eachindex(a), Ref(a))

"""
    solve!(sc::GaussianSC, x, y, z, charge, gamma; mask=nothing)

Fit the active particles (charge-weighted centroid, transverse principal axes
and rms sizes, rms bunch length) and store the result in `sc.params`.
Inactive particles (`mask[i] == false`) are skipped; their coordinates and
charges may be non-finite. The model requires nonzero active charge and
nonzero transverse and longitudinal extent. A transversely flat beam has its
minor size floored at `GSC_FLAT_FLOOR*sig_u`. Returns `nothing`.
"""
function solve!(sc::GaussianSC{T}, x, y, z, charge, gamma; mask=nothing) where {T}
    g = T(gamma)

    # Inactive entries become exact zeros so non-finite values never reach the sums
    if mask === nothing
        q, xa, ya, za = charge, x, y, z
    else
        q  = _masked_values(charge, mask)
        xa = _masked_values(x, mask)
        ya = _masked_values(y, mask)
        za = _masked_values(z, mask)
    end

    Q = T(sum(q))

    # Charge-weighted centroid
    x0 = T(sum(q .* xa)) / Q
    y0 = T(sum(q .* ya)) / Q
    z0 = T(sum(q .* za)) / Q

    # Central second moments (two passes for accuracy). Inactive entries have
    # q = 0, so their (zeroed) coordinates do not contribute.
    dx = xa .- x0
    dy = ya .- y0
    dz = za .- z0
    sxx = T(sum(q .* dx .* dx)) / Q
    syy = T(sum(q .* dy .* dy)) / Q
    sxy = T(sum(q .* dx .* dy)) / Q
    szz = T(sum(q .* dz .* dz)) / Q

    # Principal axes of the transverse covariance; u is the major axis
    theta = atan(2 * sxy, sxx - syy) / 2
    sin_t, cos_t = sincos(theta)
    half_tr   = (sxx + syy) / 2
    half_diff = sqrt(((sxx - syy) / 2)^2 + sxy^2)
    sig_u = sqrt(abs(half_tr + half_diff))
    sig_v = sqrt(abs(half_tr - half_diff))
    sig_z = sqrt(abs(szz))

    sig_v = max(sig_v, T(GSC_FLAT_FLOOR) * sig_u)

    sc.params = GaussianSCParams{T}(Q, x0, y0, z0, T(cos_t), T(sin_t), sig_u, sig_v, sig_z, g)
    return nothing
end

# ---------------------------------------------------------------------------
# Branch-free building blocks (scalar / GPU / SIMD.Vec)
# ---------------------------------------------------------------------------

# 1 - exp(-a) without cancellation for small a (expm1 has no SIMD.Vec method).
@inline function _gsc_one_minus_exp_neg(a, ::Type{T}) where {T}
    series = a * (1 - a * (T(1/2) - a * (T(1/6) - a / 24)))
    return _select(a < T(1e-3), series, 1 - exp(-a))
end

include("faddeeva.jl")

"""
    gaussian_sc_field(p::GaussianSCParams, x, y, z) -> (Ex, Ey, Ez)

Lab-frame electric field [V/m] of the fitted Gaussian bunch at one point.
Branch free; `x, y, z` may be scalars (CPU or inside a GPU kernel) or
`SIMD.Vec` lanes (requires SIMD.jl to be loaded).
"""
@inline function gaussian_sc_field(p::GaussianSCParams{T}, x, y, z) where {T}
    dx = x - p.x0
    dy = y - p.y0
    dz = z - p.z0

    # Principal-axis frame; evaluate in the first quadrant, restore signs at the end
    U  =  p.cos_t * dx + p.sin_t * dy
    V  = -p.sin_t * dx + p.cos_t * dy
    Ua = abs(U)
    Va = abs(V)

    su2 = p.sig_u * p.sig_u
    sv2 = p.sig_v * p.sig_v

    # Elliptical beam (Bassetti-Erskine), per unit line density and per
    # k = 1/(4 pi eps0). Clamping delta keeps it finite when the round result is used.
    delta    = su2 - sv2
    is_round = delta < T(GSC_ROUND_TOL) * su2          # same for every lane
    delta    = max(delta, T(GSC_ROUND_TOL) * su2)
    s = 1 / sqrt(2 * delta)
    w1r, w1i = _gsc_faddeeva(Ua * s, Va * s)
    w2r, w2i = _gsc_faddeeva(Ua * (p.sig_v / p.sig_u) * s, Va * (p.sig_u / p.sig_v) * s)
    ex = exp(-Ua * Ua / (2 * su2) - Va * Va / (2 * sv2))
    A  = sqrt(T(2pi) / delta)
    Eu_ell = A * (w1i - ex * w2i)
    Ev_ell = A * (w1r - ex * w2r)

    # Round beam: 2 (1 - exp(-r^2/(2 sig_r^2)))/r^2 * (u, v); floatmin keeps r = 0 finite
    sr2 = (su2 + sv2) / 2
    r2  = Ua * Ua + Va * Va + floatmin(T)
    f   = 2 * _gsc_one_minus_exp_neg(r2 / (2 * sr2), T) / r2

    Eu = _select(is_round, f * Ua, Eu_ell)
    Ev = _select(is_round, f * Va, Ev_ell)
    Eu = _select(U < 0, -Eu, Eu)
    Ev = _select(V < 0, -Ev, Ev)

    # Line density lambda(z) [C/m] times k = 1/(4 pi eps0) [V m/C]
    lam   = p.Q * exp(-dz * dz / (2 * p.sig_z * p.sig_z)) / (sqrt(T(2pi)) * p.sig_z)
    scale = _coulomb_constant(T) * lam

    Ex = scale * (p.cos_t * Eu - p.sin_t * Ev)
    Ey = scale * (p.sin_t * Eu + p.cos_t * Ev)
    return Ex, Ey, zero(Ex)
end

# ---------------------------------------------------------------------------
# field!
# ---------------------------------------------------------------------------

@inline function _gsc_field_row!(Ex, Ey, Ez, B, scale, p, xt, yt, zt, mask, i)
    @inbounds begin
        if _is_included(mask, i)
            ex, ey, ez = gaussian_sc_field(p, xt[i], yt[i], zt[i])
        else
            ex = ey = ez = zero(eltype(Ex))
        end
        Ex[i], Ey[i], Ez[i] = ex, ey, ez
        if B !== nothing
            Bx, By, Bz = B
            Bx[i], By[i], Bz[i] = _magnetic_field(ex, ey, scale)
        end
    end
    return nothing
end

@kernel function _gsc_field_kernel!(Ex, Ey, Ez, B, scale, p, xt, yt, zt, mask)
    i = @index(Global, Linear)
    _gsc_field_row!(Ex, Ey, Ez, B, scale, p, xt, yt, zt, mask, i)
end

function _gsc_field_range!(Ex, Ey, Ez, B, scale, p, xt, yt, zt, mask, r)
    for i in r
        _gsc_field_row!(Ex, Ey, Ez, B, scale, p, xt, yt, zt, mask, i)
    end
    return nothing
end

# SpaceChargeSIMDExt specializes this method for dense vectors.
_gsc_field_cpu!(Ex, Ey, Ez, B, scale, p, xt, yt, zt, mask) =
    _gsc_field_range!(Ex, Ey, Ez, B, scale, p, xt, yt, zt, mask, eachindex(xt))

function _gsc_field!(Ex, Ey, Ez, B, scale, sc, xt, yt, zt, mask)
    isempty(xt) && return nothing
    backend = get_backend(xt)
    if backend isa CPU
        _gsc_field_cpu!(Ex, Ey, Ez, B, scale, sc.params, xt, yt, zt, mask)
    else
        _gsc_field_kernel!(backend)(Ex, Ey, Ez, B, scale, sc.params,
                                      xt, yt, zt, mask; ndrange=length(xt))
    end
    return nothing
end

function field!(Ex, Ey, Ez, sc::GaussianSC, x, y, z; mask=nothing)
    _gsc_field!(Ex, Ey, Ez, nothing, nothing, sc, x, y, z, mask)
    return Ex, Ey, Ez
end

function field!(Ex, Ey, Ez, Bx, By, Bz, sc::GaussianSC{T}, x, y, z, beta; mask=nothing) where T
    scale = T(beta) / T(C_LIGHT)
    _gsc_field!(Ex, Ey, Ez, (Bx, By, Bz), scale, sc, x, y, z, mask)
    return Ex, Ey, Ez, Bx, By, Bz
end
