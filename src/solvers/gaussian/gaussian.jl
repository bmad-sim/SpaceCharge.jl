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
const GSC_FADDEEVA_N = 48     # terms in Weideman's approximation of w(z)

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

Gaussian space-charge solver. `solve!(sc, x, y, z, charge, gamma; mask=nothing)`
fits the active particles and stores the fit in `sc.params`;
`field!(Ex, Ey, Ez, sc, xt, yt, zt; mask=nothing)` evaluates the lab-frame
field in V/m. Works with CPU and GPU arrays. With SIMD.jl loaded, dense CPU
vectors are evaluated SIMD lanes at a time.

The fitted model can also be evaluated point by point, e.g. inside a tracking
kernel, with `SpaceCharge.gaussian_sc_field(sc.params, x, y, z)`.
"""
mutable struct GaussianSC{T<:AbstractFloat}
    params::GaussianSCParams{T}
    solved::Bool
end

function GaussianSC(; T::Type{<:AbstractFloat}=Float64, backend=CPU())
    T in (Float32, Float64) || throw(ArgumentError("GaussianSC supports Float32 and Float64"))
    # The fit contains only scalars. Evaluation follows the target arrays.
    backend isa Union{CPU,GPU} || throw(ArgumentError("unsupported backend"))
    return GaussianSC{T}(GaussianSCParams{T}(), false)
end

Base.show(io::IO, sc::GaussianSC{T}) where {T} =
    print(io, "GaussianSC{", T, "}(", sc.solved ? "solved" : "unsolved", ")")

function _gsc_check(arrays::Tuple, mask)
    a1 = first(arrays)
    for a in arrays
        a isa AbstractVector || throw(ArgumentError("expected a vector"))
        axes(a) == axes(a1) || throw(DimensionMismatch("array axes must match"))
    end
    if mask !== nothing
        mask isa AbstractVector{Bool} || throw(ArgumentError("mask must be a Boolean vector"))
        axes(mask) == axes(a1) || throw(DimensionMismatch("mask axes must match"))
    end
    return nothing
end

"""
    solve!(sc::GaussianSC, x, y, z, charge, gamma; mask=nothing)

Fit the active particles (charge-weighted centroid, transverse principal axes
and rms sizes, rms bunch length) and store the result in `sc.params`.
Inactive particles (`mask[i] == false`) are skipped; their coordinates and
charges may be non-finite. Throws if the active charge is zero, or if the beam
has no transverse or no longitudinal extent. A transversely flat beam has its
minor size floored at `GSC_FLAT_FLOOR*sig_u`. Returns `nothing`.
"""
function solve!(sc::GaussianSC{T}, x, y, z, charge, gamma; mask=nothing) where {T}
    _gsc_check((x, y, z, charge), mask)
    g = _gamma(T, gamma)
    isempty(x) && throw(ArgumentError("at least one active particle is required"))

    # Inactive entries become exact zeros so non-finite values never reach the sums
    if mask === nothing
        q, xa, ya, za = charge, x, y, z
    else
        q  = ifelse.(mask, charge, zero(eltype(charge)))
        xa = ifelse.(mask, x, zero(eltype(x)))
        ya = ifelse.(mask, y, zero(eltype(y)))
        za = ifelse.(mask, z, zero(eltype(z)))
    end

    Q = T(sum(q))
    (isfinite(Q) && Q != 0) || throw(ArgumentError("total active charge must be finite and nonzero"))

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

    (isfinite(sig_u) && sig_u > 0) || throw(ArgumentError("beam has no transverse extent"))
    (isfinite(sig_z) && sig_z > 0) || throw(ArgumentError("beam has no longitudinal extent"))
    sig_v = max(sig_v, T(GSC_FLAT_FLOOR) * sig_u)

    sc.params = GaussianSCParams{T}(Q, x0, y0, z0, T(cos_t), T(sin_t), sig_u, sig_v, sig_z, g)
    sc.solved = true
    return nothing
end

# ---------------------------------------------------------------------------
# Branch-free building blocks (scalar / GPU / SIMD.Vec)
# ---------------------------------------------------------------------------

# Lane-wise select. Scalar Bool: ifelse. SIMD.Vec{N,Bool}: see SpaceChargeSIMDExt.
@inline _gsc_sel(m::Bool, a, b) = ifelse(m, a, b)

# 1 - exp(-a) without cancellation for small a (expm1 has no SIMD.Vec method).
@inline function _gsc_one_minus_exp_neg(a, ::Type{T}) where {T}
    series = a * (1 - a * (T(1/2) - a * (T(1/6) - a / 24)))
    return _gsc_sel(a < T(1e-3), series, 1 - exp(-a))
end

# Weideman's coefficients for w(z) (SIAM J. Numer. Anal. 31, 1497 (1994)).
function _gsc_faddeeva_coeff(N, ::Type{T}) where {T}
    M = 2N
    L = sqrt(N / sqrt(T(2)))
    t = [L * tan(k * T(pi) / M / 2) for k in (-M+1):(M-1)]
    f = vcat(zero(T), [(L^2 + ti^2) * exp(-ti^2) for ti in t])
    a = real.(fft(fftshift(f))) / (2M)
    return T.(a[2:N+1]), T(L)
end

# Faddeeva w(z) for z = zr + i*zi in the closed first quadrant (zr, zi >= 0),
# written in explicit real/imaginary arithmetic so it is generic over scalars
# and SIMD.Vec. No reflection is needed: callers always pass |u|, |v|.
@generated function _gsc_faddeeva(zr::V, zi::V) where {V}
    # Scalar float type of V: V itself, or T for SIMD.Vec{N,T} (eltype is not
    # defined on the Vec type, only on values, so read the type parameter)
    T = V <: AbstractFloat ? V : last(V.parameters)
    T <: AbstractFloat || return :(throw(ArgumentError("unsupported argument type $V")))
    a, L = _gsc_faddeeva_coeff(GSC_FADDEEVA_N, T)
    a = reverse(a)
    horner = Expr(:block)
    for k in 2:length(a)
        push!(horner.args, :((pr, pim) = (pr * Zr - pim * Zi + $(a[k]), pr * Zi + pim * Zr)))
    end
    return quote
        # 1/(L - i z), with L - i z = (L + zi) - i zr
        dr = $L + zi
        d2 = dr * dr + zr * zr
        ir = dr / d2
        ii = zr / d2
        # Z = (L + i z)/(L - i z), with L + i z = (L - zi) + i zr
        ur = $L - zi
        Zr = ur * ir - zr * ii
        Zi = ur * ii + zr * ir
        pr  = zero(zr) + $(a[1])
        pim = zero(zr)
        $horner
        # w = (2 p(Z)/(L - i z) + 1/sqrt(pi)) / (L - i z)
        tr = 2 * (pr * ir - pim * ii) + $(T(1 / sqrt(pi)))
        ti = 2 * (pr * ii + pim * ir)
        return tr * ir - ti * ii, tr * ii + ti * ir
    end
end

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

    Eu = _gsc_sel(is_round, f * Ua, Eu_ell)
    Ev = _gsc_sel(is_round, f * Va, Ev_ell)
    Eu = _gsc_sel(U < 0, -Eu, Eu)
    Ev = _gsc_sel(V < 0, -Ev, Ev)

    # Line density lambda(z) [C/m] times k = 1/(4 pi eps0) [V m/C]
    # (EPS_0 is in 1/(eV*m); EPS_0 * E_CHARGE is the SI permittivity in F/m)
    lam   = p.Q * exp(-dz * dz / (2 * p.sig_z * p.sig_z)) / (sqrt(T(2pi)) * p.sig_z)
    scale = T(inv(4pi * EPS_0 * E_CHARGE)) * lam

    Ex = scale * (p.cos_t * Eu - p.sin_t * Ev)
    Ey = scale * (p.sin_t * Eu + p.cos_t * Ev)
    return Ex, Ey, zero(Ex)
end

# ---------------------------------------------------------------------------
# field!
# ---------------------------------------------------------------------------

@kernel function _gsc_field_kernel!(Ex, Ey, Ez, p, xt, yt, zt, mask)
    i = @index(Global, Linear)
    if _is_included(mask, i)
        @inbounds ex, ey, ez = gaussian_sc_field(p, xt[i], yt[i], zt[i])
        @inbounds Ex[i] = ex; @inbounds Ey[i] = ey; @inbounds Ez[i] = ez
    else
        @inbounds Ex[i] = zero(eltype(Ex)); @inbounds Ey[i] = zero(eltype(Ey)); @inbounds Ez[i] = zero(eltype(Ez))
    end
end

# Scalar CPU evaluation over the index range `r`
function _gsc_field_range!(Ex, Ey, Ez, p, xt, yt, zt, mask, r)
    @inbounds for i in r
        if _is_included(mask, i)
            Ex[i], Ey[i], Ez[i] = gaussian_sc_field(p, xt[i], yt[i], zt[i])
        else
            Ex[i] = zero(eltype(Ex)); Ey[i] = zero(eltype(Ey)); Ez[i] = zero(eltype(Ez))
        end
    end
    return nothing
end

# CPU evaluation. SpaceChargeSIMDExt adds a more specific SIMD method for dense vectors.
_gsc_field_cpu!(Ex, Ey, Ez, p, xt, yt, zt, mask) =
    _gsc_field_range!(Ex, Ey, Ez, p, xt, yt, zt, mask, eachindex(xt))

"""
    field!(Ex, Ey, Ez, sc::GaussianSC, xt, yt, zt; mask=nothing)

Evaluate the field prepared by the last `solve!` at `(xt, yt, zt)`, overwriting
and returning `(Ex, Ey, Ez)` in V/m. Inactive points (`mask[i] == false`) get
zero field and their coordinates are not used. GPU arrays use a
KernelAbstractions kernel; with SIMD.jl loaded, dense CPU vectors are evaluated
SIMD lanes at a time.
"""
function field!(Ex, Ey, Ez, sc::GaussianSC, xt, yt, zt; mask=nothing)
    _gsc_check((xt, yt, zt, Ex, Ey, Ez), mask)
    sc.solved || throw(ArgumentError("call solve! before field!"))
    isempty(xt) && return (Ex, Ey, Ez)
    backend = get_backend(xt)
    if backend isa CPU
        _gsc_field_cpu!(Ex, Ey, Ez, sc.params, xt, yt, zt, mask)
    else
        _gsc_field_kernel!(backend)(Ex, Ey, Ez, sc.params, xt, yt, zt, mask; ndrange=length(xt))
    end
    return Ex, Ey, Ez
end
