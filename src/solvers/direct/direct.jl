# Direct O(N^2) space-charge solver.
#
# Exact pairwise Coulomb sum in the bunch rest frame, returned in the lab frame:
#     E'(r') = k sum_j q_j (r' - r'_j)/(|r' - r'_j|^2 + softening^2)^(3/2),   k = 1/(4 pi eps0)
#     r' = (x, y, gamma*z),   E_perp = gamma E'_perp,   E_z = E'_z
# A source at exactly the evaluation point (the particle itself when the field
# is evaluated at the particles) is excluded with a select, not a branch, so
# the sum stays branch free and vectorizes over evaluation points: SIMD lanes
# or GPU threads each loop over all sources. `softening` (rest-frame metres,
# default 0) adds Plummer softening.
#
# Cost: O(N_sources) per evaluation point; use it as a reference or for small
# bunches. solve! only stores the active sources.

"""
    DirectSCParams{T}

Parameters of a prepared `DirectSC`: Lorentz factor `gamma`, squared Plummer
softening `soft2` [m^2, rest frame] and the number of stored sources `n`.
"""
struct DirectSCParams{T<:AbstractFloat}
    gamma::T
    soft2::T
    n::Int
end

"""
    DirectSC(; T=Float64, backend=CPU(), softening=0)

Direct O(N^2) space-charge solver (exact pairwise sum, optional Plummer
softening `softening` in rest-frame metres).

`solve!(sc, x, y, z, charge, gamma; mask=nothing)` stores the active sources
(rest-frame positions and charges) on `backend`, and
`field!(Ex, Ey, Ez, sc, xt, yt, zt; mask=nothing)` evaluates the lab-frame
field in V/m at any points. A source located exactly at an evaluation point
is excluded from that point's sum (so evaluating at the particles excludes the
self-interaction).

The prepared field can also be evaluated point by point, e.g. inside a tracking
kernel, with `SpaceCharge.direct_sc_field(sc.params, sc.xs, sc.ys, sc.zs, sc.qs, x, y, z)`;
`x, y, z` may be scalars or, with SIMD.jl loaded, `SIMD.Vec` lanes.
"""
mutable struct DirectSC{T<:AbstractFloat,A<:AbstractVector{T},B}
    params::DirectSCParams{T}
    xs::A          # source x [m]
    ys::A          # source y [m]
    zs::A          # source rest-frame z = gamma*z [m]
    qs::A          # source charge [C]
    backend::B
    softening::T
    solved::Bool
end

function DirectSC(; T::Type{<:AbstractFloat}=Float64, backend=CPU(), softening::Real=0)
    T in (Float32, Float64) || throw(ArgumentError("DirectSC supports Float32 and Float64"))
    softening >= 0 || throw(ArgumentError("softening must be non-negative"))
    backend isa Union{CPU,GPU} || throw(ArgumentError("unsupported backend"))
    e = KernelAbstractions.zeros(backend, T, 0)
    return DirectSC{T,typeof(e),typeof(backend)}(DirectSCParams{T}(one(T), T(softening)^2, 0),
                                                 e, similar(e), similar(e), similar(e),
                                                 backend, T(softening), false)
end

Base.show(io::IO, sc::DirectSC{T}) where {T} =
    print(io, "DirectSC{", T, "}(", sc.params.n, " sources, softening=", sc.softening, ", ",
          sc.solved ? "solved" : "unsolved", ")")

"""
    solve!(sc::DirectSC, x, y, z, charge, gamma; mask=nothing)

Store the active particles (lab-frame positions [m], signed charges [C]) as
sources, with z converted to the rest frame. Inactive particles
(`mask[i] == false`) are dropped and may be non-finite. Throws if there is no
active particle or an active coordinate or charge is not finite.
Returns `nothing`.
"""
function solve!(sc::DirectSC{T}, x, y, z, charge, gamma; mask=nothing) where {T}
    _gsc_check((x, y, z, charge), mask)
    g = _gamma(T, gamma)

    # Keep only active sources (host side; inactive values are never read)
    xh, yh, zh, qh = Array(x), Array(y), Array(z), Array(charge)
    keep = mask === nothing ? (1:length(xh)) : findall(Array(mask))
    isempty(keep) && throw(ArgumentError("at least one active particle is required"))
    xs, ys, zs, qs = T.(xh[keep]), T.(yh[keep]), g .* T.(zh[keep]), T.(qh[keep])
    all(isfinite, xs) && all(isfinite, ys) && all(isfinite, zs) && all(isfinite, qs) ||
        throw(ArgumentError("active particle coordinates and charges must be finite"))

    n = length(xs)
    if sc.backend isa CPU
        sc.xs, sc.ys, sc.zs, sc.qs = xs, ys, zs, qs
    else
        if length(sc.xs) != n
            sc.xs = KernelAbstractions.allocate(sc.backend, T, n)
            sc.ys = KernelAbstractions.allocate(sc.backend, T, n)
            sc.zs = KernelAbstractions.allocate(sc.backend, T, n)
            sc.qs = KernelAbstractions.allocate(sc.backend, T, n)
        end
        copyto!(sc.xs, xs); copyto!(sc.ys, ys); copyto!(sc.zs, zs); copyto!(sc.qs, qs)
    end
    sc.params = DirectSCParams{T}(g, sc.softening^2, n)
    sc.solved = true
    return nothing
end

"""
    direct_sc_field(p::DirectSCParams, xs, ys, zs, qs, x, y, z) -> (Ex, Ey, Ez)

Lab-frame electric field [V/m] at one lab-frame point from the sources stored by
`solve!(::DirectSC, ...)` (`zs` in rest-frame units). Branch free; `x, y, z`
may be scalars (CPU or inside a GPU kernel) or `SIMD.Vec` lanes (requires
SIMD.jl to be loaded).
"""
@inline function direct_sc_field(p::DirectSCParams{T}, xs, ys, zs, qs, x, y, z) where {T}
    zr = p.gamma * z
    Ex = zero(zr)
    Ey = zero(zr)
    Ez = zero(zr)
    soft2 = p.soft2
    @inbounds for j in 1:p.n
        Rx = x  - xs[j]
        Ry = y  - ys[j]
        Rz = zr - zs[j]
        r2 = Rx * Rx + Ry * Ry + Rz * Rz
        s2 = r2 + soft2
        # Coincident source (self term): weight 0 by select; the unselected
        # 1/0 = Inf never reaches the sum.
        w  = _gsc_sel(r2 > 0, qs[j] / (s2 * sqrt(s2)), zero(s2))
        Ex += w * Rx
        Ey += w * Ry
        Ez += w * Rz
    end
    # Rest frame -> lab frame, times k = 1/(4 pi eps0)
    # (EPS_0 is in 1/(eV*m); EPS_0 * E_CHARGE is the SI permittivity in F/m)
    k = T(inv(4pi * EPS_0 * E_CHARGE))
    return k * p.gamma * Ex, k * p.gamma * Ey, k * Ez
end

# ---------------------------------------------------------------------------
# field!
# ---------------------------------------------------------------------------

@kernel function _direct_field_kernel!(Ex, Ey, Ez, p, xs, ys, zs, qs, xt, yt, zt, mask)
    i = @index(Global, Linear)
    if _is_included(mask, i)
        @inbounds ex, ey, ez = direct_sc_field(p, xs, ys, zs, qs, xt[i], yt[i], zt[i])
        @inbounds Ex[i] = ex; @inbounds Ey[i] = ey; @inbounds Ez[i] = ez
    else
        @inbounds Ex[i] = zero(eltype(Ex)); @inbounds Ey[i] = zero(eltype(Ey)); @inbounds Ez[i] = zero(eltype(Ez))
    end
end

# Scalar CPU evaluation over the index range `r`
function _direct_field_range!(Ex, Ey, Ez, p, xs, ys, zs, qs, xt, yt, zt, mask, r)
    @inbounds for i in r
        if _is_included(mask, i)
            Ex[i], Ey[i], Ez[i] = direct_sc_field(p, xs, ys, zs, qs, xt[i], yt[i], zt[i])
        else
            Ex[i] = zero(eltype(Ex)); Ey[i] = zero(eltype(Ey)); Ez[i] = zero(eltype(Ez))
        end
    end
    return nothing
end

# CPU evaluation. SpaceChargeSIMDExt adds a more specific SIMD method for dense vectors.
_direct_field_cpu!(Ex, Ey, Ez, p, xs, ys, zs, qs, xt, yt, zt, mask) =
    _direct_field_range!(Ex, Ey, Ez, p, xs, ys, zs, qs, xt, yt, zt, mask, eachindex(xt))

"""
    field!(Ex, Ey, Ez, sc::DirectSC, xt, yt, zt; mask=nothing)

Evaluate the exact pairwise field of the sources stored by the last `solve!` at
the lab-frame points `(xt, yt, zt)`, overwriting and returning `(Ex, Ey, Ez)`
in V/m. Inactive points (`mask[i] == false`) get zero field and their
coordinates are not used. GPU arrays use a KernelAbstractions kernel; with
SIMD.jl loaded, dense CPU vectors are evaluated SIMD lanes at a time.
"""
function field!(Ex, Ey, Ez, sc::DirectSC, xt, yt, zt; mask=nothing)
    _gsc_check((xt, yt, zt, Ex, Ey, Ez), mask)
    sc.solved || throw(ArgumentError("call solve! before field!"))
    isempty(xt) && return (Ex, Ey, Ez)
    backend = get_backend(xt)
    if backend isa CPU
        _direct_field_cpu!(Ex, Ey, Ez, sc.params, sc.xs, sc.ys, sc.zs, sc.qs, xt, yt, zt, mask)
    else
        _direct_field_kernel!(backend)(Ex, Ey, Ez, sc.params, sc.xs, sc.ys, sc.zs, sc.qs,
                                       xt, yt, zt, mask; ndrange=length(xt))
    end
    return Ex, Ey, Ez
end
