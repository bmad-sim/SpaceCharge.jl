# 3D Barnes-Hut space-charge solver (rest frame, fixed-depth octree).
#
# Physics
# -------
# The field is computed electrostatically in the bunch rest frame from the
# rest-frame positions r' = (x, y, gamma*z) and returned in the lab frame:
#     E'(r') = k sum_j q_j (r' - r'_j)/|r' - r'_j|^3,   k = 1/(4 pi eps0)
#     E_perp = gamma E'_perp,  E_z = E'_z
# No assumption is made about the distribution's shape.
#
# Tree
# ----
# Rest-frame bunches can be very elongated (gamma*sigma_z >> sigma_x), and
# multipole expansions need roughly cubic cells. The top level is therefore a
# grid of nrx x nry x nrz cubic ROOT cells of side h0 covering the bunch, and
# each root is refined as a complete octree of depth D. At level l the whole
# tree is a global (nrx 2^l) x (nry 2^l) x (nrz 2^l) grid of cubes of side
# h0/2^l. Each cell stores Cartesian charge moments about its geometric centre
# c (s = r'_j - c), so centres never need storing:
#     slot 1      Q    = sum q
#     slots 2-4   D_a  = sum q s_a                    (dipole)
#     slots 5-10  M_ab = sum q s_a s_b               xx yy zz xy xz yz
#     slots 11-20 O_abc = sum q s_a s_b s_c          xxx yyy zzz xxy xxz xyy yyz xzz yzz xyz
# Slots 1-10 are always stored (the near field needs them); slots 11-20 only
# when ORDER == 3. Slot s of cell c is at tree[(s-1)*ncell + c].
# Cell numbering at level l: off(l) + (iz*NY + iy)*NX + ix + 1 with
# NX = nrx 2^l etc. and off(l) = nroot*(8^l - 1)/7.
#
# Traversal
# ---------
# SIMD lanes and GPU threads traverse fixed lists with masked selects.
# Scalar CPU evaluation can skip excluded cells before computing moments.
#   level 0   : every root cell outside the 3x3x3 roots around the point's root
#   level 1..D: the FMM interaction list: children of the parent's 3x3x3
#               neighbours that are not in the point's own 3x3x3 neighbourhood
#               (a fixed 6x6x6 block, masked; <= 189 cells)
#   near      : the 3x3x3 leaf cells around the point (its own included), each
#               a Plummer-softened charge at the cell's centre of charge with
#               softening max(cell rms size, softening_fraction*h_leaf)
# The far lists use the multipole expansion to order ORDER (0 monopole ...
# 3 octupole). Its convergence ratio is <= (sqrt(3)/2 h)/(1.5 h) ~ 0.58.
# All lists together tile the box exactly once.
#
# Cost per point ~ nroot + 216*D far cells + 27 near cells, independent of the
# number of particles; building the tree is O(N*D).

"""
    BarnesHutSCParams{T,ORDER}

Geometry of the tree prepared by `solve!(::BarnesHutSC, ...)`: the corner
`(x0, y0, z0)` of the rest-frame box [m] (z0 is in rest-frame units,
i.e. already multiplied by gamma), root cell side `h0`, root grid
`nrx x nry x nrz`, octree depth, number of cells per moment slot `ncell`, the
Lorentz factor `gamma`, and the near-field softening `softening_fraction` (in leaf sizes).
The far-field multipole order `ORDER` is a type parameter.
"""
struct BarnesHutSCParams{T<:AbstractFloat,ORDER}
    x0::T
    y0::T
    z0::T
    h0::T
    nrx::Int
    nry::Int
    nrz::Int
    depth::Int
    ncell::Int
    gamma::T
    softening_fraction::T
end

"""
    BarnesHutSC(; T=Float64, backend=CPU(), depth=3, order=2, max_roots=64, softening_fraction=0.5)

3D Barnes-Hut space-charge solver.

- `depth`     : octree depth under each root cell (8^depth leaves per root)
- `order`     : multipole order of the far field, 0..3
- `max_roots` : maximum number of cubic root cells (sets the root size)
- `softening_fraction`      : minimum near-field softening, in units of the leaf size

`solve!(sc, x, y, z, charge, gamma; mask=nothing)` builds the tree (on the host,
then copied to `backend`), and `field!(Ex, Ey, Ez, sc, xt, yt, zt; mask=nothing)`
evaluates the lab-frame field in V/m. Evaluation points should lie inside the
box spanned by the particles of the last `solve!` (points outside are clamped
to the nearest leaf and are only approximate).

The prepared field can also be evaluated point by point, e.g. inside a tracking
kernel, with `SpaceCharge.barnes_hut_sc_field(sc.params, sc.tree, x, y, z)`;
`x, y, z` may be scalars or, with SIMD.jl loaded, `SIMD.Vec` lanes.
"""
mutable struct BarnesHutSC{T<:AbstractFloat,ORDER,A<:AbstractVector{T},B}
    params::BarnesHutSCParams{T,ORDER}
    tree::A
    backend::B
    max_roots::Int
end

function BarnesHutSC(; T::Type{<:AbstractFloat}=Float64, backend=CPU(), depth::Integer=3,
                     order::Integer=2, max_roots::Integer=64, softening_fraction::Real=0.5)
    T in (Float32, Float64) || throw(ArgumentError("BarnesHutSC supports Float32 and Float64"))
    depth >= 1      || throw(ArgumentError("depth must be >= 1"))
    0 <= order <= 3 || throw(ArgumentError("order must be 0..3"))
    max_roots >= 1  || throw(ArgumentError("max_roots must be >= 1"))
    softening_fraction > 0        || throw(ArgumentError("softening_fraction must be positive"))
    backend isa Union{CPU,GPU} || throw(ArgumentError("unsupported backend"))
    p = BarnesHutSCParams{T,Int(order)}(zero(T), zero(T), zero(T), one(T), 1, 1, 1,
                                        Int(depth), 0, one(T), T(softening_fraction))
    tree = KernelAbstractions.zeros(backend, T, 0)
    return BarnesHutSC{T,Int(order),typeof(tree),typeof(backend)}(p, tree, backend, Int(max_roots))
end

Base.show(io::IO, sc::BarnesHutSC{T,ORDER}) where {T,ORDER} =
    print(io, "BarnesHutSC{", T, "}(depth=", sc.params.depth, ", order=", ORDER,
          ", roots=", sc.params.nrx, "x", sc.params.nry, "x", sc.params.nrz, ")")

include("tree.jl")
include("multipole.jl")

# ---------------------------------------------------------------------------
# Branch-free building blocks (scalar / GPU; SIMD.Vec methods in SpaceChargeSIMDExt)
# ---------------------------------------------------------------------------

@inline _bh_gather(a, idx::Integer) = @inbounds a[idx]
@inline _bh_floor_int(x::AbstractFloat) = unsafe_trunc(Int, floor(x))
@inline _bh_float(c::Integer, ::Type{T}) where {T} = T(c)
@inline _bh_clampi(c, hi) = min(max(c, 0), hi)

"""
    barnes_hut_sc_field(p::BarnesHutSCParams, tree, x, y, z) -> (Ex, Ey, Ez)

Lab-frame electric field [V/m] at one lab-frame point from a tree prepared by
`solve!(::BarnesHutSC, ...)`. `x, y, z` may be scalars (CPU or
inside a GPU kernel) or `SIMD.Vec` lanes (requires SIMD.jl to be loaded).
"""
@inline function barnes_hut_sc_field(p::BarnesHutSCParams{T,ORDER}, tree, x, y, z) where {T,ORDER}
    order = Val(ORDER)
    half  = T(1 / 2)
    zr = p.gamma * z               # rest-frame longitudinal position
    D  = p.depth
    ncell = p.ncell
    nrx, nry, nrz = p.nrx, p.nry, p.nrz
    x0, y0, z0, h0 = p.x0, p.y0, p.z0, p.h0

    # Leaf cell of this point (same formula as the tree build)
    hD  = h0 / (1 << D)
    NXD = nrx << D
    NYD = nry << D
    NZD = nrz << D
    ixD = _bh_clampi(_bh_floor_int((x  - x0) / hD), NXD - 1)
    iyD = _bh_clampi(_bh_floor_int((y  - y0) / hD), NYD - 1)
    izD = _bh_clampi(_bh_floor_int((zr - z0) / hD), NZD - 1)

    Ex = zero(zr)
    Ey = zero(zr)
    Ez = zero(zr)

    # ---- Level 0: all root cells outside the 3x3x3 root neighbourhood ----
    ixr = ixD >> D
    iyr = iyD >> D
    izr = izD >> D
    for rz in 0:nrz-1, ry in 0:nry-1, rx in 0:nrx-1
        far  = (abs(rx - ixr) > 1) | (abs(ry - iyr) > 1) | (abs(rz - izr) > 1)
        cell = (rz * nry + ry) * nrx + rx + 1
        Rx = x  - (x0 + (T(rx) + half) * h0)
        Ry = y  - (y0 + (T(ry) + half) * h0)
        Rz = zr - (z0 + (T(rz) + half) * h0)
        fx, fy, fz = _bh_multipole(tree, cell, ncell, Rx, Ry, Rz, order, T)
        # Masked-out cells may be singular: select, don't multiply
        Ex += _select(far, fx, zero(fx))
        Ey += _select(far, fy, zero(fy))
        Ez += _select(far, fz, zero(fz))
    end

    # ---- Levels 1..D: fixed 6x6x6 interaction blocks ----
    nroot = nrx * nry * nrz
    for l in 1:D
        hl  = h0 / (1 << l)
        NX  = nrx << l
        NY  = nry << l
        NZ  = nrz << l
        off = _bh_off(nroot, l)
        sh  = D - l
        ix  = ixD >> sh
        iy  = iyD >> sh
        iz  = izD >> sh
        # first child of the parent's lower neighbour along each axis
        bx = ((ix >> 1) << 1) - 2
        by = ((iy >> 1) << 1) - 2
        bz = ((iz >> 1) << 1) - 2
        for oz in 0:5, oy in 0:5, ox in 0:5
            cx = bx + ox
            cy = by + oy
            cz = bz + oz
            inb = (cx >= 0) & (cx < NX) & (cy >= 0) & (cy < NY) & (cz >= 0) & (cz < NZ)
            far = (abs(cx - ix) > 1) | (abs(cy - iy) > 1) | (abs(cz - iz) > 1)
            use = inb & far
            # SIMD masks are vectors. Only skip work for a scalar CPU point.
            tree isa Array && use === false && continue

            cxc  = _bh_clampi(cx, NX - 1)
            cyc  = _bh_clampi(cy, NY - 1)
            czc  = _bh_clampi(cz, NZ - 1)
            cell = off + (czc * NY + cyc) * NX + cxc + 1

            Rx = x  - (x0 + (_bh_float(cxc, T) + half) * hl)
            Ry = y  - (y0 + (_bh_float(cyc, T) + half) * hl)
            Rz = zr - (z0 + (_bh_float(czc, T) + half) * hl)
            fx, fy, fz = _bh_multipole(tree, cell, ncell, Rx, Ry, Rz, order, T)
            Ex += _select(use, fx, zero(fx))
            Ey += _select(use, fy, zero(fy))
            Ez += _select(use, fz, zero(fz))
        end
    end

    # ---- Near field: 3x3x3 leaf cells as Plummer-softened charges ----
    offD   = _bh_off(nroot, D)
    floor2 = (p.softening_fraction * hD)^2
    for oz in -1:1, oy in -1:1, ox in -1:1
        cx = ixD + ox
        cy = iyD + oy
        cz = izD + oz
        inb = (cx >= 0) & (cx < NXD) & (cy >= 0) & (cy < NYD) & (cz >= 0) & (cz < NZD)

        cxc  = _bh_clampi(cx, NXD - 1)
        cyc  = _bh_clampi(cy, NYD - 1)
        czc  = _bh_clampi(cz, NZD - 1)
        cell = offD + (czc * NYD + cyc) * NXD + cxc + 1

        Q   = _bh_gather(tree, cell)
        # All moments vanish with Q; dividing by 1 there keeps the cell finite.
        # Signed charge is fine as long as a cell's charges share one sign.
        Qs  = _select(Q == 0, zero(Q) + 1, Q)
        mx  = _bh_gather(tree,     ncell + cell) / Qs     # centre of charge - cell centre
        my  = _bh_gather(tree, 2 * ncell + cell) / Qs
        mz  = _bh_gather(tree, 3 * ncell + cell) / Qs
        trM = (_bh_gather(tree, 4 * ncell + cell) + _bh_gather(tree, 5 * ncell + cell) +
               _bh_gather(tree, 6 * ncell + cell)) / Qs
        eps2 = max((trM - (mx * mx + my * my + mz * mz)) / 3, floor2)   # per-axis variance

        Rx = x  - (x0 + (_bh_float(cxc, T) + half) * hD + mx)
        Ry = y  - (y0 + (_bh_float(cyc, T) + half) * hD + my)
        Rz = zr - (z0 + (_bh_float(czc, T) + half) * hD + mz)
        s2  = Rx * Rx + Ry * Ry + Rz * Rz + eps2
        fac = Q / (s2 * sqrt(s2))

        Ex += _select(inb, fac * Rx, zero(Rx))
        Ey += _select(inb, fac * Ry, zero(Ry))
        Ez += _select(inb, fac * Rz, zero(Rz))
    end

    # Rest frame -> lab frame, times k = 1/(4 pi eps0)
    k = _coulomb_constant(T)
    return k * p.gamma * Ex, k * p.gamma * Ey, k * Ez
end

# ---------------------------------------------------------------------------
# field!
# ---------------------------------------------------------------------------

@inline function _bh_field_row!(Ex, Ey, Ez, B, scale, p, tree, xt, yt, zt, mask, i)
    @inbounds begin
        if _is_included(mask, i)
            ex, ey, ez = barnes_hut_sc_field(p, tree, xt[i], yt[i], zt[i])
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

@kernel function _bh_field_kernel!(Ex, Ey, Ez, B, scale, p, tree, xt, yt, zt, mask)
    i = @index(Global, Linear)
    _bh_field_row!(Ex, Ey, Ez, B, scale, p, tree, xt, yt, zt, mask, i)
end

function _bh_field_range!(Ex, Ey, Ez, B, scale, p, tree, xt, yt, zt, mask, r)
    for i in r
        _bh_field_row!(Ex, Ey, Ez, B, scale, p, tree, xt, yt, zt, mask, i)
    end
    return nothing
end

# SpaceChargeSIMDExt specializes this method for dense vectors.
_bh_field_cpu!(Ex, Ey, Ez, B, scale, p, tree, xt, yt, zt, mask) =
    _bh_field_range!(Ex, Ey, Ez, B, scale, p, tree, xt, yt, zt, mask, eachindex(xt))

function _bh_field!(Ex, Ey, Ez, B, scale, sc, xt, yt, zt, mask)
    isempty(xt) && return nothing
    backend = get_backend(xt)
    if backend isa CPU
        _bh_field_cpu!(Ex, Ey, Ez, B, scale, sc.params, sc.tree, xt, yt, zt, mask)
    else
        _bh_field_kernel!(backend)(Ex, Ey, Ez, B, scale, sc.params, sc.tree,
                                      xt, yt, zt, mask; ndrange=length(xt))
    end
    return nothing
end

function field!(Ex, Ey, Ez, sc::BarnesHutSC, xt, yt, zt; mask=nothing)
    _bh_field!(Ex, Ey, Ez, nothing, nothing, sc, xt, yt, zt, mask)
    return Ex, Ey, Ez
end

function field!(Ex, Ey, Ez, Bx, By, Bz, sc::BarnesHutSC{T}, xt, yt, zt, beta; mask=nothing) where T
    scale = T(beta) / T(C_LIGHT)
    _bh_field!(Ex, Ey, Ez, (Bx, By, Bz), scale, sc, xt, yt, zt, mask)
    return Ex, Ey, Ez, Bx, By, Bz
end
