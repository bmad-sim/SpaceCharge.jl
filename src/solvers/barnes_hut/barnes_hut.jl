# Branch-free 3D Barnes-Hut space-charge solver (rest frame, fixed-depth octree).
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
# Traversal (branch free)
# -----------------------
# Every evaluation point visits the same fixed cell lists; each list has a
# fixed trip count and every per-point choice is a masked select, so SIMD lanes
# and GPU threads never diverge:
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

Branch-free 3D Barnes-Hut space-charge solver.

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
    solved::Bool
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
    return BarnesHutSC{T,Int(order),typeof(tree),typeof(backend)}(p, tree, backend, Int(max_roots), false)
end

Base.show(io::IO, sc::BarnesHutSC{T,ORDER}) where {T,ORDER} =
    print(io, "BarnesHutSC{", T, "}(depth=", sc.params.depth, ", order=", ORDER,
          ", roots=", sc.params.nrx, "x", sc.params.nry, "x", sc.params.nrz, ", ",
          sc.solved ? "solved" : "unsolved", ")")

@inline _bh_off(nroot, l) = nroot * (((1 << (3 * l)) - 1) ÷ 7)
@inline _bh_nslots(order) = order >= 3 ? 20 : 10

# ---------------------------------------------------------------------------
# Branch-free building blocks (scalar / GPU; SIMD.Vec methods in SpaceChargeSIMDExt)
# ---------------------------------------------------------------------------

@inline _bh_gather(a, idx::Integer) = @inbounds a[idx]
@inline _bh_floor_int(x::AbstractFloat) = unsafe_trunc(Int, floor(x))
@inline _bh_float(c::Integer, ::Type{T}) where {T} = T(c)
@inline _bh_clampi(c, hi) = min(max(c, 0), hi)

# Field per unit k of one cell's multipole expansion at R = r - c (unmasked)
@inline function _bh_multipole(tree, cell, ncell, Rx, Ry, Rz, ::Val{ORDER}, ::Type{T}) where {ORDER,T}
    r2   = Rx * Rx + Ry * Ry + Rz * Rz + floatmin(T)
    inv2 = 1 / r2
    inv3 = inv2 / sqrt(r2)

    Q  = _bh_gather(tree, cell)
    Ex = Q * Rx * inv3
    Ey = Q * Ry * inv3
    Ez = Q * Rz * inv3

    if ORDER >= 1   # compile-time constant: no runtime branch
        inv5 = inv3 * inv2
        Dx = _bh_gather(tree,     ncell + cell)
        Dy = _bh_gather(tree, 2 * ncell + cell)
        Dz = _bh_gather(tree, 3 * ncell + cell)
        DR = Dx * Rx + Dy * Ry + Dz * Rz
        Ex += 3 * Rx * DR * inv5 - Dx * inv3
        Ey += 3 * Ry * DR * inv5 - Dy * inv3
        Ez += 3 * Rz * DR * inv5 - Dz * inv3
    end

    if ORDER >= 2
        inv7 = inv5 * inv2
        Mxx = _bh_gather(tree, 4 * ncell + cell)
        Myy = _bh_gather(tree, 5 * ncell + cell)
        Mzz = _bh_gather(tree, 6 * ncell + cell)
        Mxy = _bh_gather(tree, 7 * ncell + cell)
        Mxz = _bh_gather(tree, 8 * ncell + cell)
        Myz = _bh_gather(tree, 9 * ncell + cell)
        MRx = Mxx * Rx + Mxy * Ry + Mxz * Rz
        MRy = Mxy * Rx + Myy * Ry + Myz * Rz
        MRz = Mxz * Rx + Myz * Ry + Mzz * Rz
        RMR = Rx * MRx + Ry * MRy + Rz * MRz
        trM = Mxx + Myy + Mzz
        # E_a += 1/2 [15 R_a RMR/r^7 - 3 (R_a trM + 2 (MR)_a)/r^5]
        Ex += T(7.5) * Rx * RMR * inv7 - T(1.5) * (Rx * trM + 2 * MRx) * inv5
        Ey += T(7.5) * Ry * RMR * inv7 - T(1.5) * (Ry * trM + 2 * MRy) * inv5
        Ez += T(7.5) * Rz * RMR * inv7 - T(1.5) * (Rz * trM + 2 * MRz) * inv5
    end

    if ORDER >= 3
        inv9 = inv7 * inv2
        Oxxx = _bh_gather(tree, 10 * ncell + cell)
        Oyyy = _bh_gather(tree, 11 * ncell + cell)
        Ozzz = _bh_gather(tree, 12 * ncell + cell)
        Oxxy = _bh_gather(tree, 13 * ncell + cell)
        Oxxz = _bh_gather(tree, 14 * ncell + cell)
        Oxyy = _bh_gather(tree, 15 * ncell + cell)
        Oyyz = _bh_gather(tree, 16 * ncell + cell)
        Oxzz = _bh_gather(tree, 17 * ncell + cell)
        Oyzz = _bh_gather(tree, 18 * ncell + cell)
        Oxyz = _bh_gather(tree, 19 * ncell + cell)
        xx = Rx * Rx; yy = Ry * Ry; zz = Rz * Rz
        xy = Rx * Ry; xz = Rx * Rz; yz = Ry * Rz
        # (O.R.R)_a = O_abc R_b R_c
        ORRx = Oxxx * xx + Oxyy * yy + Oxzz * zz + 2 * (Oxxy * xy + Oxxz * xz + Oxyz * yz)
        ORRy = Oxxy * xx + Oyyy * yy + Oyzz * zz + 2 * (Oxyy * xy + Oxyz * xz + Oyyz * yz)
        ORRz = Oxxz * xx + Oyyz * yy + Ozzz * zz + 2 * (Oxyz * xy + Oxzz * xz + Oyzz * yz)
        ORRR = Rx * ORRx + Ry * ORRy + Rz * ORRz
        # trace vector t_a = O_abb
        tx = Oxxx + Oxyy + Oxzz
        ty = Oxxy + Oyyy + Oyzz
        tz = Oxxz + Oyyz + Ozzz
        tR = tx * Rx + ty * Ry + tz * Rz
        # E_a += 1/6 [105 R_a ORRR/r^9 - 45 ((ORR)_a + R_a tR)/r^7 + 9 t_a/r^5]
        Ex += T(17.5) * Rx * ORRR * inv9 - T(7.5) * (ORRx + Rx * tR) * inv7 + T(1.5) * tx * inv5
        Ey += T(17.5) * Ry * ORRR * inv9 - T(7.5) * (ORRy + Ry * tR) * inv7 + T(1.5) * ty * inv5
        Ez += T(17.5) * Rz * ORRR * inv9 - T(7.5) * (ORRz + Rz * tR) * inv7 + T(1.5) * tz * inv5
    end

    return Ex, Ey, Ez
end

"""
    barnes_hut_sc_field(p::BarnesHutSCParams, tree, x, y, z) -> (Ex, Ey, Ez)

Lab-frame electric field [V/m] at one lab-frame point from a tree prepared by
`solve!(::BarnesHutSC, ...)`. Branch free; `x, y, z` may be scalars (CPU or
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
        Ex += _gsc_sel(far, fx, zero(fx))
        Ey += _gsc_sel(far, fy, zero(fy))
        Ez += _gsc_sel(far, fz, zero(fz))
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

            cxc  = _bh_clampi(cx, NX - 1)
            cyc  = _bh_clampi(cy, NY - 1)
            czc  = _bh_clampi(cz, NZ - 1)
            cell = off + (czc * NY + cyc) * NX + cxc + 1

            Rx = x  - (x0 + (_bh_float(cxc, T) + half) * hl)
            Ry = y  - (y0 + (_bh_float(cyc, T) + half) * hl)
            Rz = zr - (z0 + (_bh_float(czc, T) + half) * hl)
            fx, fy, fz = _bh_multipole(tree, cell, ncell, Rx, Ry, Rz, order, T)
            Ex += _gsc_sel(use, fx, zero(fx))
            Ey += _gsc_sel(use, fy, zero(fy))
            Ez += _gsc_sel(use, fz, zero(fz))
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
        Qs  = _gsc_sel(Q == 0, zero(Q) + 1, Q)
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

        Ex += _gsc_sel(inb, fac * Rx, zero(Rx))
        Ey += _gsc_sel(inb, fac * Ry, zero(Ry))
        Ez += _gsc_sel(inb, fac * Rz, zero(Rz))
    end

    # Rest frame -> lab frame, times k = 1/(4 pi eps0)
    # (EPS_0 is in 1/(eV*m); EPS_0 * E_CHARGE is the SI permittivity in F/m)
    k = T(inv(4pi * EPS_0 * E_CHARGE))
    return k * p.gamma * Ex, k * p.gamma * Ey, k * Ez
end

# ---------------------------------------------------------------------------
# solve!
# ---------------------------------------------------------------------------

"""
    solve!(sc::BarnesHutSC, x, y, z, charge, gamma; mask=nothing)

Build the root grid and octree moments from the active particles (lab-frame
positions [m], signed charges [C]). Inactive particles (`mask[i] == false`) are
skipped and may be non-finite. The tree is built on the host and copied to the
solver's backend. Throws if there is no active particle or an active
coordinate or charge is not finite. Returns `nothing`.
"""
function solve!(sc::BarnesHutSC{T,ORDER}, x, y, z, charge, gamma; mask=nothing) where {T,ORDER}
    _gsc_check((x, y, z, charge), mask)
    g = _gamma(T, gamma)

    # Host copies; rest-frame z
    xs = Array{T}(Array(x))
    ys = Array{T}(Array(y))
    zs = Array{T}(Array(z))
    qs = Array{T}(Array(charge))
    act = mask === nothing ? trues(length(xs)) : Array{Bool}(Array(mask))
    any(act) || throw(ArgumentError("at least one active particle is required"))
    @inbounds for j in eachindex(xs)
        act[j] || continue
        (isfinite(xs[j]) && isfinite(ys[j]) && isfinite(zs[j]) && isfinite(qs[j])) ||
            throw(ArgumentError("active particle coordinates and charges must be finite"))
        zs[j] *= g
    end

    # Cubic root grid covering the active particles
    xmin, xmax = extrema(view(xs, act))
    ymin, ymax = extrema(view(ys, act))
    zmin, zmax = extrema(view(zs, act))
    ext  = (xmax - xmin, ymax - ymin, zmax - zmin) .* (1 + T(1e-6))
    emax = max(maximum(ext), eps(T))
    h0   = max(minimum(e -> e > 0 ? e : emax, ext), emax / sc.max_roots)
    nr(h) = map(e -> max(1, ceil(Int, e / h)), ext)
    while prod(nr(h0)) > sc.max_roots
        h0 *= T(1.1)
    end
    nrx, nry, nrz = nr(h0)
    x0 = (xmin + xmax) / 2 - nrx * h0 / 2
    y0 = (ymin + ymax) / 2 - nry * h0 / 2
    z0 = (zmin + zmax) / 2 - nrz * h0 / 2

    D     = sc.params.depth
    nroot = nrx * nry * nrz
    hD    = h0 / (1 << D)
    NXD, NYD, NZD = nrx << D, nry << D, nrz << D
    ncell = _bh_off(nroot, D + 1)
    ns    = _bh_nslots(ORDER)
    tree  = zeros(T, ns * ncell)

    # Accumulate moments directly at every level (O(N*D), no M2M needed)
    half = T(1 / 2)
    @inbounds for j in eachindex(xs)
        (act[j] && qs[j] != 0) || continue
        qj  = qs[j]
        ixD = clamp(_bh_floor_int((xs[j] - x0) / hD), 0, NXD - 1)
        iyD = clamp(_bh_floor_int((ys[j] - y0) / hD), 0, NYD - 1)
        izD = clamp(_bh_floor_int((zs[j] - z0) / hD), 0, NZD - 1)
        for l in 0:D
            hl = h0 / (1 << l)
            NX, NY = nrx << l, nry << l
            ix, iy, iz = ixD >> (D - l), iyD >> (D - l), izD >> (D - l)
            cell = _bh_off(nroot, l) + (iz * NY + iy) * NX + ix + 1
            sx = xs[j] - (x0 + (T(ix) + half) * hl)
            sy = ys[j] - (y0 + (T(iy) + half) * hl)
            sz = zs[j] - (z0 + (T(iz) + half) * hl)
            m = (one(T), sx, sy, sz, sx * sx, sy * sy, sz * sz, sx * sy, sx * sz, sy * sz)
            for s in 1:10
                tree[(s - 1) * ncell + cell] += qj * m[s]
            end
            if ns == 20
                o = (sx * sx * sx, sy * sy * sy, sz * sz * sz, sx * sx * sy, sx * sx * sz,
                     sx * sy * sy, sy * sy * sz, sx * sz * sz, sy * sz * sz, sx * sy * sz)
                for s in 1:10
                    tree[(s + 9) * ncell + cell] += qj * o[s]
                end
            end
        end
    end

    # Move the tree to the solver's backend, reusing storage when the size matches
    if sc.backend isa CPU
        sc.tree = tree
    else
        if length(sc.tree) != length(tree)
            sc.tree = KernelAbstractions.allocate(sc.backend, T, length(tree))
        end
        copyto!(sc.tree, tree)
    end
    sc.params = BarnesHutSCParams{T,ORDER}(x0, y0, z0, h0, nrx, nry, nrz, D, ncell, g, sc.params.softening_fraction)
    sc.solved = true
    return nothing
end

# ---------------------------------------------------------------------------
# field!
# ---------------------------------------------------------------------------

@kernel function _bh_field_kernel!(Ex, Ey, Ez, p, tree, xt, yt, zt, mask)
    i = @index(Global, Linear)
    if _is_included(mask, i)
        @inbounds ex, ey, ez = barnes_hut_sc_field(p, tree, xt[i], yt[i], zt[i])
        @inbounds Ex[i] = ex; @inbounds Ey[i] = ey; @inbounds Ez[i] = ez
    else
        @inbounds Ex[i] = zero(eltype(Ex)); @inbounds Ey[i] = zero(eltype(Ey)); @inbounds Ez[i] = zero(eltype(Ez))
    end
end

# Scalar CPU evaluation over the index range `r`
function _bh_field_range!(Ex, Ey, Ez, p, tree, xt, yt, zt, mask, r)
    @inbounds for i in r
        if _is_included(mask, i)
            Ex[i], Ey[i], Ez[i] = barnes_hut_sc_field(p, tree, xt[i], yt[i], zt[i])
        else
            Ex[i] = zero(eltype(Ex)); Ey[i] = zero(eltype(Ey)); Ez[i] = zero(eltype(Ez))
        end
    end
    return nothing
end

# CPU evaluation. SpaceChargeSIMDExt adds a more specific SIMD method for dense vectors.
_bh_field_cpu!(Ex, Ey, Ez, p, tree, xt, yt, zt, mask) =
    _bh_field_range!(Ex, Ey, Ez, p, tree, xt, yt, zt, mask, eachindex(xt))

"""
    field!(Ex, Ey, Ez, sc::BarnesHutSC, xt, yt, zt; mask=nothing)

Evaluate the field prepared by the last `solve!` at the lab-frame points
`(xt, yt, zt)`, overwriting and returning `(Ex, Ey, Ez)` in V/m. Inactive
points (`mask[i] == false`) get zero field and their coordinates are not used.
GPU arrays use a KernelAbstractions kernel; with SIMD.jl loaded, dense CPU
vectors are evaluated SIMD lanes at a time.
"""
function field!(Ex, Ey, Ez, sc::BarnesHutSC, xt, yt, zt; mask=nothing)
    _gsc_check((xt, yt, zt, Ex, Ey, Ez), mask)
    sc.solved || throw(ArgumentError("call solve! before field!"))
    isempty(xt) && return (Ex, Ey, Ez)
    backend = get_backend(xt)
    if backend isa CPU
        _bh_field_cpu!(Ex, Ey, Ez, sc.params, sc.tree, xt, yt, zt, mask)
    else
        _bh_field_kernel!(backend)(Ex, Ey, Ez, sc.params, sc.tree, xt, yt, zt, mask; ndrange=length(xt))
    end
    return Ex, Ey, Ez
end
