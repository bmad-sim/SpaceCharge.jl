@inline _bh_off(nroot, l) = nroot * (((1 << (3 * l)) - 1) ÷ 7)
@inline _bh_nslots(order) = order >= 3 ? 20 : 10

# ---------------------------------------------------------------------------
# solve!
# ---------------------------------------------------------------------------

_tree_sources(::CPU, x, y, z, q, mask) = _active_sources(x, y, z, q, mask)

# The tree is built on the host. Stage all four columns in one transfer
# without reading the coordinates or charge of inactive particles.
@kernel function _pack_tree_sources!(data, x, y, z, q, mask)
    i = @index(Global, Linear)
    @inbounds if _is_included(mask, i)
        data[i, 1] = x[i]
        data[i, 2] = y[i]
        data[i, 3] = z[i]
        data[i, 4] = q[i]
    end
end

function _tree_sources(backend::GPU, x, y, z, q, mask)
    data = similar(x, length(x), 4)
    _pack_tree_sources!(backend)(data, x, y, z, q, mask; ndrange=length(x))
    keep = mask === nothing ? eachindex(x) : findall(Array(mask))
    host = Array(data)
    return ntuple(j -> host[keep, j], 4)
end

"""
    solve!(sc::BarnesHutSC, x, y, z, charge, gamma; mask=nothing)

Build the root grid and octree moments from the active particles (lab-frame
positions [m], signed charges [C]). Inactive particles (`mask[i] == false`) are
skipped and may be non-finite. The tree is built on the host and copied to the
solver's backend. Returns `nothing`.
"""
function solve!(sc::BarnesHutSC{T,ORDER}, x, y, z, charge, gamma; mask=nothing) where {T,ORDER}
    g = T(gamma)

    # Build on the host from active particles in the rest frame.
    xs, ys, zs, qs = _tree_sources(sc.backend, x, y, z, charge, mask)
    zs .*= g

    # Cubic root grid covering the active particles
    xmin, xmax = extrema(xs)
    ymin, ymax = extrema(ys)
    zmin, zmax = extrema(zs)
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
        iszero(qs[j]) && continue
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
    return nothing
end
