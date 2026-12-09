# All solvers use SI fields. EPS_0 is expressed in 1/(eV*m).
@inline _coulomb_constant(::Type{T}) where T = T(inv(4pi * EPS_0 * E_CHARGE))

@inline _is_included(::Nothing, i) = true
@inline _is_included(mask, i) = @inbounds mask[i]

# The SIMD extension supplies the lane-wise overload.
@inline _select(m::Bool, a, b) = ifelse(m, a, b)

# Free-space field for a signed longitudinal velocity, scale = beta/c.
@inline _magnetic_field(ex, ey, scale) = (-scale * ey, scale * ex, zero(ex))

# Keep the source order and take private copies so a solve freezes its inputs.
function _active_sources(x, y, z, q, mask)
    if mask === nothing
        return copy(x), copy(y), copy(z), copy(q)
    end
    # Building the index list on the host avoids a device scan and a
    # synchronization for its length on small direct-summation problems.
    keep = if get_backend(mask) isa CPU
        findall(mask)
    else
        indices = findall(Array(mask))
        copyto!(similar(mask, Int, length(indices)), indices)
    end
    @inbounds return x[keep], y[keep], z[keep], q[keep]
end
