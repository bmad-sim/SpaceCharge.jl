# Evaluate the same eight-corner integral of 1/r, term by term. First
# difference each y*z*log(r+x) along x, and resolve each y,z difference of
# atan(y*z/(x*r)) as the solid angle of its face. The three cyclic terms
# give the original prism integral after division by the box volume.
#
# A finite difference carries the value at each endpoint and their difference.
# Propagate the difference using exact identities before rounding away the
# small change. Nest this representation for two different coordinate axes.
struct _CellDifference{T}
    lo::T
    hi::T
    d::T
end

_constant_endpoints(x) = _CellDifference(x, x, zero(x))
Base.zero(a::_CellDifference) = _constant_endpoints(zero(a.lo))
Base.:+(a::_CellDifference, b::_CellDifference) = _CellDifference(a.lo+b.lo, a.hi+b.hi, a.d+b.d)
Base.:+(a::Real, b::_CellDifference) = _CellDifference(a+b.lo, a+b.hi, b.d)
Base.:+(a::_CellDifference, b::Real) = b+a
Base.:-(a::_CellDifference, b::_CellDifference) = _CellDifference(a.lo-b.lo, a.hi-b.hi, a.d-b.d)
Base.:-(a::Real, b::_CellDifference) = a+(-b)
Base.:-(a::_CellDifference) = _CellDifference(-a.lo, -a.hi, -a.d)
Base.:*(a::Real, b::_CellDifference) = _CellDifference(a*b.lo, a*b.hi, a*b.d)
Base.:*(a::_CellDifference, b::Real) = b*a
# u1*v1 - u0*v0 = (u1-u0)*v1 + u0*(v1-v0).
Base.:*(a::_CellDifference, b::_CellDifference) = _CellDifference(a.lo*b.lo, a.hi*b.hi, a.d*b.hi+a.lo*b.d)

@inline function Base.:/(a::_CellDifference, b::_CellDifference)
    left = a.lo/b.lo
    return _CellDifference(left, a.hi/b.hi, (a.d-left*b.d)/b.hi)
end

Base.:/(a::_CellDifference, b::Real) = _CellDifference(a.lo/b, a.hi/b, a.d/b)

@inline function Base.:/(a::Real, b::_CellDifference)
    left = a/b.lo
    return _CellDifference(left, a/b.hi, -left*b.d/b.hi)
end

_lower_endpoint(x) = x
_lower_endpoint(x::_CellDifference) = _lower_endpoint(x.lo)
_log1p_difference(x, math) = math.log1p(x)

@inline function _log1p_difference(x::_CellDifference, math)
    # Evaluate log((1+hi)/(1+lo)) with log1p. Use its reciprocal for
    # decreasing arguments to avoid rounding the log1p argument to -1.
    d = if _lower_endpoint(x.d) < 0
        -_log1p_difference(-x.d/(1+x.hi), math)
    else
        _log1p_difference(x.d/(1+x.lo), math)
    end
    return _CellDifference(_log1p_difference(x.lo, math), _log1p_difference(x.hi, math), d)
end

@inline function _atan_difference(x::_CellDifference)
    return _CellDifference(atan(x.lo), atan(x.hi), atan(x.d/(1+x.lo*x.hi)))
end

# The derivative-free radius identity is delta_y r = hy*(2y+hy)/(r1+r0).
# Its numerator is independent of z. Differencing the reciprocal denominator
# gives the mixed y, z difference, using the same four radii as the angle.
@inline function _face_radii(face, y, z, hy, hz)
    r0, r1, r2, r3 = face
    dy0 = hy*((2y+hy)/(r0+r1))
    dy1 = hy*((2y+hy)/(r3+r2))
    dz0 = hz*((2z+hz)/(r0+r3))
    dz1 = hz*((2z+hz)/(r1+r2))
    mixed = -dy0*((dz0+dz1)/(r3+r2))
    return _CellDifference(_CellDifference(r0, r1, dy0), _CellDifference(r3, r2, dy1),
                           _CellDifference(dz0, dz1, mixed))
end

@inline function _potential_log_integral(x, y, z, hx, hy, hz, low, high, math)
    # Delta_x log(r+x) = log1p(hx*(1+(2x+hx)/(r1+r0))/(r0+x)).
    Y = _constant_endpoints(_CellDifference(y, y+hy, hy))
    Z = _CellDifference(_constant_endpoints(z), _constant_endpoints(z+hz), _constant_endpoints(hz))
    r0 = _face_radii(low, y, z, hy, hz)
    r1 = _face_radii(high, y, z, hy, hz)
    u = hx*(1+(2x+hx)/(r1+r0))/(x+r0)
    return (Y*Z*_log1p_difference(u, math)).d.d
end

@inline function _corner_radius(x, y, z)
    s = max(x, y, z)
    if s >= sqrt(floatmin(typeof(x)))
        return sqrt(x*x+y*y+z*z)
    end
    iszero(s) && return zero(s)
    a, b, c = x/s, y/s, z/s
    return s*sqrt(a*a+b*b+c*c)
end
# The y, z corner difference of atan(y*z/(x*r)) is the solid angle of a
# rectangle. Two oriented triangles have known triple products x*hy*hz.
# Triangle solid angle identity: Van Oosterom & Strackee, doi:10.1109/TBME.1983.325207.
@inline function _half_solid_angle(x, y, z, hy, hz, face)
    y1, z1 = y+hy, z+hz
    r0, r1, r2, r3 = face
    xx = x*x
    p, q, s, t = y*y, y1*y1, z*z, z1*z1
    a, b = y*y1, z*z1
    smallest = _lower_endpoint(r0)
    if smallest*smallest*smallest >= floatmin(typeof(y))
        shared = xx+a+b
        d1 = r0*r1*r2+(xx+a+s)*r2+(xx+q+b)*r0+shared*r1
        d2 = r0*r2*r3+shared*r3+(xx+a+t)*r0+(xx+p+b)*r2
        top = x*(hy*hz)
        u, v = top/d1, top/d2
    else
        # Normalize each triangle vertex before forming its dot products when
        # three small radii could underflow. Every scalar triple-product factor
        # is then a direction cosine or a ratio bounded by one.
        v0 = (x/r0, y/r0, z/r0)
        v1 = (x/r1, y1/r1, z/r1)
        v2 = (x/r2, y1/r2, z1/r2)
        v3 = (x/r3, y/r3, z1/r3)
        dot02 = _cell_dot(v0, v2)
        d1 = 1+_cell_dot(v0, v1)+_cell_dot(v1, v2)+dot02
        d2 = 1+dot02+_cell_dot(v2, v3)+_cell_dot(v3, v0)
        u = (x/r0)*(hy/r1)*(hz/r2)/d1
        v = (x/r0)*(hz/r3)*(hy/r2)/d2
    end
    # In an octant the angular sum is at most pi/4; no quadrant correction.
    return (u+v)/(1-u*v)
end
@inline _cell_dot(a, b) = a[1]*b[1]+a[2]*b[2]+a[3]*b[3]

@inline function _potential_angle_integral(x, y, z, hx, hy, hz, low, high)
    if iszero(x)
        return hx*hx*atan(_half_solid_angle(hx, y, z, hy, hz, high))
    end
    X = _CellDifference(x, x+hx, hx)
    face = ntuple(4) do i
        _CellDifference(low[i], high[i], hx*((2x+hx)/(low[i]+high[i])))
    end
    return (X*X*_atan_difference(_half_solid_angle(X, y, z, hy, hz, face))).d
end

@inline function _axis_integral(x, y, z, hx, hy, hz, low, high, math)
    return _potential_log_integral(x, y, z, hx, hy, hz, low, high, math) -
           _potential_angle_integral(x, y, z, hx, hy, hz, low, high)
end

_atan_over_x(x) = iszero(x) ? one(x) : atan(x)/x
# The odd asinh primitive is zero on the three coordinate planes of a box
# anchored at the origin. Only its opposite corner contributes.
@inline function _origin_box_mean(a, b, c, math)
    r = sqrt(a*a+b*b+c*c)
    logs = math.asinh(a/sqrt(b*b+c*c))/a + math.asinh(b/sqrt(a*a+c*c))/b + math.asinh(c/sqrt(a*a+b*b))/c
    angles = _atan_over_x(b*c/(a*r)) + _atan_over_x(a*c/(b*r)) + _atan_over_x(a*b/(c*r))
    return logs - angles/(2r)
end
@inline function _positive_box_mean(x, y, z, hx, hy, hz, math)
    if iszero(x) && iszero(y) && iszero(z)
        return _origin_box_mean(hx, hy, hz, math)
    end
    x1, y1, z1 = x+hx, y+hy, z+hz
    r000 = _corner_radius(x, y, z)
    r100 = _corner_radius(x1, y, z)
    r010 = _corner_radius(x, y1, z)
    r110 = _corner_radius(x1, y1, z)
    r001 = _corner_radius(x, y, z1)
    r101 = _corner_radius(x1, y, z1)
    r011 = _corner_radius(x, y1, z1)
    r111 = _corner_radius(x1, y1, z1)
    # Cyclically permute the axes. Each face is ordered 00, 10, 11, 01.
    tx = _axis_integral(x, y, z, hx, hy, hz, (r000, r010, r011, r001), (r100, r110, r111, r101), math)
    ty = _axis_integral(y, z, x, hy, hz, hx, (r000, r001, r101, r100), (r010, r011, r111, r110), math)
    tz = _axis_integral(z, x, y, hz, hx, hy, (r000, r100, r110, r010), (r001, r101, r111, r011), math)
    return (tx+ty+tz)/(hx*hy*hz)
end
# Reflect each sub-box into the positive octant. Centered halves have equal means.
@inline function _positive_interval(x, a, i)
    x >= a && return (x-a, 2a, one(x))
    iszero(x) && return (zero(x), a, one(x))
    width = i==1 ? a+x : a-x
    return (zero(x), width, width/(2a))
end

@inline function _cell_potential_mean(pos, half, math)
    x, y, z = abs.(pos)
    a, b, c = half
    scale = max(a, b, c, x, y, z)
    total = zero(x)
    for i in 1:(0<x<a ? 2 : 1), j in 1:(0<y<b ? 2 : 1), k in 1:(0<z<c ? 2 : 1)
        xl, hx, wx = _positive_interval(x, a, i)
        yl, hy, wy = _positive_interval(y, b, j)
        zl, hz, wz = _positive_interval(z, c, k)
        total+=wx*wy*wz*_positive_box_mean(xl/scale, yl/scale, zl/scale, hx/scale, hy/scale, hz/scale, math)
    end
    return total/scale
end

# Use native Float32 host functions. Julia's host log1p(Float32) can widen
# internally. GPUs provide device implementations of these functions.
@inline _cell_log1pf(x::Float32) = ccall((:log1pf, Base.Math.libm), Float32, (Float32,), x)
@inline _cell_asinhf(x::Float32) = ccall((:asinhf, Base.Math.libm), Float32, (Float32,), x)
_cell_math(::CPU, ::Type{Float32}) = (log1p=_cell_log1pf, asinh=_cell_asinhf)
_cell_math(backend, ::Type) = (; log1p, asinh)

@kernel function _potential_cells!(out, h, shift, center, count, math)
    i, j, k = @index(Global, NTuple)
    if i <= count[1] && j <= count[2] && k <= count[3]
        pos = ((i-center[1])*h[1]+shift[1], (j-center[2])*h[2]+shift[2], (k-center[3])*h[3]+shift[3])
        out[i, j, k] = _cell_potential_mean(pos, h ./ 2, math)
    else
        out[i, j, k] = zero(eltype(out))
    end
end

@kernel function _potential_reflect!(out, octant, n)
    i, j, k = @index(Global, NTuple)
    out[i, j, k] = i == 2n[1] || j == 2n[2] || k == 2n[3] ? zero(eltype(out)) :
        octant[abs(i-n[1])+1, abs(j-n[2])+1, abs(k-n[3])+1]
end

function _potential_green!(mesh, w, offset)
    h = (mesh.delta[1], mesh.delta[2], mesh.delta[3]*mesh.gamma)
    backend = get_backend(mesh.rho)
    math = _cell_math(backend, eltype(mesh.rho))
    n = mesh.grid_size
    if all(iszero, offset)
        _potential_cells!(backend)(w.octant, h, zero.(h), (1, 1, 1), n, math; ndrange=n)
        _potential_reflect!(backend)(w.pad, w.octant, n; ndrange=size(w.pad))
    else
        shift = (offset[1], offset[2], offset[3]*mesh.gamma)
        _potential_cells!(backend)(w.pad, h, shift, n, size(w.pad) .- 1, math; ndrange=size(w.pad))
    end
    return nothing
end

@inline function _potential_difference(phi, I, d)
    i, n = I[d], size(phi, d)
    step = CartesianIndex(ntuple(k -> k == d ? 1 : 0, 3))
    @inbounds if n == 2
        # Both endpoints use the secant; scale below includes the common 1/(2h).
        return i == 1 ? 2*(phi[I]-phi[I+step]) : 2*(phi[I-step]-phi[I])
    elseif i == 1
        return 3phi[I] - 4phi[I+step] + phi[I+2step]
    elseif i == n
        return -phi[I-2step] + 4phi[I-step] - 3phi[I]
    else
        return phi[I-step] - phi[I+step]
    end
end

@kernel function _potential_field!(field, @Const(phi), scale, ::Val{transverse_only}) where transverse_only
    I = @index(Global, Cartesian)
    # Centered inside, second-order one-sided at physical faces. The adjacent
    # doubled-grid values are not a valid physical halo and must not be read.
    field[I, 1] = scale[1] * _potential_difference(phi, I, 1)
    field[I, 2] = scale[2] * _potential_difference(phi, I, 2)
    if !transverse_only
        field[I, 3] = scale[3] * _potential_difference(phi, I, 3)
    end
end

function _field_from_potential!(mesh, w, field=mesh.efield, transverse_only=Val(false))
    dx, dy, dz = mesh.delta
    gamma = mesh.gamma
    # Phi is the rest-frame potential in volts: E_perp=gamma*E'_perp,
    # E_z=E'_z, and d/dz'=1/gamma*d/dz for the lab-frame grid spacing.
    scale = (gamma / (2dx), gamma / (2dy), inv(2gamma * dz))
    _potential_field!(get_backend(mesh.rho))(field, w.potential, scale, transverse_only;
                                           ndrange=mesh.grid_size)
    return nothing
end
