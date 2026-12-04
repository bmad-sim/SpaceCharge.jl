@inline function _interpolate_component(field, ix, iy, iz, c, weights)
    w000, w100, w010, w110, w001, w101, w011, w111 = weights
    return @inbounds (
        field[ix+1, iy+1, iz+1, c] * w000 +
        field[ix+2, iy+1, iz+1, c] * w100 +
        field[ix+1, iy+2, iz+1, c] * w010 +
        field[ix+2, iy+2, iz+1, c] * w110 +
        field[ix+1, iy+1, iz+2, c] * w001 +
        field[ix+2, iy+1, iz+2, c] * w101 +
        field[ix+1, iy+2, iz+2, c] * w011 +
        field[ix+2, iy+2, iz+2, c] * w111
    )
end

# Specializes on the requested outputs and whether the image field is present.
@kernel function interpolate_kernel!(
    Ex, Ey, Ez, Bx, By, Bz, efield, real_transverse, scale,
    particles_x, particles_y, particles_z, min_bounds, inv_delta, mask,
)
    i = @index(Global, Linear)
    @inbounds if !_is_included(mask, i)
        Ex[i] = Ey[i] = Ez[i] = zero(eltype(Ex))
        if Bx !== nothing
            Bx[i] = By[i] = Bz[i] = zero(eltype(Bx))
        end
    else
        x, y, z = particles_x[i], particles_y[i], particles_z[i]
        ix, dx = _cell(x, min_bounds[1], inv_delta[1], size(efield, 1))
        iy, dy = _cell(y, min_bounds[2], inv_delta[2], size(efield, 2))
        iz, dz = _cell(z, min_bounds[3], inv_delta[3], size(efield, 3))
        weights = ((1-dx)*(1-dy)*(1-dz), dx*(1-dy)*(1-dz),
                   (1-dx)*dy*(1-dz), dx*dy*(1-dz),
                   (1-dx)*(1-dy)*dz, dx*(1-dy)*dz,
                   (1-dx)*dy*dz, dx*dy*dz)
        ex = _interpolate_component(efield, ix, iy, iz, 1, weights)
        ey = _interpolate_component(efield, ix, iy, iz, 2, weights)
        Ex[i] = ex
        Ey[i] = ey
        Ez[i] = _interpolate_component(efield, ix, iy, iz, 3, weights)
        if Bx !== nothing
            if real_transverse !== nothing
                # E_real - E_image = 2E_real - E_total.
                ex = 2*_interpolate_component(real_transverse, ix, iy, iz, 1, weights) - ex
                ey = 2*_interpolate_component(real_transverse, ix, iy, iz, 2, weights) - ey
            end
            Bx[i] = -scale * ey
            By[i] = scale * ex
            Bz[i] = zero(eltype(Bz))
        end
    end
end
