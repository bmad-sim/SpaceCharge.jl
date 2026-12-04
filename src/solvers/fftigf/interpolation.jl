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

# Gather electric fields and optionally magnetic fields with the same stencil.
@kernel function interpolate_kernel!(
    Ex, Ey, Ez, efield, particles_x, particles_y, particles_z, min_bounds, inv_delta, mask,
    Bx, By, Bz, real_transverse, scale,
)
    i = @index(Global, Linear)

    if !_is_included(mask, i)
        Ex[i] = Ey[i] = Ez[i] = zero(eltype(Ex))
        if Bx !== nothing
            Bx[i] = By[i] = Bz[i] = zero(eltype(Bx))
        end
    else
        @inbounds x, y, z = particles_x[i], particles_y[i], particles_z[i]
        ix, dx = _cell(x, min_bounds[1], inv_delta[1], size(efield, 1))
        iy, dy = _cell(y, min_bounds[2], inv_delta[2], size(efield, 2))
        iz, dz = _cell(z, min_bounds[3], inv_delta[3], size(efield, 3))

        @inbounds begin
            w_000 = (1 - dx) * (1 - dy) * (1 - dz)
            w_100 = dx * (1 - dy) * (1 - dz)
            w_010 = (1 - dx) * dy * (1 - dz)
            w_110 = dx * dy * (1 - dz)
            w_001 = (1 - dx) * (1 - dy) * dz
            w_101 = dx * (1 - dy) * dz
            w_011 = (1 - dx) * dy * dz
            w_111 = dx * dy * dz

            weights = (w_000, w_100, w_010, w_110, w_001, w_101, w_011, w_111)
            ex = _interpolate_component(efield, ix, iy, iz, 1, weights)
            Ex[i] = ex
            ey = _interpolate_component(efield, ix, iy, iz, 2, weights)
            Ey[i] = ey
            Ez[i] = _interpolate_component(efield, ix, iy, iz, 3, weights)
            if Bx !== nothing
                if real_transverse !== nothing
                    # E_real - E_image = 2E_real - E_total.
                    ex = 2 * _interpolate_component(real_transverse, ix, iy, iz, 1, weights) - ex
                    ey = 2 * _interpolate_component(real_transverse, ix, iy, iz, 2, weights) - ey
                end
                Bx[i] = -scale * ey
                By[i] = scale * ex
                Bz[i] = zero(eltype(Bz))
            end
        end
    end
end
