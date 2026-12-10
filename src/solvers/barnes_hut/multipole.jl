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
