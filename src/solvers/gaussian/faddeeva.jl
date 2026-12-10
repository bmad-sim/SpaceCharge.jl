const GSC_FADDEEVA_N = 48     # terms in Weideman's approximation of w(z)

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
