module SpaceChargeSIMDExt

# SIMD.jl support for the point-evaluated solvers (GaussianSC, BarnesHutSC,
# DirectSC): lane-wise select / gather / conversions so that
# `gaussian_sc_field`, `barnes_hut_sc_field` and `direct_sc_field` work on
# SIMD.Vec inputs, and SIMD loops for `field!` on dense CPU vectors.

using SpaceCharge
using SpaceCharge: GaussianSCParams, gaussian_sc_field, _gsc_field_range!,
                   BarnesHutSCParams, barnes_hut_sc_field, _bh_field_range!,
                   DirectSCParams, direct_sc_field, _direct_field_range!,
                   _is_included, _magnetic_field
using SIMD: Vec, vifelse, vload, vstore, vgather

# ---- Lane-wise building blocks ----
@inline SpaceCharge._select(m::Vec{N,Bool}, a::Vec{N,T}, b::Vec{N,T}) where {N,T} = vifelse(m, a, b)
@inline SpaceCharge._bh_gather(a::DenseVector, idx::Vec{N,<:Integer}) where {N} = vgather(a, idx)
@inline SpaceCharge._bh_floor_int(x::Vec{N,T}) where {N,T<:AbstractFloat} = convert(Vec{N,Int}, floor(x))
@inline SpaceCharge._bh_float(c::Vec{N,<:Integer}, ::Type{T}) where {N,T} = convert(Vec{N,T}, c)

# Evaluate `f(x, y, z)` on SIMD lanes over dense vectors; returns the first
# index not processed (the caller handles the remainder with its scalar path).
@inline function _simd_points!(f::F, Ex, Ey, Ez, B, scale, xt, yt, zt, mask, ::Type{T}) where {F,T}
    N  = 32 ÷ sizeof(T)            # 256-bit lanes: 4 x Float64, 8 x Float32
    VT = Vec{N,T}
    n  = length(xt)
    i  = 1
    @inbounds while i + N - 1 <= n
        m = mask === nothing ? nothing :
            Vec{N,Bool}(ntuple(k -> _is_included(mask, i + k - 1), Val(N)))
        ex, ey, ez = f(vload(VT, xt, i, m), vload(VT, yt, i, m), vload(VT, zt, i, m))
        if m !== nothing
            zv = zero(ex)
            ex = vifelse(m, ex, zv)
            ey = vifelse(m, ey, zv)
            ez = vifelse(m, ez, zv)
        end
        vstore(ex, Ex, i)
        vstore(ey, Ey, i)
        vstore(ez, Ez, i)
        if B !== nothing
            bx, by, bz = _magnetic_field(ex, ey, scale)
            vstore(bx, B[1], i)
            vstore(by, B[2], i)
            vstore(bz, B[3], i)
        end
        i += N
    end
    return i
end

# ---- GaussianSC ----
function SpaceCharge._gsc_field_cpu!(Ex::DenseVector{T}, Ey::DenseVector{T}, Ez::DenseVector{T},
                                     B::Union{Nothing,NTuple{3,DenseVector{T}}}, scale,
                                     p::GaussianSCParams{T},
                                     xt::DenseVector{T}, yt::DenseVector{T}, zt::DenseVector{T},
                                     mask) where {T<:Union{Float32,Float64}}
    i = _simd_points!((x, y, z) -> gaussian_sc_field(p, x, y, z),
                      Ex, Ey, Ez, B, scale, xt, yt, zt, mask, T)
    _gsc_field_range!(Ex, Ey, Ez, B, scale, p, xt, yt, zt, mask, i:length(xt))
    return nothing
end

# ---- BarnesHutSC ----
function SpaceCharge._bh_field_cpu!(Ex::DenseVector{T}, Ey::DenseVector{T}, Ez::DenseVector{T},
                                    B::Union{Nothing,NTuple{3,DenseVector{T}}}, scale,
                                    p::BarnesHutSCParams{T}, tree::DenseVector{T},
                                    xt::DenseVector{T}, yt::DenseVector{T}, zt::DenseVector{T},
                                    mask) where {T<:Union{Float32,Float64}}
    i = _simd_points!((x, y, z) -> barnes_hut_sc_field(p, tree, x, y, z),
                      Ex, Ey, Ez, B, scale, xt, yt, zt, mask, T)
    _bh_field_range!(Ex, Ey, Ez, B, scale, p, tree, xt, yt, zt, mask, i:length(xt))
    return nothing
end

# ---- DirectSC ----
function SpaceCharge._direct_field_cpu!(Ex::DenseVector{T}, Ey::DenseVector{T}, Ez::DenseVector{T},
                                        B::Union{Nothing,NTuple{3,DenseVector{T}}}, scale,
                                        p::DirectSCParams{T},
                                        xs::DenseVector{T}, ys::DenseVector{T}, zs::DenseVector{T}, qs::DenseVector{T},
                                        xt::DenseVector{T}, yt::DenseVector{T}, zt::DenseVector{T},
                                        mask) where {T<:Union{Float32,Float64}}
    i = _simd_points!((x, y, z) -> direct_sc_field(p, xs, ys, zs, qs, x, y, z),
                      Ex, Ey, Ez, B, scale, xt, yt, zt, mask, T)
    _direct_field_range!(Ex, Ey, Ez, B, scale, p, xs, ys, zs, qs, xt, yt, zt, mask, i:length(xt))
    return nothing
end

end # module SpaceChargeSIMDExt
