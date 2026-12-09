using Test, SpaceCharge, FFTW

function run_mesh_tests()
    @testset "Parallel particle bounds" begin
        for T in (Float32, Float64)
            n = 100_003
            a = ntuple(d -> T.(range(-d, d; length=n)), 3)
            mask = trues(n)
            mask[1] = mask[end] = false
            for v in a
                v[1] = v[end] = T(NaN)
            end
            expected = (lo=ntuple(d -> minimum(a[d][mask]), 3),
                        hi=ntuple(d -> maximum(a[d][mask]), 3))
            @test isequal(SpaceCharge._particle_bounds(a..., mask), expected)
            @test all(isnan, SpaceCharge._particle_bounds(a...).lo)
            @test all(isnan, SpaceCharge._particle_bounds(a...).hi)
            @test isequal(SpaceCharge._particle_bounds(a..., falses(n)),
                          (lo=(T(Inf), T(Inf), T(Inf)), hi=(T(-Inf), T(-Inf), T(-Inf))))
            zeros_with_sign = fill(zero(T), n)
            zeros_with_sign[1] = -zero(T)
            signed = SpaceCharge._particle_bounds(zeros_with_sign, zeros_with_sign, zeros_with_sign)
            @test all(signbit, signed.lo)
            @test all(!signbit, signed.hi)
            backing = repeat(T[-1, 9, 2, 9], n)
            strided = view(backing, 1:2:length(backing))
            @test isequal(SpaceCharge._particle_bounds(strided, strided, strided),
                          (lo=(-one(T), -one(T), -one(T)), hi=(T(2), T(2), T(2))))
        end
    end
    @testset "Supported precision and construction errors" begin
        for T in (Float32, Float64)
            sc = FFTIGF(; grid_size=(4,5,6), T, fft_flags=FFTW.ESTIMATE)
            @test eltype(sc.rho) == T
            @test size(sc.rho) == (4,5,6)
        end
        @test_throws ArgumentError FFTIGF(; grid_size=(1,4,4))
        @test_throws ArgumentError FFTIGF(; grid_size=(4,4,4), T=Float16)
        @test_throws ArgumentError FFTIGF(; grid_size=(4,4,4), backend=nothing)
        @test_throws ArgumentError FFTIGF(; grid_size=(4,4,4), field_method=:unknown)
    end
end
