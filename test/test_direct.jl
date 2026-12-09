using SpaceCharge
using SpaceCharge: direct_sc_field
using Test
using Random
using SIMD   # loads SpaceChargeSIMDExt so the SIMD field! path is exercised

const DIRECT_K = inv(4pi * SpaceCharge.EPS_0 * SpaceCharge.E_CHARGE)  # 1/(4 pi eps0) [V m/C]

# Plain reference: lab field at (x, y, z) from all sources except coincident ones
function _direct_ref(xs, ys, zs, q, gamma, x, y, z; soft = 0.0)
    ex = ey = ez = 0.0
    for j in eachindex(xs)
        dx, dy, dz = x - xs[j], y - ys[j], gamma * (z - zs[j])
        r2 = dx^2 + dy^2 + dz^2
        r2 == 0 && continue
        s3 = (r2 + soft^2)^1.5
        ex += q[j] * dx / s3; ey += q[j] * dy / s3; ez += q[j] * dz / s3
    end
    return DIRECT_K .* (gamma * ex, gamma * ey, ez)
end

function run_direct_tests()
    @testset "DirectSC" begin
        rng = MersenneTwister(3)
        n = 500
        xs = 1e-3 .* randn(rng, n); ys = 0.4e-3 .* randn(rng, n); zs = 2e-3 .* randn(rng, n)
        q = 1e-14 .* (1 .+ rand(rng, n))            # unequal charges

        @testset "matches the pairwise sum (self excluded)" begin
            for g in (1.0, 5.0)
                sc = DirectSC()
                solve!(sc, xs, ys, zs, q, g)
                @test sc.params.n == n
                Ex, Ey, Ez = similar(xs), similar(xs), similar(xs)
                field!(Ex, Ey, Ez, sc, xs, ys, zs)    # at the particles themselves
                for i in 1:7:n
                    ref = _direct_ref(xs, ys, zs, q, g, xs[i], ys[i], zs[i])
                    @test Ex[i] ≈ ref[1] rtol = 1e-10
                    @test Ey[i] ≈ ref[2] rtol = 1e-10
                    @test Ez[i] ≈ ref[3] rtol = 1e-10
                end
                @test all(isfinite, Ex) && all(isfinite, Ey) && all(isfinite, Ez)
            end
        end

        @testset "point charge and softening" begin
            sc = DirectSC()
            solve!(sc, [0.0], [0.0], [0.0], [1e-12], 1)
            Ex, Ey, Ez = direct_sc_field(sc.params, sc.xs, sc.ys, sc.zs, sc.qs, 2e-3, 0.0, 0.0)
            @test Ex ≈ DIRECT_K * 1e-12 / (2e-3)^2 rtol = 1e-12
            @test Ey == 0 && Ez == 0
            @test all(iszero, direct_sc_field(sc.params, sc.xs, sc.ys, sc.zs, sc.qs, 0.0, 0.0, 0.0))

            scs = DirectSC(; softening = 1e-3)
            solve!(scs, [0.0], [0.0], [0.0], [1e-12], 1)
            Es = direct_sc_field(scs.params, scs.xs, scs.ys, scs.zs, scs.qs, 2e-3, 0.0, 0.0)
            @test Es[1] ≈ DIRECT_K * 1e-12 * 2e-3 / ((2e-3)^2 + (1e-3)^2)^1.5 rtol = 1e-12
        end

        sc = DirectSC()
        solve!(sc, xs, ys, zs, q, 3)

        @testset "SIMD field! matches scalar evaluation" begin
            m = 23                            # not a multiple of the lane width
            xt = 2e-3 .* randn(rng, m); yt = 1e-3 .* randn(rng, m); zt = 3e-3 .* randn(rng, m)
            Ex, Ey, Ez = similar(xt), similar(xt), similar(xt)
            @test field!(Ex, Ey, Ez, sc, xt, yt, zt) === (Ex, Ey, Ez)
            S = [direct_sc_field(sc.params, sc.xs, sc.ys, sc.zs, sc.qs, xt[i], yt[i], zt[i]) for i in 1:m]
            @test Ex ≈ first.(S) rtol = 1e-12
            @test Ey ≈ getindex.(S, 2) rtol = 1e-12
            @test Ez ≈ last.(S) rtol = 1e-12

            mask = isodd.(1:m)
            yt[.!mask] .= NaN
            field!(Ex, Ey, Ez, sc, xt, yt, zt; mask)
            @test all(iszero, Ex[.!mask]) && all(iszero, Ey[.!mask]) && all(iszero, Ez[.!mask])
            @test Ex[mask] ≈ first.(S)[mask] rtol = 1e-12
        end

        @testset "masked particles are dropped by solve!" begin
            mask = vcat(trues(n), falses(2))
            pad(a) = vcat(a, [NaN, 0.0])
            sc2 = DirectSC()
            solve!(sc2, pad(xs), pad(ys), pad(zs), pad(q), 3; mask)
            @test sc2.params == sc.params
            @test sc2.xs == sc.xs && sc2.zs == sc.zs && sc2.qs == sc.qs
        end

        @testset "Float32" begin
            sc32 = DirectSC(; T = Float32)
            solve!(sc32, Float32.(xs), Float32.(ys), Float32.(zs), Float32.(q), 3)
            idx = 1:37:n
            E32 = ntuple(_ -> zeros(Float32, length(idx)), 3)
            field!(E32..., sc32, Float32.(xs[idx]), Float32.(ys[idx]), Float32.(zs[idx]))
            for (k, i) in enumerate(idx)
                ref = _direct_ref(xs, ys, zs, q, 3.0, xs[i], ys[i], zs[i])
                @test sqrt(sum(abs2, Float64.(getindex.(E32, k)) .- ref)) / sqrt(sum(abs2, ref)) < 1e-3
            end
        end

        @testset "errors" begin
            @test_throws ArgumentError DirectSC(; softening = -1)
            sc3 = DirectSC()
            e = zeros(3)
            @test_throws ArgumentError field!(e, copy(e), copy(e), sc3, e, e, e)
            @test_throws ArgumentError solve!(sc3, xs, ys, zs, q, 0.5)
            @test_throws ArgumentError solve!(sc3, xs, ys, zs, q, 1; mask = falses(n))
            @test_throws DimensionMismatch solve!(sc3, xs, ys, zs[1:end-1], q, 1)
        end
    end
end
