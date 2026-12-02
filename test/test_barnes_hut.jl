using SpaceCharge
using SpaceCharge: barnes_hut_sc_field
using Test
using Random
using SpecialFunctions: erf
using SIMD   # loads SpaceChargeSIMDExt so the SIMD field! path is exercised

const BH_K = inv(4pi * SpaceCharge.EPS_0 * SpaceCharge.E_CHARGE)  # 1/(4 pi eps0) [V m/C]

# Direct (exact) lab-frame field at point i from all other particles, gamma = 1
function _bh_direct(xs, ys, zs, q, i)
    ex = ey = ez = 0.0
    for j in eachindex(xs)
        j == i && continue
        dx, dy, dz = xs[i] - xs[j], ys[i] - ys[j], zs[i] - zs[j]
        r3 = (dx^2 + dy^2 + dz^2)^1.5
        ex += q[j] * dx / r3; ey += q[j] * dy / r3; ez += q[j] * dz / r3
    end
    return BH_K .* (ex, ey, ez)
end

_bh_relerr(a, b) = sqrt(sum(abs2, a .- b)) / sqrt(sum(abs2, b))

function run_barnes_hut_tests()
    @testset "BarnesHutSC" begin
        rng = MersenneTwister(11)

        @testset "far field converges with multipole order" begin
            # Compact cluster plus 8 isolated probe particles at the box corners:
            # at the probes the near field is empty, so the far-field expansion
            # is compared directly with the exact sum.
            n = 3000
            xs = 1e-3 .* randn(rng, n); ys = 0.6e-3 .* randn(rng, n); zs = 2e-3 .* randn(rng, n)
            for sx in (-1, 1), sy in (-1, 1), sz in (-1, 1)
                push!(xs, 12e-3 * sx); push!(ys, 9e-3 * sy); push!(zs, 15e-3 * sz)
            end
            q = fill(1e-15, length(xs))
            probes = n+1:length(xs)
            errs = Float64[]
            for order in 0:3
                sc = BarnesHutSC(; depth = 3, order = order)
                solve!(sc, xs, ys, zs, q, 1)
                e = [_bh_relerr(barnes_hut_sc_field(sc.params, sc.tree, xs[i], ys[i], zs[i]),
                                _bh_direct(xs, ys, zs, q, i)) for i in probes]
                push!(errs, sum(e) / length(e))
            end
            @test errs[1] < 0.3
            @test errs[3] < 0.05
            @test errs[4] < 0.03
            @test errs[4] < errs[2] < errs[1]
        end

        @testset "isotropic Gaussian matches the analytic field" begin
            n = 60_000
            sig = 1e-3
            xs = sig .* randn(rng, n); ys = sig .* randn(rng, n); zs = sig .* randn(rng, n)
            Qtot = 1e-9
            q = fill(Qtot / n, n)
            sc = BarnesHutSC(; depth = 4, order = 2)
            solve!(sc, xs, ys, zs, q, 1)
            Eref(r) = BH_K * Qtot / r^2 * (erf(r / (sqrt(2) * sig)) - sqrt(2 / pi) * r / sig * exp(-r^2 / (2sig^2)))
            # Inside the bunch the near-field smoothing and shot noise dominate
            # (a Python port of this solver gives 3-6% at 1.5 sigma, ~2% at 2.5 sigma)
            for (r, tol) in ((1.5sig, 0.10), (2.5sig, 0.05)), d in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0))
                E = barnes_hut_sc_field(sc.params, sc.tree, r * d[1], r * d[2], r * d[3])
                @test _bh_relerr(E, Eref(r) .* d) < tol
            end
        end

        n = 4000
        xs = 1.5e-3 .* randn(rng, n); ys = 0.5e-3 .* randn(rng, n); zs = 3e-3 .* randn(rng, n)
        q = fill(-2e-14, n)                   # negative charges

        @testset "gamma: E_perp scales with gamma, E_z with the rest-frame stretch" begin
            g = 7.0
            sc_g = BarnesHutSC(); solve!(sc_g, xs, ys, zs, q, g)
            sc_1 = BarnesHutSC(); solve!(sc_1, xs, ys, g .* zs, q, 1)
            for i in 1:50:n
                Eg = barnes_hut_sc_field(sc_g.params, sc_g.tree, xs[i], ys[i], zs[i])
                E1 = barnes_hut_sc_field(sc_1.params, sc_1.tree, xs[i], ys[i], g * zs[i])
                @test Eg[1] ≈ g * E1[1] rtol = 1e-10
                @test Eg[2] ≈ g * E1[2] rtol = 1e-10
                @test Eg[3] ≈ E1[3] rtol = 1e-10
            end
        end

        sc = BarnesHutSC(; depth = 3, order = 3)
        solve!(sc, xs, ys, zs, q, 3)

        @testset "SIMD field! matches scalar evaluation" begin
            m = 41                            # not a multiple of the lane width
            idx = rand(rng, 1:n, m)
            xt, yt, zt = xs[idx], ys[idx], zs[idx]
            Ex, Ey, Ez = similar(xt), similar(xt), similar(xt)
            @test field!(Ex, Ey, Ez, sc, xt, yt, zt) === (Ex, Ey, Ez)
            S = [barnes_hut_sc_field(sc.params, sc.tree, xt[i], yt[i], zt[i]) for i in 1:m]
            @test Ex ≈ first.(S) rtol = 1e-12
            @test Ey ≈ getindex.(S, 2) rtol = 1e-12
            @test Ez ≈ last.(S) rtol = 1e-12

            mask = isodd.(1:m)
            zt[.!mask] .= NaN
            field!(Ex, Ey, Ez, sc, xt, yt, zt; mask)
            @test all(iszero, Ex[.!mask]) && all(iszero, Ey[.!mask]) && all(iszero, Ez[.!mask])
            @test Ex[mask] ≈ first.(S)[mask] rtol = 1e-12
            @test Ez[mask] ≈ last.(S)[mask] rtol = 1e-12
        end

        @testset "masked particles are ignored by solve!" begin
            mask = vcat(trues(n), falses(3))
            pad(a) = vcat(a, [NaN, 1.0, -1.0])
            sc2 = BarnesHutSC(; depth = 3, order = 3)
            solve!(sc2, pad(xs), pad(ys), pad(zs), pad(q), 3; mask)
            @test sc2.params == sc.params
            @test sc2.tree ≈ sc.tree rtol = 1e-12
        end

        @testset "Float32" begin
            sc32 = BarnesHutSC(; T = Float32)
            solve!(sc32, Float32.(xs), Float32.(ys), Float32.(zs), Float32.(q), 3)
            sc64 = BarnesHutSC(); solve!(sc64, xs, ys, zs, q, 3)
            idx = 1:97:n
            E32 = (zeros(Float32, length(idx)), zeros(Float32, length(idx)), zeros(Float32, length(idx)))
            field!(E32..., sc32, Float32.(xs[idx]), Float32.(ys[idx]), Float32.(zs[idx]))
            for (k, i) in enumerate(idx)
                E64 = barnes_hut_sc_field(sc64.params, sc64.tree, xs[i], ys[i], zs[i])
                @test _bh_relerr(Float64.((E32[1][k], E32[2][k], E32[3][k])), E64) < 1e-3
            end
        end

        @testset "errors" begin
            @test_throws ArgumentError BarnesHutSC(; order = 4)
            @test_throws ArgumentError BarnesHutSC(; depth = 0)
            sc3 = BarnesHutSC()
            e = zeros(3)
            @test_throws ArgumentError field!(e, copy(e), copy(e), sc3, e, e, e)
            @test_throws ArgumentError solve!(sc3, xs, ys, zs, q, 0.5)
            @test_throws ArgumentError solve!(sc3, xs, ys, zs, q, 1; mask = falses(n))
            @test_throws DimensionMismatch solve!(sc3, xs, ys, zs[1:end-1], q, 1)
        end
    end
end
