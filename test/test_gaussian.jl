using SpaceCharge
using SpaceCharge: GaussianSCParams, gaussian_sc_field
using Test
using Random
using SIMD   # loads SpaceChargeSIMDExt so the SIMD field! path is exercised

const GSC_K = inv(4pi * SpaceCharge.EPS_0 * SpaceCharge.E_CHARGE)  # 1/(4 pi eps0) [V m/C]

_gsc_lambda(p, z) = p.Q * exp(-(z - p.z0)^2 / (2 * p.sig_z^2)) / (sqrt(2pi) * p.sig_z)

# Scalar reference evaluation (bypasses field! and the SIMD extension)
function _gsc_scalar(p, xt, yt, zt)
    E = map(i -> gaussian_sc_field(p, xt[i], yt[i], zt[i]), eachindex(xt))
    return first.(E), getindex.(E, 2), last.(E)
end

function run_gaussian_tests()
    @testset "GaussianSC" begin
        @testset "round beam matches exact field" begin
            # Rings with 8-fold symmetry: exactly round to rounding error
            xs, ys, zs = Float64[], Float64[], Float64[]
            for r in (0.5e-3, 1e-3, 2e-3), k in 0:7, z in (-3e-3, 0.0, 3e-3)
                push!(xs, r * cos(k * pi / 4)); push!(ys, r * sin(k * pi / 4)); push!(zs, z)
            end
            q = fill(1e-12, length(xs))
            sc = GaussianSC()
            solve!(sc, xs, ys, zs, q, 10.0)
            p = sc.params
            @test p.Q ≈ sum(q)
            @test p.gamma == 10.0

            xt = [0.3e-3, -1.7e-3, 2.5e-3, 0.0, 4e-3]
            yt = [-0.2e-3, 0.9e-3, -2.5e-3, 1e-3, 0.0]
            zt = [0.0, 1e-3, -2e-3, 4e-3, 0.0]
            Ex, Ey, Ez = similar(xt), similar(xt), similar(xt)
            field!(Ex, Ey, Ez, sc, xt, yt, zt)
            sr2 = (p.sig_u^2 + p.sig_v^2) / 2
            for i in eachindex(xt)
                dx, dy = xt[i] - p.x0, yt[i] - p.y0
                r2 = dx^2 + dy^2
                f = 2 * GSC_K * _gsc_lambda(p, zt[i]) * (1 - exp(-r2 / (2 * sr2))) / r2
                # atol: a component whose offset is only the centroid roundoff (~1e-19 m)
                tol = 1e-10 * abs(f) * sqrt(r2)
                @test Ex[i] ≈ f * dx rtol = 1e-10 atol = tol
                @test Ey[i] ≈ f * dy rtol = 1e-10 atol = tol
                @test Ez[i] == 0
            end

            # Field at the centroid is zero (no 0/0)
            field!(Ex, Ey, Ez, sc, fill(p.x0, 5), fill(p.y0, 5), zeros(5))
            @test all(iszero, Ex) && all(iszero, Ey)
        end

        # Tilted elliptical, non-centred bunch
        rng = MersenneTwister(7)
        n = 20_000
        u = 2e-3 .* randn(rng, n); v = 0.6e-3 .* randn(rng, n)
        th = 0.4
        xs = 1e-3 .+ cos(th) .* u .- sin(th) .* v
        ys = -2e-3 .+ sin(th) .* u .+ cos(th) .* v
        zs = 5e-3 .* randn(rng, n)
        q = fill(-1e-13, n)                   # negative charges
        sc = GaussianSC()
        solve!(sc, xs, ys, zs, q, 1)
        p = sc.params

        @testset "fit" begin
            @test p.sig_u > p.sig_v
            @test p.sig_u ≈ 2e-3 rtol = 0.03
            @test p.sig_v ≈ 0.6e-3 rtol = 0.03
            @test p.sig_z ≈ 5e-3 rtol = 0.03
            @test abs(p.sin_t * cos(th) - p.cos_t * sin(th)) < 0.03   # angle ≈ th (mod pi)
        end

        @testset "far field approaches a line charge" begin
            R = 40 * p.sig_u
            for a in range(0, 2pi; length = 9)[1:end-1]
                x, y, z = p.x0 + R * cos(a), p.y0 + R * sin(a), 2e-3
                Ex, Ey, Ez = gaussian_sc_field(p, x, y, z)
                ref = 2 * GSC_K * _gsc_lambda(p, z) / R
                @test Ex ≈ ref * cos(a) rtol = 2e-3 atol = 2e-3 * abs(ref)
                @test Ey ≈ ref * sin(a) rtol = 2e-3 atol = 2e-3 * abs(ref)
                @test Ez == 0
            end
        end

        @testset "odd symmetry about the centroid" begin
            for (dx, dy) in ((0.7e-3, 0.2e-3), (-2.1e-3, 1.3e-3), (3e-3, -4e-3), (0.0, 1e-3))
                Ep = gaussian_sc_field(p, p.x0 + dx, p.y0 + dy, 0.0)
                Em = gaussian_sc_field(p, p.x0 - dx, p.y0 - dy, 0.0)
                @test Ep[1] ≈ -Em[1] rtol = 1e-12
                @test Ep[2] ≈ -Em[2] rtol = 1e-12
            end
        end

        @testset "SIMD field! matches scalar evaluation" begin
            m = 37                            # not a multiple of the lane width
            xt = p.x0 .+ 3e-3 .* randn(rng, m)
            yt = p.y0 .+ 3e-3 .* randn(rng, m)
            zt = 5e-3 .* randn(rng, m)
            Ex, Ey, Ez = similar(xt), similar(xt), similar(xt)
            @test field!(Ex, Ey, Ez, sc, xt, yt, zt) === (Ex, Ey, Ez)
            Sx, Sy, Sz = _gsc_scalar(p, xt, yt, zt)
            @test Ex ≈ Sx rtol = 1e-12
            @test Ey ≈ Sy rtol = 1e-12
            @test Ez == Sz

            # Masked evaluation: inactive points get zero and may be NaN
            mask = isodd.(1:m)
            xt[.!mask] .= NaN
            field!(Ex, Ey, Ez, sc, xt, yt, zt; mask)
            @test all(iszero, Ex[.!mask]) && all(iszero, Ey[.!mask]) && all(iszero, Ez[.!mask])
            @test Ex[mask] ≈ Sx[mask] rtol = 1e-12
            @test Ey[mask] ≈ Sy[mask] rtol = 1e-12

            # Non-dense input uses the scalar path and agrees too
            xv, yv, zv = view(xt, mask), view(yt, mask), view(zt, mask)
            Ev = (similar(xv), similar(xv), similar(xv))
            field!(Ev..., sc, xv, yv, zv)
            @test Ev[1] ≈ Sx[mask] rtol = 1e-12
        end

        @testset "masked particles are ignored by solve!" begin
            xs2 = vcat(xs, [NaN, 1.0]); ys2 = vcat(ys, [NaN, 1.0])
            zs2 = vcat(zs, [NaN, 1.0]); q2 = vcat(q, [NaN, 1.0])
            mask = vcat(trues(n), falses(2))
            sc2 = GaussianSC()
            solve!(sc2, xs2, ys2, zs2, q2, 1; mask)
            # Same fit (summation order may differ in the last bits)
            for f in fieldnames(GaussianSCParams)
                @test getfield(sc2.params, f) ≈ getfield(p, f) rtol = 1e-12
            end
        end

        @testset "Float32" begin
            sc32 = GaussianSC(; T = Float32)
            solve!(sc32, Float32.(xs), Float32.(ys), Float32.(zs), Float32.(q), 2)
            xt = Float32.(p.x0 .+ 3e-3 .* randn(rng, 19)); yt = Float32.(p.y0 .+ 3e-3 .* randn(rng, 19))
            zt = Float32.(5e-3 .* randn(rng, 19))
            E32 = (similar(xt), similar(xt), similar(xt))
            field!(E32..., sc32, xt, yt, zt)
            S = _gsc_scalar(p, Float64.(xt), Float64.(yt), Float64.(zt))
            @test all(isfinite, E32[1]) && all(isfinite, E32[2])
            @test Float64.(E32[1]) ≈ S[1] rtol = 1e-3
            @test Float64.(E32[2]) ≈ S[2] rtol = 1e-3
        end

        @testset "errors" begin
            sc3 = GaussianSC()
            e = zeros(3)
            @test_throws ArgumentError field!(e, copy(e), copy(e), sc3, e, e, e)
            @test_throws ArgumentError solve!(sc3, xs, ys, zs, zero(q), 1)
            @test_throws ArgumentError solve!(sc3, xs, ys, zs, q, 0.5)
            @test_throws ArgumentError solve!(sc3, xs, ys, zeros(n), q, 1)      # no length
            @test_throws DimensionMismatch solve!(sc3, xs, ys, zs[1:end-1], q, 1)
        end
    end
end
