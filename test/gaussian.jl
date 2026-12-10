function gaussian_fields(backend, T)
    place(a) = on_backend(backend, T.(a))
    @testset "Round transverse Gaussian" begin
        # Eightfold rings give known charge-weighted transverse and longitudinal sizes.
        radii = (0.5e-3, 1e-3, 2e-3)
        weights = (1e-12, 2e-12, 3e-12)
        rings = [(r*cospi(k/4), r*sinpi(k/4), z, q)
                 for (r,q) in zip(radii, weights) for k in 0:7 for z in (-3e-3, 0., 3e-3)]
        particles = ntuple(d -> place(getindex.(rings, d)), 4)
        sigma2 = sum(weights .* radii.^2) / (2sum(weights))
        sigmaz = sqrt(2/3) * 3e-3
        charge = 24sum(weights)
        probes = (1e-3 .* [0.3,-1.7,2.5,0,4,0,-1,1,2],
                  1e-3 .* [-0.2,0.9,-2.5,1,0,0,2,-1,1],
                  1e-3 .* [0,1,-2,4,0,0,-1,2,3])
        expected = map(zip(probes...)) do (x,y,z)
            r2 = x^2 + y^2
            lambda = charge * exp(-z^2 / (2sigmaz^2)) / (sqrt(2pi) * sigmaz)
            f = iszero(r2) ? 0. : -2COULOMB_K * lambda * expm1(-r2 / (2sigma2)) / r2
            (f*x, f*y)
        end
        sc = GaussianSC(; T, backend)
        solve!(sc, particles..., 10)
        ex, ey, ez = electric_field(sc, place.(probes))
        rtol = T === Float32 ? 2e-5 : 1e-11
        # The model has zero Ez, and some probes lie on a symmetry axis.
        # Fit and rotation roundoff scale with the transverse field in V/m.
        atol = 16eps(T) * maximum(p -> maximum(abs, p), expected)
        @test allclose(ex, first.(expected); rtol, atol)
        @test allclose(ey, last.(expected); rtol, atol)
        @test maximum(abs, ez) <= atol
    end

    @testset "Tilted elliptical bunch" begin
        rng = MersenneTwister(7)
        n = 20_000
        u = 2e-3 .* randn(rng, n)
        v = 0.6e-3 .* randn(rng, n)
        theta = 0.4
        x = 1e-3 .+ cos(theta).*u .- sin(theta).*v
        y = -2e-3 .+ sin(theta).*u .+ cos(theta).*v
        z = 5e-3 .* randn(rng, n)
        q = -1e-13
        sc = GaussianSC(; T, backend)
        solve!(sc, place.((x, y, z, fill(q, n)))..., 1)

        center = [sum(x)/n, sum(y)/n]
        centered = hcat(x .- center[1], y .- center[2])
        axes = eigen(Symmetric(centered' * centered / n))
        widths = sqrt.(axes.values)
        z0 = sum(z)/n
        sigmaz = sqrt(sum(abs2, z .- z0)/n)
        zp = 2e-3
        lambda = n*q * exp(-(zp-z0)^2 / (2sigmaz^2)) / (sqrt(2pi)*sigmaz)
        # Close to the centroid, the linear field along principal axis i has
        # slope 2k*lambda / (sigma_i * (sigma_1 + sigma_2)). Far outside
        # the ellipse the same bunch approaches the field of a line charge.
        offsets = [0.02 .* widths[i] .* axes.vectors[:,i] for i in 1:2]
        expected = [2COULOMB_K * lambda .* offsets[i] ./ (widths[i]*sum(widths)) for i in 1:2]
        radius = 40maximum(widths)
        for k in 0:7
            dr = radius .* [cospi(k/4), sinpi(k/4)]
            push!(offsets, dr)
            push!(expected, 2COULOMB_K * lambda .* dr ./ radius^2)
        end
        points = place.((center[1] .+ first.(offsets), center[2] .+ last.(offsets),
                         fill(zp, length(offsets))))
        ex, ey, ez = electric_field(sc, points)
        for i in eachindex(expected)
            # The near-axis linearization and far line-charge limit omit terms
            # of relative size O(0.02^2) and O((sigma/R)^2), respectively.
            @test norm([ex[i], ey[i]] - expected[i]) <= 2e-3 * norm(expected[i])
        end
        @test maximum(abs, ez) <= 16eps(T) * maximum(norm, expected)
    end
end
