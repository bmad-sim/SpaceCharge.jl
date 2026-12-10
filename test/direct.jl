function direct_fields(backend, T)
    @testset "Signed particle fields against the pairwise sum" begin
        rng = MersenneTwister(3)
        n = 500
        xyz = map(s -> T.(s .* randn(rng, n)), (1e-3, 0.4e-3, 2e-3))
        weights = T.(1e-14 .* (1 .+ rand(rng, n ÷ 2)))
        sources = (xyz..., [weights; -weights])   # neutral bunch, nonzero local fields
        particles = map(a -> on_backend(backend, a), sources)
        probes = map(a -> a[1:7:end], xyz)
        points = map(a -> on_backend(backend, a), probes)
        for (gamma, radius) in ((5., 0.), (1., 1e-3))
            sc = DirectSC(; T, backend, softening_length=radius)
            solve!(sc, particles..., gamma)
            e = electric_field(sc, points)
            expected = [coulomb_field(sources, p, gamma; softening=radius) for p in zip(probes...)]
            rtol = T === Float32 ? 2e-5 : 1e-11
            for d in 1:3
                ref = getindex.(expected, d)
                # Signed contributions can cancel. Allow summation roundoff at
                # the component's field scale even where the net field is small.
                atol = sqrt(n) * eps(T) * maximum(abs, ref)
                @test allclose(e[d], ref; rtol, atol)
            end
        end
    end
end
