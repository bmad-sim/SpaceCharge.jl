function barnes_hut_fields(backend, T)
    place(a) = on_backend(backend, T.(a))
    @testset "Interior of a spherical Gaussian" begin
        particles = place.(spherical_bunch(60_000, 11))
        probes = [r .* direction for r in (1.5e-3, 2.5e-3)
                  for direction in ((1,0,0), (0,1,0), (0,0,1), (-1,0,0))]
        sc = BarnesHutSC(; T, backend, depth=4, order=2)
        solve!(sc, particles..., 1)
        e = electric_field(sc, ntuple(d -> place(getindex.(probes, d)), 3))
        for (i, p) in enumerate(probes)
            # Particle sampling and the near-field approximation limit accuracy.
            tol = maximum(abs, p) == 1.5e-3 ? 0.10 : 0.05
            # The radial reference sets the absolute budget in the two
            # transverse-to-radius components that vanish by symmetry.
            ref = collect(spherical_field(p))
            @test norm(collect(getindex.(e, i)) - ref) <= tol * norm(ref)
        end
    end

    @testset "Boosted cluster at eight far-field probes" begin
        rng = MersenneTwister(11)
        n = 3000
        gamma = 2.
        xyz = map(s -> s .* randn(rng, n), (1e-3, 0.6e-3, 2e-3))
        # Keep the original rest-frame cluster dimensions after the boost.
        # Corner particles keep all probes inside the domain.
        xyz[3] ./= gamma
        corners = [(sx*.012, sy*.009, sz*.015/gamma) for sx in (-1,1)
                   for sy in (-1,1) for sz in (-1,1)]
        positions = ntuple(d -> T.([xyz[d]; getindex.(corners, d)]), 3)
        sources = (positions..., fill(T(-1e-15), n+length(corners)))
        probes = map(a -> a[n+1:end], positions)
        expected = [collect(coulomb_field(sources, p, gamma)) for p in zip(probes...)]
        for (order, tol) in ((0, .30), (1, .15), (2, .05), (3, .03))
            sc = BarnesHutSC(; T, backend, depth=3, order)
            solve!(sc, place.(sources)..., gamma)
            e = electric_field(sc, place.(probes))
            errors = [norm(collect(getindex.(e, i)) - ref) / norm(ref)
                      for (i, ref) in enumerate(expected)]
            @test sum(errors) / length(errors) < tol
        end
    end
end
