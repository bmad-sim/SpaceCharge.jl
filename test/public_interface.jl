function public_interface(backend, T)
    xyz = map(a -> T.(a) .* T(1e-3), (-4:4, [1,0,-2,1,2,1,0,1,-1], 4:-1:-4))
    q = fill(T(1e-12), 9)
    q[3] = 0
    probes = map(x -> T(0.65) .* x, xyz)
    gamma = T(2)
    beta = sqrt(1 - inv(gamma)^2)
    # An inactive row inside the batch may contain nonfinite data.
    padded(a) = on_backend(backend, [a[1:3]; T(NaN); a[4:end]])
    mask = on_backend(backend, Bool[1,1,1,0,1,1,1,1,1,1])
    points = padded.(probes)
    tol = T === Float32 ? 2e-4 : 2e-11

    igf(method) = IGF3D(; T, backend, fft_flags=FFTW.ESTIMATE, field_method=method)
    solvers = ("DirectSC" => DirectSC(; T, backend),
               "GaussianSC" => GaussianSC(; T, backend),
               "BarnesHutSC" => BarnesHutSC(; T, backend),
               "IGF3D (direct)" => igf(:direct),
               "IGF3D (potential_fd)" => igf(:potential_fd))
    @testset "$name" for (name, sc) in solvers
        # Strided particle and evaluation vectors are valid public inputs.
        strided(a) = view(on_backend(backend, repeat(a; inner=2)), 1:2:2length(a))
        @test solve!(sc, strided.(xyz)..., strided(q), gamma) === nothing
        reference = electric_field(sc, strided.(probes))
        # The second solve doubles the field scale. Allow roundoff in near-zero
        # components separately in V/m and tesla.
        field_scale = 2 * maximum(a -> maximum(abs, a), reference)
        e_atol = 32eps(T) * field_scale
        b_atol = abs(beta/C_LIGHT) * e_atol

        # Reprepare the same solver with reversed and doubled charge. Include
        # one inactive source. It must have no influence on the frozen field.
        sources = map(a -> on_backend(backend, [a; T(NaN)]), (xyz..., -2q))
        source_mask = on_backend(backend, [i <= length(q) for i in eachindex(sources[1])])
        @test solve!(sc, sources..., gamma; mask=source_mask) === nothing
        KernelAbstractions.synchronize(backend)
        foreach(a -> fill!(a, T(NaN)), sources)

        # Both overloads must overwrite and return these exact typed backend arrays.
        outputs(n) = ntuple(_ -> fill!(similar(points[1]), T(NaN)), n)
        e = outputs(3)
        @test field!(e..., sc, points...; mask) === e
        observed = Array.(e)
        active = Array(mask)
        for d in 1:3
            @test allclose(observed[d][active], -2reference[d]; rtol=tol, atol=e_atol)
            @test iszero(observed[d][4])
        end
        for v in (beta, -beta)
            eb = outputs(6)
            @test field!(eb..., sc, points..., v; mask) === eb
            ex, ey, ez, bx, by, bz = Array.(eb)
            @test all(allclose.((ex, ey, ez), observed; rtol=tol, atol=e_atol))
            @test allclose(bx, -(v/C_LIGHT) .* ey; rtol=tol, atol=b_atol)
            @test allclose(by, (v/C_LIGHT) .* ex; rtol=tol, atol=b_atol)
            @test maximum(abs, bz) <= b_atol
            @test all(a -> iszero(a[4]), (ex, ey, ez, bx, by, bz))
        end

        # A later evaluation may have a different size, order, and output stride.
        subset = map(p -> on_backend(backend, p[end:-2:1]), probes)
        strided_outputs = ntuple(_ -> strided(fill(T(NaN), length(subset[1]))), 3)
        @test field!(strided_outputs..., sc, subset...) === strided_outputs
        for d in 1:3
            @test allclose(Array(strided_outputs[d]), -2reference[d][end:-2:1]; rtol=tol, atol=e_atol)
        end

        empty_points = map(a -> similar(a, 0), points)
        empty_outputs = ntuple(_ -> similar(points[1], 0), 6)
        @test field!(empty_outputs[1:3]..., sc, empty_points...) === empty_outputs[1:3]
        @test field!(empty_outputs..., sc, empty_points..., beta) === empty_outputs
    end
end
