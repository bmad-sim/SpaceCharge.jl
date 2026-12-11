# Eight-corner integral from the pre-optimization IGF reference (91ac2ee).
# At grid nodes, the independent reference is a direct sum of uniform cells
# of known charge. All geometry and charge come from the particle fixture.
function integrated_component(x, y, z)
    r = sqrt(x^2 + y^2 + z^2)
    x*atan(y*z/(r*x)) - z*log(r+y) + y*log((r-z)/(r+z))/2
end

function integrated_field(probe, nodes, charges, spacing, gamma)
    h = spacing .* (1, 1, gamma)
    e = zeros(3)
    for (node, q) in zip(nodes, charges)
        center = (Tuple(probe) .- Tuple(node)) .* h
        for signs in Iterators.product((-1,1), (-1,1), (-1,1))
            x, y, z = center .+ signs .* h ./ 2
            weight = q * prod(signs)
            e[1] += weight * integrated_component(x, y, z)
            e[2] += weight * integrated_component(y, z, x)
            e[3] += weight * integrated_component(z, x, y)
        end
    end
    return COULOMB_K / prod(h) .* (gamma, gamma, 1) .* e
end

function igf_fields(backend, T, method)
    place(a) = on_backend(backend, T.(a))
    mesh(n; options...) = IGF3D(; grid_size=n, T, backend, field_method=method, fft_flags=FFTW.ESTIMATE, options...)

    @testset "Spherical Gaussian axial profile" begin
        sc = mesh((32,32,32))
        solve!(sc, place.(spherical_bunch(1_000_000, 123))..., 1)
        z = collect(range(-.004, .004; length=101))
        xy = zeros(length(z))
        e = electric_field(sc, place.((xy, xy, z)))
        ez = [spherical_field((0., 0., zp))[3] for zp in z]
        # The mesh and finite particle sample set the accuracy of this profile.
        @test maximum(abs, e[3] - ez) < .10maximum(abs, ez)
        @test max(maximum(abs, e[1]), maximum(abs, e[2])) < .10maximum(abs, ez)
    end

    @testset "Signed integrated fields and staged charge replacement" begin
        n = (4,5,6)
        bounds = ((-.023,-.017,.011), (.029,.021,.039))
        spacing = (bounds[2] .- bounds[1]) ./ (n .- 1)
        nodes = CartesianIndices(n)
        xyz = ntuple(d -> place(vec([bounds[1][d] + (i[d]-1)*spacing[d] for i in nodes])), 3)
        q = [1e-12 * (sin(.7i+.3j-.2k) + .17cos(i+2j+k))
             for i in 1:n[1], j in 1:n[2], k in 1:n[3]]
        q[1,end,1] += 7e-12
        q[end,1,end] -= 3e-12
        charges = place(vec(q))
        sc = mesh(n)
        solve!(sc, xyz..., charges, 1; bounds)
        # Replace all charges, then return half of every other charge.
        selected = reshape([isodd(i) for i in eachindex(vec(q))], n)
        staged_q = ifelse.(selected, -0.5 .* q, -q)
        for (gamma, expected_q) in ((1., q), (3., staged_q))
            if gamma != 1
                deposit!(sc, xyz..., -charges)
                increment = place(vec(ifelse.(selected, 0.5 .* q, NaN)))
                deposit!(sc, xyz..., increment; clear=false, mask=on_backend(backend, vec(selected)))
                @test solve!(sc, gamma) === nothing
            end
            reference = if method === :direct
                # The cell-integrated electric field is exact for the direct discretization.
                values = [integrated_field(p, nodes, expected_q, spacing, gamma) for p in nodes]
                ntuple(d -> vec(getindex.(values, d)), 3)
            elseif gamma != 1
                # The default one-shot solve must match the staged :potential_fd solve.
                fresh = IGF3D(; grid_size=n, T, backend, fft_flags=FFTW.ESTIMATE)
                solve!(fresh, xyz..., place(vec(expected_q)), gamma; bounds)
                electric_field(fresh, xyz)
            else
                # The initial one-shot solve has no staged result to compare yet.
                continue
            end
            field = electric_field(sc, xyz)
            for d in 1:3
                ref = reference[d]
                # Scale the absolute tolerance by the reference component's RMS.
                rtol = T === Float32 ? 3e-4 : 2e-10
                atol = rtol * norm(ref) / sqrt(length(ref))
                @test allclose(field[d], ref; rtol, atol)
            end
        end
    end
end
