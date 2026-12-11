using Random: MersenneTwister, randn

# Generate one host Float64 realization for a given particle count. All solver,
# precision and device selections start from these physical values.
function gaussian_beam(T, npart)
    rng = MersenneTwister(42)
    xyz = ntuple(_ -> convert(Vector{T}, 0.001 .* randn(rng, npart)), 3)
    charge = fill(T(1e-9 / npart), npart)
    return (; sources=(xyz..., charge), points=xyz, gamma=T(10))
end

Dict(name => (T -> gaussian_beam(T, n)) for (name, n) in
     (("gaussian-1k", 1_000), ("gaussian-10k", 10_000), ("gaussian-100k", 100_000),
      ("gaussian-1m", 1_000_000), ("gaussian-10m", 10_000_000)))
