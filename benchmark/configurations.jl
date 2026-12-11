function igf_configuration(method, nmesh, cases)
    name = "$(replace(string(method), '_' => '-'))-$nmesh"
    settings = (; grid_size=(nmesh, nmesh, nmesh), field_method=method, cache_green=false)
    return (; solver=IGF3D, name, settings, cases)
end

function tree_configuration(depth, order, cases)
    settings = (; depth, order, max_roots=64, softening_fraction=0.5)
    return (; solver=BarnesHutSC, name="depth$depth-order$order", settings, cases)
end

let tree_cases = ("gaussian-1k", "gaussian-10k", "gaussian-100k", "gaussian-1m")
    all_cases = (tree_cases..., "gaussian-10m")
    mesh_sweep = ("gaussian-1m",)
    tree_sweep = ("gaussian-100k",)
    [
        igf_configuration(:direct, 64, all_cases),
        igf_configuration(:potential_fd, 64, all_cases),
        igf_configuration(:direct, 32, mesh_sweep),
        igf_configuration(:potential_fd, 32, mesh_sweep),
        igf_configuration(:direct, 128, mesh_sweep),
        igf_configuration(:potential_fd, 128, mesh_sweep),
        tree_configuration(3, 2, tree_cases),
        tree_configuration(2, 2, tree_sweep),
        tree_configuration(3, 0, tree_sweep),
        (; solver=GaussianSC, name="fit", settings=(;), cases=all_cases),
        (; solver=DirectSC, name="pairwise", settings=(; softening_length=0.0),
           cases=("gaussian-1k", "gaussian-10k")),
    ]
end
