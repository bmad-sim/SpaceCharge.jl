let suite = include("suite.jl")
    selections = (
        ("direct-64", "gaussian-10m"),
        ("potential-fd-64", "gaussian-10m"),
        ("fit", "gaussian-10m"),
        ("depth3-order2", "gaussian-100k"),
        ("pairwise", "gaussian-10k"),
    )
    configurations = map(selections) do (name, case_name)
        cfg = only(c for c in suite.configurations if c.name == name && case_name in c.cases)
        (; cfg..., cases=(case_name,))
    end
    cases = Dict(name => suite.cases[name] for (_, name) in selections)
    (; cases, configurations)
end
