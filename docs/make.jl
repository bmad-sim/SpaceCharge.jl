using Documenter
using SpaceCharge

makedocs(
    sitename = "SpaceCharge.jl",
    modules = [SpaceCharge],
    checkdocs = :exports,
    format = Documenter.HTML(
        prettyurls = true,
        warn_outdated = false,
        canonical = "https://bmad-sim.github.io/SpaceCharge.jl/",
        edit_link = :commit,
    ),
    pages = [
        "Home" => "index.md",
        "User Guide" => [
            "Solver interface" => "interface.md",
            "IGF3D" => "igf3d.md",
            "GaussianSC" => "gaussian.md",
            "BarnesHutSC" => "barnes-hut.md",
            "DirectSC" => "direct.md",
        ],
        "API Reference" => "api.md",
        "Developer Guide" => [
            "Implementing a solver" => "implementing.md",
            "Benchmarks" => "benchmarking.md",
        ],
    ],
)

# Documenter emits these deploydocs-only script tags even for a single manual.
# At the site root, the versions.js URL would point outside this project.
for (dir, _, files) in walkdir(joinpath(@__DIR__, "build"))
    for file in filter(f -> endswith(f, ".html"), files)
        path = joinpath(dir, file)
        html = read(path, String)
        version_scripts = r"""<script src="(?:\.\./)*(?:siteinfo|versions)\.js"></script>"""
        write(path, replace(html, version_scripts => ""))
    end
end
