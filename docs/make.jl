using Documenter
using SpaceCharge

const SITE = joinpath(@__DIR__, "build")
const CHANNEL = ARGS == ["--stable"] ? "stable" : "dev"

# Start with a fresh site, including when rebuilding after a layout change.
rm(SITE; force=true, recursive=true)

makedocs(
    build = joinpath("build", CHANNEL),
    sitename = "SpaceCharge.jl",
    modules = [SpaceCharge],
    checkdocs = :exports,
    format = Documenter.HTML(
        prettyurls = true,
        warn_outdated = false,
        canonical = "https://bmad-sim.github.io/SpaceCharge.jl/$CHANNEL/",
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

# Build main's manual in its own package environment once it has a docs builder.
function build_stable()
    mktempdir() do dir
        repo = "https://github.com/bmad-sim/SpaceCharge.jl.git"
        run(`git clone --depth=1 --no-tags --branch main $repo $dir`)
        isfile(joinpath(dir, "docs", "make.jl")) || return false
        cd(dir) do
            setup = "using Pkg; Pkg.develop(path=\".\"); Pkg.instantiate()"
            run(`$(Base.julia_cmd()) --project=docs -e $setup`)
            run(`$(Base.julia_cmd()) --project=docs docs/make.jl --stable`)
            cp("docs/build/stable", joinpath(SITE, "stable"))
        end
        return true
    end
end

# Use Documenter's version selector and redirect in the existing Pages artifact.
Documenter.HTMLWriter.generate_siteinfo_file(joinpath(SITE, CHANNEL), CHANNEL, CHANNEL == "dev")
if CHANNEL == "dev"
    versions = build_stable() ? ["stable", "dev"] : ["dev"]
    Documenter.HTMLWriter.generate_version_file(joinpath(SITE, "versions.js"), versions)
    Documenter.HTMLWriter.generate_redirect_file(joinpath(SITE, "index.html"), versions)
end
