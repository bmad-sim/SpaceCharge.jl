using Documenter
using SpaceCharge
using TOML

# After registration, pin the release tag here in a reviewed change on dev.
const STABLE_TAG = nothing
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

# Build the tag's own manual against its own package in a separate Julia process.
function build_stable(tag)
    occursin(r"^v[0-9]+\.[0-9]+\.[0-9]+$", tag) || error("Expected a release tag, got $tag")
    mktempdir() do dir
        repo = "https://github.com/bmad-sim/SpaceCharge.jl.git"
        run(`git clone --depth=1 --branch $tag $repo $dir`)
        cd(dir) do
            head = readchomp(`git rev-parse HEAD`)
            head == readchomp(`git rev-list -1 refs/tags/$tag`) || error("Expected tag $tag")
            version = TOML.parsefile("Project.toml")["version"]
            tag == "v$version" || error("Project version $version does not match $tag")
            isfile("docs/make.jl") || error("$tag has no manual")
            setup = "using Pkg; Pkg.develop(path=\".\"); Pkg.instantiate()"
            run(`$(Base.julia_cmd()) --project=docs -e $setup`)
            run(`$(Base.julia_cmd()) --project=docs docs/make.jl --stable`)
            cp("docs/build/stable", joinpath(SITE, "stable"))
        end
    end
end

# Use Documenter's version selector and redirect in the existing Pages artifact.
Documenter.HTMLWriter.generate_siteinfo_file(joinpath(SITE, CHANNEL), CHANNEL, CHANNEL == "dev")
if CHANNEL == "dev"
    versions = ["dev"]
    if STABLE_TAG !== nothing
        build_stable(STABLE_TAG)
        pushfirst!(versions, "stable")
    end
    Documenter.HTMLWriter.generate_version_file(joinpath(SITE, "versions.js"), versions)
    Documenter.HTMLWriter.generate_redirect_file(joinpath(SITE, "index.html"), versions)
end
