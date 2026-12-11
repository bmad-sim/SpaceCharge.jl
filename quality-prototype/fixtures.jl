using Test
include("test_api.jl")
include("hooks.jl")

@testset "API boundaries and diagnostic locations" begin
    source = """
    using SpaceCharge
    import SpaceCharge as SC
    using SC: field!,
        gaussian_sc_field as helper
    import SpaceCharge._select as sel
    @test SC._not_bound(x)
    DirectSC()._cache
    s = SpaceCharge.IGF3D()
    @test s._plan
    s = other_record()
    s._plan
    local_record._cache
    OtherModule._select(x)
    SpaceCharge.field!(x)
    # SC._comment
    "SC._text"
    quote SC._data end
    using OtherModule: _unrelated
    (x::SC.GaussianSC)._workspace
    """
    issues = test_findings(source, "fixture.jl")
    @test length(issues) == 6
    for (line, member) in [(4, "SC.gaussian_sc_field"), (5, "SpaceCharge._select"),
                           (6, "SC._not_bound"), (7, "DirectSC()._cache"),
                           (9, "s._plan"), (19, "_workspace")]
        @test any(s -> startswith(s, "fixture.jl:$line:") && occursin(member, s) &&
                       occursin("public API", s), issues)
    end
    @test isempty(test_findings("SpaceCharge.solve!(x); Other.solve!(x); obj.params; obj._x", "clean.jl"))
    @test isempty(test_findings("s = SpaceCharge.IGF3D()\ns = unrelated()\ns._cache", "rebind.jl"))
    @test isempty(test_findings("import SpaceCharge as SC\nf(SC) = SC._cache", "shadow.jl"))
    @test isempty(test_findings("using SpaceCharge\nf(DirectSC) = DirectSC()._cache", "shadow_ctor.jl"))
    mktempdir() do root
        dir = mkdir(joinpath(root, "test"))
        write(joinpath(dir, "runtests.jl"), "using SpaceCharge\nimport SpaceCharge as SC\ninclude(\"child.jl\")")
        write(joinpath(dir, "child.jl"), "s = IGF3D()\n@test s._cache\nSC._select")
        write(joinpath(dir, "orphan.jl"), "other._cache")
        @test check_tests(root) == 2
    end
end

module Example
function update!(buffer, value, slot) end
end
module Backend
import ..Example
struct Buffer end
Example.update!(buffer::Buffer, value) = nothing
Example.update!(buffer::Buffer, value::String, slot) = nothing
end

@testset "declared positional shape and representative dispatch" begin
    f = Example.update!
    base = method_shapes(f, Example)
    ext = method_shapes(f, Backend)
    @test only(base).arity == 3
    @test sort(getproperty.(ext, :arity)) == [2, 3]
    @test occursin("accepts 2 positional", only(shape_issues(base, ext)))
    @test dispatch_issue(f, Backend, (Backend.Buffer, String, Int)) === nothing
    @test occursin("selects Main.Example", dispatch_issue(f, Backend, (Backend.Buffer, Float32, Int)))
    input = """
    module ExampleExt
    @inline Example.update!(b::Buffer, v) = nothing
    function Example.update!(b::Buffer, v::T, slot)::Nothing where T
        nothing
    end
    Other.update!(b, v, slot) = nothing
    end
    """
    parsed = source_shapes(input, "ExampleExt.jl", :Example, (:update!, :absent!))
    @test getproperty.(parsed[:update!], :arity) == [2, 3]
    @test parsed[:update!][1].loc == "ExampleExt.jl:2"
    @test length(shape_issues(base, parsed[:update!])) == 1
    @test isempty(shape_issues(base, parsed[:update!][2:2]))   # Same arity can select the core.
    @test !isempty(shape_issues(base, parsed[:absent!]))
    splat = source_shapes("Example.update!(x...) = nothing", "vararg.jl", :Example, (:update!,))
    @test occursin("requires review", only(shape_issues(base, splat[:update!])))
end
