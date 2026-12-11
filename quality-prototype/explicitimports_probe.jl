# Probe an ordinary top-level test script without running its workloads.
using ExplicitImports, Test, SpaceCharge, KernelAbstractions, FFTW, LinearAlgebra, Random
using SpecialFunctions: erf
using AtomicAndPhysicalConstants: C_LIGHT, E_CHARGE, EPS_0
using SpaceCharge: _select  # Bind the explicit-import positive control in Main.

function probe(entry)
    imports = improper_explicit_imports_nonrecursive(Main, entry)
    relaxed = improper_explicit_imports_nonrecursive(Main, entry; strict=false)
    accesses = improper_qualified_accesses_nonrecursive(Main, entry)
    qualified = [r.name for r in accesses if r.accessing_from === SpaceCharge && !r.public_access]
    explicit = [r.name for r in relaxed if r.importing_from === SpaceCharge && r.public_import === false]
    println("strict imports analyzable=", !isnothing(imports), ", relaxed private imports=", explicit,
            ", private qualified accesses=", qualified)
    return (; qualified, explicit)
end

root = normpath(@__DIR__, "..", "test")
probe(joinpath(root, "runtests.jl"))
mktempdir() do scratch
    copy = joinpath(scratch, "test")
    cp(root, copy)
    open(joinpath(copy, "references.jl"), "a") do io
        println(io, "\nusing SpaceCharge: _select\n_select\nSpaceCharge.gaussian_sc_field\nSpaceCharge._missing_probe\nhelper(x) = x._cache")
    end
    result = probe(joinpath(copy, "runtests.jl"))
    @assert :_select in result.explicit && :gaussian_sc_field in result.qualified
end
