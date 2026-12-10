using Test
using SpaceCharge
using KernelAbstractions
using FFTW
using LinearAlgebra
using Random
using SpecialFunctions: erf
using AtomicAndPhysicalConstants: C_LIGHT, E_CHARGE, EPS_0

include("references.jl")
include("public_interface.jl")
include("direct.jl")
include("gaussian.jl")
include("barnes_hut.jl")
include("igf3d.jl")

function solver_workflows(backend, T)
    @testset "Shared public interface" begin
        public_interface(backend, T)
    end
    @testset "DirectSC" begin
        direct_fields(backend, T)
    end
    @testset "GaussianSC" begin
        gaussian_fields(backend, T)
    end
    @testset "BarnesHutSC" begin
        barnes_hut_fields(backend, T)
    end
    @testset "IGF3D" begin
        igf_fields(backend, T)
    end
end

if Base.find_package("CUDA") !== nothing
    import CUDA
end

@testset verbose=true "SpaceCharge" begin
    @testset "CPU Float64" begin
        solver_workflows(CPU(), Float64)
    end
    # Load the optional extension after the plain CPU run. Enter its world age
    # so Julia can dispatch field! with SIMD loaded in this same test process.
    @eval import SIMD
    @testset "CPU with SIMD Float32" begin
        Base.invokelatest(solver_workflows, CPU(), Float32)
    end
    if isdefined(@__MODULE__, :CUDA) && CUDA.functional()
        CUDA.allowscalar(false)
        @info "Testing CUDA" device=CUDA.name(CUDA.device())
        @testset "CUDA $T" for T in (Float32, Float64)
            solver_workflows(get_backend(CUDA.zeros(T, 1)), T)
        end
    elseif "--require-cuda" in ARGS
        error("CUDA validation requested, but a functional CUDA device is unavailable")
    else
        @info "Skipping CUDA workloads (CUDA package or device unavailable)"
    end
end
