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
    @testset "IGF3D ($method)" for method in (:direct, :potential_fd)
        igf_fields(backend, T, method)
    end
end

const CUDA_AVAILABLE = try
    using CUDA
    CUDA.functional()
catch
    false
end

@testset verbose=true "SpaceCharge" begin
    @testset "CPU $T" for T in (Float32, Float64)
        solver_workflows(CPU(), T)
    end
    # Load the optional extension after the plain CPU runs. Enter its world age
    # so Julia can dispatch field! with SIMD loaded in this same test process.
    @eval import SIMD
    @testset "CPU with SIMD $T" for T in (Float32, Float64)
        Base.invokelatest(solver_workflows, CPU(), T)
    end
    if CUDA_AVAILABLE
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
