module SpaceCharge

using KernelAbstractions
using Atomix
using AbstractFFTs
using FFTW
using LinearAlgebra: mul!
using AtomicAndPhysicalConstants: C_LIGHT, EPS_0, E_CHARGE

include("interface.jl")
include("common.jl")
include("solvers/fftigf/solver.jl")
include("solvers/fftigf/workspace.jl")
include("solvers/fftigf/deposition.jl")
include("solvers/fftigf/interpolation.jl")
include("solvers/fftigf/green_functions.jl")
include("solvers/fftigf/potential.jl")
include("solvers/fftigf/transforms.jl")
include("solvers/fftigf/solve.jl")
include("solvers/gaussian/gaussian.jl")
include("solvers/barnes_hut/barnes_hut.jl")
include("solvers/direct/direct.jl")

export FFTIGF, GaussianSC, BarnesHutSC, DirectSC, solve!, field!, deposit!
export unsafe_solve!, unsafe_field!

end # module SpaceCharge
