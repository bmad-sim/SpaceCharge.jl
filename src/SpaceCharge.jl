module SpaceCharge

using KernelAbstractions
using Atomix
using AbstractFFTs
using FFTW
using LinearAlgebra: mul!
using AtomicAndPhysicalConstants: C_LIGHT, EPS_0, E_CHARGE

include("interface.jl")
include("common.jl")
include("solvers/igf3d/igf3d.jl")
include("solvers/igf3d/workspace.jl")
include("solvers/igf3d/deposition.jl")
include("solvers/igf3d/interpolation.jl")
include("solvers/igf3d/green_functions.jl")
include("solvers/igf3d/potential.jl")
include("solvers/igf3d/transforms.jl")
include("solvers/igf3d/solve.jl")
include("solvers/gaussian/gaussian.jl")
include("solvers/barnes_hut/barnes_hut.jl")
include("solvers/direct/direct.jl")

export IGF3D, GaussianSC, BarnesHutSC, DirectSC, solve!, field!, deposit!

end # module SpaceCharge
