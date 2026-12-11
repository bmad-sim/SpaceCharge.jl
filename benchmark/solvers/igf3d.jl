const IGF_STAGES = ("igf3d.deposit", "igf3d.grid_solve", "igf3d.interpolate")

function igf_stage(name, solver::IGF3D, beam, outputs)
    # Establish geometry, a deposited charge grid and a prepared field before timing.
    solve!(solver, beam.sources..., beam.gamma)
    if name == "igf3d.deposit"
        return () -> deposit!(solver, beam.sources...)
    elseif name == "igf3d.grid_solve"
        return () -> solve!(solver, beam.gamma)
    elseif name == "igf3d.interpolate"
        return () -> field!(outputs..., solver, beam.points...)
    end
    error("Unknown IGF measurement: $name")
end
