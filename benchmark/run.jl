using SpaceCharge, BenchmarkTools, CUDA, FFTW
import SIMD
using KernelAbstractions: KernelAbstractions, get_backend

include("records.jl")
include("solvers/igf3d.jl")

const USAGE = """
Usage: julia --startup-file=no --project=benchmark benchmark/run.jl [options]
  --suite FILE           Julia case/configuration definitions (default: benchmark/suite.jl)
  --solver NAMES         Comma-separated solver type names
  --case NAMES           Comma-separated physical case names
  --configuration NAMES  Comma-separated configuration names
  --backend cpu,cuda     Selected backends (default: cpu)
  --precision Float64    Float32, Float64 or both comma-separated (default: Float64)
  --fft-threads N        CPU FFTW threads (default: 1)
  --measurement NAMES    end_to_end (default), igf3d.deposit, igf3d.grid_solve, igf3d.interpolate
  --samples N            Timed repetitions per measurement (default: 5)
  --label TEXT           Optional run label (for example, a release or PR name)
  --out DIRECTORY        Destination for one new JSON file (default: Julia depot scratch)
With no selectors, run all case/configuration pairs declared by the suite.
"""

function parse_cli(args)
    defaults = Dict("suite" => joinpath(@__DIR__, "suite.jl"),
                    "solver" => "", "case" => "", "configuration" => "",
                    "backend" => "cpu", "precision" => "Float64", "samples" => "5",
                    "measurement" => "end_to_end", "fft-threads" => "1", "label" => "",
                    "out" => joinpath(first(DEPOT_PATH), "scratchspaces", "spacecharge-benchmarks"))
    iseven(length(args)) || error("Each option needs a value. See --help.")
    for i in 1:2:length(args)
        flag, value = args[i], args[i+1]
        startswith(flag, "--") && haskey(defaults, flag[3:end]) || error("Unknown flag: $flag")
        !isempty(value) && !startswith(value, "--") || error("Missing value for $flag")
        defaults[flag[3:end]] = value
    end
    return defaults
end

function selected_names(value, available, label)
    isempty(value) && return collect(available)
    names = unique(strip.(split(value, ',')))
    unknown = setdiff(names, available)
    isempty(unknown) || error("Unknown $label: $(join(unknown, ", "))")
    return names
end

solver_name(cfg) = string(nameof(cfg.solver))

function check_case(beam, T)
    length(beam.sources) == 4 && length(beam.points) == 3 ||
        error("A case needs x, y, z, charge and three evaluation coordinates")
    for vectors in (beam.sources, beam.points)
        expected = (Base.OneTo(length(first(vectors))),)
        all(v -> v isa AbstractVector{T} && axes(v) == expected, vectors) ||
            error("Case vectors must have the requested precision and matching one-based axes")
    end
end

function measure(cfg, beam, T, gpu, samples, name)
    device = get_backend(last(beam.sources))
    solver = cfg.solver(; cfg.settings..., T, backend=device)
    outputs = ntuple(_ -> similar(first(beam.points)), 3)
    operation = if name == "end_to_end"
        () -> begin
            solve!(solver, beam.sources..., beam.gamma)
            field!(outputs..., solver, beam.points...)
        end
    else
        igf_stage(name, solver, beam, outputs)
    end
    function completed_operation()
        operation()
        # Avoid a host scheduler handoff when the benchmark is pinned to one core.
        gpu && CUDA.synchronize(; blocking=true)
        return nothing
    end
    return sample_times_ms(completed_operation, samples)
end

function sample_times_ms(operation, samples)
    for _ in 1:5
        operation()
    end
    bench = @benchmarkable $operation() evals=1 seconds=2.0
    times_ns = Float64[]
    # A trial may hit its time budget early. Continue until the record is complete.
    while length(times_ns) < samples
        trial = run(bench; samples=samples-length(times_ns))
        append!(times_ns, trial.times)
    end
    return times_ns ./ 1e6
end

function run_matrix(suite, opts)
    configs = suite.configurations
    solvers = selected_names(opts["solver"], unique(solver_name.(configs)), "solver")
    names = selected_names(opts["configuration"], unique([c.name for c in configs]), "configuration")
    cases = selected_names(opts["case"], sort(collect(keys(suite.cases))), "case")
    backends = selected_names(lowercase(opts["backend"]), ["cpu", "cuda"], "backend")
    precisions = selected_names(opts["precision"], ["Float32", "Float64"], "precision")
    operations = selected_names(opts["measurement"], ("end_to_end", IGF_STAGES...), "measurement")
    samples = parse(Int, opts["samples"])
    samples > 0 || error("--samples must be positive")
    selected = filter(c -> solver_name(c) in solvers && c.name in names, configs)
    trials = [(; cfg, name) for cfg in selected for name in operations
              if name == "end_to_end" || cfg.solver === IGF3D]
    any(t -> !isdisjoint(t.cfg.cases, cases), trials) ||
        error("No declared case/configuration pair matches the selected measurements")
    if "cuda" in backends
        CUDA.functional() || error("CUDA was requested but is unavailable")
        CUDA.allowscalar(false)
    end

    fft_threads = parse(Int, opts["fft-threads"])
    fft_threads > 0 || error("--fft-threads must be positive")
    FFTW.set_num_threads(fft_threads)
    metadata = run_metadata("cuda" in backends)
    label = get(opts, "label", "")
    if !isempty(label)
        metadata = (; metadata..., label)
    end
    measurements = NamedTuple[]
    for case_name in cases
        matched = filter(t -> case_name in t.cfg.cases, trials)
        isempty(matched) && continue
        for precision in precisions
            T = precision == "Float32" ? Float32 : Float64
            host = suite.cases[case_name](T)
            check_case(host, T)
            for backend in backends
                gpu = backend == "cuda"
                place = gpu ? CuArray : identity
                sources = map(place, host.sources)
                points = host.points === host.sources[1:3] ? sources[1:3] : map(place, host.points)
                beam = (; sources, points, gamma=T(host.gamma))
                for (cfg, name) in matched
                    if cfg.solver === IGF3D && get(cfg.settings, :cache_green, nothing) !== false
                        error("IGF3D configuration $(cfg.name) must specify cache_green=false")
                    end
                    println("Running $case_name / $(solver_name(cfg)) / $(cfg.name) / $backend / $precision / $name")
                    times = measure(cfg, beam, T, gpu, samples, name)
                    push!(measurements, (; case=(name=case_name, npart=length(last(sources))),
                          solver=solver_name(cfg), configuration=(; name=cfg.name, cfg.settings...),
                          backend=gpu ? "CUDA" : "CPU", precision, measurement=name,
                          samples_ms=times))
                end
            end
        end
    end
    path = write_record(opts["out"], (; metadata..., measurements))
    println("Wrote $(length(measurements)) measurements to $path")
    return path
end

if abspath(PROGRAM_FILE) == @__FILE__
    if "--help" in ARGS
        print(USAGE)
    else
        options = parse_cli(ARGS)
        suite_file = abspath(options["suite"])
        isfile(suite_file) || error("Suite file missing: $suite_file. Supply --suite FILE.")
        suite = include(suite_file)
        run_matrix(suite, options)
    end
end
