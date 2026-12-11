using Dates, JSON, UUIDs

function run_metadata(gpu)
    source_dir = pkgdir(SpaceCharge)
    suite_dir = @__DIR__
    source_commit = readchomp(`git -C $source_dir rev-parse HEAD`)
    suite_commit = readchomp(`git -C $suite_dir log -1 --format=%H -- .`)
    machine = (; name=gethostname(), os=string(Sys.KERNEL), arch=string(Sys.ARCH),
               cpu=first(Sys.cpu_info()).model, logical_cpus=Sys.CPU_THREADS,
               threads=Threads.nthreads(), fft_threads=FFTW.get_num_threads())
    if Sys.islinux() && isfile("/proc/self/status")
        allowed = match(r"(?m)^Cpus_allowed_list:[ \t]*(\S+)", read("/proc/self/status", String))
        if !isnothing(allowed)
            machine = (; machine..., cpu_allowed_list=String(allowed.captures[1]))
        end
    end
    packages = Dict(string(nameof(m)) => string(pkgversion(m))
                    for m in (SpaceCharge, KernelAbstractions, FFTW, CUDA, BenchmarkTools, JSON, SIMD))
    software = (; julia=string(VERSION), packages, fft_provider=string(FFTW.get_provider()))
    if gpu
        dev = CUDA.device()
        machine = (; machine..., gpu=(; model=CUDA.name(dev), device=CUDA.deviceid(dev),
                    visible_devices=length(CUDA.devices()), memory_bytes=Int(CUDA.totalmem(dev))))
        software = (; software..., cuda=(; driver_api=string(CUDA.driver_version()),
                     driver=CUDA.has_nvml() ? string(CUDA.NVML.driver_version()) : nothing,
                     runtime=string(CUDA.runtime_version())))
    end
    dirty = !isempty(readchomp(`git -C $source_dir status --porcelain`))
    suite_dirty = !isempty(readchomp(`git -C $suite_dir status --porcelain -- .`))
    return (; schema=1, source_commit, source_dirty=dirty, suite_commit, suite_dirty,
            measured_at_utc=string(now(UTC), "Z"), machine, software)
end

function write_record(directory, record)
    mkpath(directory)
    path = joinpath(abspath(directory), "run-$(uuid4()).json")
    mktemp(directory) do temp, io
        JSON.json(io, record; pretty=2)
        println(io)
        close(io)
        mv(temp, path)
    end
    return path
end
