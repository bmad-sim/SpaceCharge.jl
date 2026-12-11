using JuliaSyntax
import JuliaSyntax as JS
import SpaceCharge

const HOOKS = (
    SIMD = (:_select, :_bh_gather, :_bh_floor_int, :_bh_float,
            :_gsc_field_cpu!, :_bh_field_cpu!, :_direct_field_cpu!),
    CUDA = (:_deposit_add!,),
)

# Type tuples describe individual calls. Construct no arrays or solver objects.
function witnesses(pkg, backend, lib)
    T = Float32
    if backend == :CUDA
        A = lib.CuDeviceArray{T,3,lib.AS.Global}
        return ( _deposit_add! = (A, T, Int, Int, Int, Nothing), )
    end
    V, I = lib.Vec{8,T}, lib.Vec{8,Int}
    A = Vector{T}
    return (
        _select = (lib.Vec{8,Bool}, V, V),
        _bh_gather = (A, I), _bh_floor_int = (V,), _bh_float = (I, Type{T}),
        _gsc_field_cpu! = (A, A, A, Nothing, T, pkg.GaussianSCParams{T}, A, A, A, Nothing),
        _bh_field_cpu! = (A, A, A, Nothing, T, pkg.BarnesHutSCParams{T,2}, A, A, A, A, Nothing),
        _direct_field_cpu! = (A, A, A, Nothing, T, pkg.DirectSCParams{T}, A, A, A, A, A, A, A, Nothing),
    )
end

location(m) = "$(m.file):$(m.line)"
method_shapes(f, owner) = [(arity=m.isva ? nothing : Int(m.nargs)-1, loc=location(m))
                           for m in methods(f) if m.module === owner]

# Only ordinary module-level Pkg.hook(...) definitions and @inline/@noinline wrappers.
# A missing declaration or an unsupported shape is always visible in the result.
function source_shapes(source, file, owner, names)
    shapes = Dict(key => NamedTuple[] for key in names)
    function visit(n)
        k = kind(n)
        if k in (K"module", K"block", K"toplevel") ||
           (k == K"macrocall" && JS.sourcetext(n[1]) in ("inline", "noinline"))
            foreach(visit, something(JS.children(n), ()))
        elseif k == K"function"
            sig = n[1]
            while kind(sig) in (K"where", K"::")
                sig = sig[1]
            end
            kind(sig) == K"call" || return
            callee = sig[1]
            kind(callee) == K"." && JS.sourcetext(callee[1]) == string(owner) || return
            name = Symbol(JS.sourcetext(callee[2]))
            haskey(shapes, name) || return
            fixed = all(a -> kind(a) in (K"Identifier", K"::"), sig[2:end])
            arity = fixed ? JS.numchildren(sig)-1 : nothing
            push!(shapes[name], (; arity, loc="$file:$(JS.source_line(n))"))
        end
    end
    visit(parseall(SyntaxNode, source; filename=file))
    return shapes
end

function shape_issues(base, ext)
    isempty(base) && return ["core method absent"]
    isempty(ext) && return ["extension method absent or unrecognized"]
    any(s -> isnothing(s.arity), base) && return ["core varargs require review"]
    expected = sort!(unique(s.arity for s in base))
    issues = String[]
    for s in ext
        if isnothing(s.arity)
            push!(issues, "$(s.loc): extension signature requires review")
        elseif s.arity ∉ expected
            push!(issues, "$(s.loc): extension accepts $(s.arity) positional arguments, core declares $expected at $(join(getproperty.(base, :loc), ", "))")
        end
    end
    return issues
end

function dispatch_issue(f, ext, types)
    hasmethod(f, types) || return "no unique applicable method for $types"
    selected = which(f, types)
    selected.module === ext && return nothing
    return "$types selects $(selected.module) at $(location(selected)), expected $ext"
end

function check_backend(backend, lib)
    extname = Symbol("SpaceCharge", backend, "Ext")
    ext = Base.get_extension(SpaceCharge, extname)
    loaded = !isnothing(lib) && !isnothing(ext)
    file = joinpath("ext", "$extname.jl")
    names = HOOKS[backend]
    if loaded
        samples = witnesses(SpaceCharge, backend, lib)
    else
        path = joinpath(pkgdir(SpaceCharge), file)
        shapes = source_shapes(read(path, String), file, :SpaceCharge, names)
    end
    mode = loaded ? "method table + representative dispatch" : "source arity only"
    failures = 0
    for name in names
        if !isdefined(SpaceCharge, name)
            println("$backend.$name: missing core binding")
            failures += 1
            continue
        end
        f = getproperty(SpaceCharge, name)
        core = method_shapes(f, SpaceCharge)
        methods_ext = loaded ? method_shapes(f, ext) : shapes[name]
        issues = shape_issues(core, methods_ext)
        if loaded
            issue = dispatch_issue(f, ext, samples[name])
            isnothing(issue) || push!(issues, issue)
        end
        println("$backend.$name [$mode] ", isempty(issues) ? "OK" : join(issues, " | "))
        failures += !isempty(issues)
    end
    return failures
end

if abspath(PROGRAM_FILE) == @__FILE__
    @assert realpath(pkgdir(SpaceCharge)) == realpath(joinpath(@__DIR__, ".."))
    ARGS in (String[], ["--source"]) || error("usage: hooks.jl [--source]")
    libraries = Dict{Symbol,Union{Nothing,Module}}()
    for backend in keys(HOOKS)
        libraries[backend] = if isempty(ARGS)
            try
                @eval import $backend
                getproperty(Main, backend)
            catch err
                @warn "Could not load optional backend; checking source arity" backend exception=err
                nothing
            end
        end
    end
    exit(iszero(sum(check_backend(b, libraries[b]) for b in keys(HOOKS))) ? 0 : 1)
end
