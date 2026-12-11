using JuliaSyntax
import JuliaSyntax as JS
import SpaceCharge

const ROOT = normpath(@__DIR__, "..")
const SOLVERS = Set(["IGF3D", "DirectSC", "GaussianSC", "BarnesHutSC"])
const PUBLIC_NAMES = Set(string.(names(SpaceCharge)))
nodes(n) = something(JS.children(n), ())
spelling(n) = String(strip(JS.sourcetext(n)))

# A deliberately local receiver rule. Never infer ownership from a field name.
function solver_value(n, bindings)
    kind(n) in (K"call", K"::") || return false
    t = kind(n) == K"call" ? n[1] : n[end]
    kind(t) == K"Identifier" && return get(bindings, spelling(t), nothing) == :constructor
    return kind(t) == K"." && get(bindings, spelling(t[1]), nothing) == :package && spelling(t[2]) in SOLVERS
end

function forget_binders!(bindings, n)
    k = kind(n)
    if k == K"Identifier"
        delete!(bindings, spelling(n))
    elseif k in (K"::", K"where", K"=")
        forget_binders!(bindings, n[1])
    elseif k in (K"tuple", K"call", K"parameters", K"block", K"...")
        foreach(child -> forget_binders!(bindings, child), nodes(n))
    end
end

function test_findings(source, file; bindings=Dict("SpaceCharge" => :package), on_include=nothing)
    findings = String[]
    function report(n, expr, reason)
        push!(findings, "$file:$(JS.source_line(n)): $expr $reason. Test an observable result through the public API.")
    end
    function check_member(n, owner)
        name = spelling(n)
        name in PUBLIC_NAMES || report(n, "$owner.$name", "is outside the declared public API")
    end
    function check_path(path, bindings)
        parts = nodes(path)
        length(parts) >= 2 && get(bindings, spelling(first(parts)), nothing) == :package || return
        check_member(parts[2], spelling(first(parts)))
    end
    function visit(n, bindings, solvers)
        k = kind(n)
        if k in (K"quote", K"inert")
            return
        elseif k in (K"using", K"import")
            for item in nodes(n)
                if kind(item) == K":"
                    path = item[1]
                    check_path(path, bindings)
                    owner = spelling(path)
                    if get(bindings, owner, nothing) == :package
                        for member in item[2:end]
                            path = kind(member) == K"as" ? member[1] : member
                            check_member(path[1], owner)
                            if spelling(path[1]) in SOLVERS
                                local_name = kind(member) == K"as" ? member[2] : path[1]
                                bindings[spelling(local_name)] = :constructor
                            end
                        end
                    end
                else
                    path = kind(item) == K"as" ? item[1] : item
                    check_path(path, bindings)
                    if get(bindings, spelling(path), nothing) == :package
                        kind(item) == K"as" && (bindings[spelling(item[2])] = :package)
                        if k == K"using"
                            foreach(name -> bindings[name] = :constructor, SOLVERS)
                        end
                    end
                end
            end
            return
        elseif k == K"." && JS.numchildren(n) == 2
            receiver, field = n[1], n[2]
            if get(bindings, spelling(receiver), nothing) == :package
                check_member(field, spelling(receiver))
            elseif startswith(spelling(field), "_") &&
                   (spelling(receiver) in solvers || solver_value(receiver, bindings))
                report(field, spelling(n), "accesses an underscore-prefixed solver property")
            end
        end
        if k in (K"toplevel", K"block")
            local_solvers = copy(solvers)
            for stmt in nodes(n)
                if k == K"toplevel" && on_include !== nothing && kind(stmt) == K"call" &&
                   JS.numchildren(stmt) == 2 && spelling(stmt[1]) == "include" && kind(stmt[2]) == K"string"
                    path = Expr(stmt[2])
                    path isa String && on_include(path, bindings)
                end
                visit(stmt, bindings, local_solvers)
                if kind(stmt) == K"=" && kind(stmt[1]) == K"Identifier"
                    name = spelling(stmt[1])
                    delete!(bindings, name)
                    delete!(local_solvers, name)
                    solver_value(stmt[2], bindings) && push!(local_solvers, name)
                else
                    # Do not carry a receiver through an unanalysed control-flow join.
                    empty!(local_solvers)
                end
            end
        else
            nested = k in (K"function", K"->", K"let", K"for", K"while", K"module", K"do", K"generator")
            if nested
                bindings = copy(bindings)
                solvers = Set{String}()
                forget_binders!(bindings, n[1])
            end
            foreach(child -> visit(child, bindings, solvers), nodes(n))
        end
    end
    visit(parseall(SyntaxNode, source; filename=file), bindings, Set{String}())
    return findings
end

function check_tests(root=ROOT)
    files = sort([joinpath(dir, f) for (dir, _, names) in walkdir(joinpath(root, "test"))
                  for f in names if endswith(f, ".jl")])
    seen, findings = Set{String}(), String[]
    function scan(path, bindings=Dict("SpaceCharge" => :package))
        (path in files && path ∉ seen) || return
        push!(seen, path)
        follow(name, scope) = scan(normpath(dirname(path), name), scope)
        append!(findings, test_findings(read(path, String), relpath(path, root);
                                        bindings, on_include=follow))
    end
    scan(joinpath(root, "test", "runtests.jl"))
    foreach(scan, files)
    sort!(findings)
    foreach(println, findings)
    println("Test API: $(length(files)) files, $(length(findings)) findings")
    return length(findings)
end

if abspath(PROGRAM_FILE) == @__FILE__
    @assert realpath(pkgdir(SpaceCharge)) == realpath(ROOT)
    exit(iszero(check_tests()) ? 0 : 1)
end
