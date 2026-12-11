# Prototype checks for tests and backend hooks

These two scripts are opt-in review tools. The fixtures exercise the checkers using synthetic Julia code. Both checks read package sources or method metadata without running solver workloads.

| Check | Observation on dev at `73ee87c` |
| --- | --- |
| [Test API boundary](test_api.jl) | Zero findings in seven current test files. Two older scripts from `82a7cdb` produced ten findings against the same public names. Four came from imports or qualified access in `test_gaussian.jl`, and six from calls to `SpaceCharge._particle_bounds` in `test_mesh.jl`. |
| [Backend hooks](hooks.jl) | All seven representative SIMD calls selected their extension method. The [CUDA overload](../ext/SpaceChargeCUDAExt.jl#L14) of `_deposit_add!` takes five positional arguments. The [core declarations](../src/solvers/igf3d/deposition.jl#L9) and [eight core calls](../src/solvers/igf3d/deposition.jl#L52) take six. For `(CuDeviceArray{Float32,3,AS.Global}, Float32, Int, Int, Int, Nothing)`, Julia selected the core method at line 9. The source-only check independently found the arity mismatch. |

All 23 [fixture assertions](fixtures.jl) passed. A generic three-argument hook demonstrates two failure modes. A backend overload with two arguments fails the shape check. A three-argument overload restricted to strings passes the shape check, but `which` shows that a Float32 call selects the core method.

## Coverage and upkeep

- The API checker (140 lines) compares imports and qualified names with `names(SpaceCharge)`. It follows literal top-level includes and tracks simple module aliases and recognizable solver receivers. It flagged no unrelated fields, public names, comments or quoted examples in the fixtures. It can miss factory returns, untyped arguments, generated code and ordinary fields such as `sc.params`. A public underscore-prefixed solver property could be flagged.
- The backend checker (134 lines) maintains a list of eight hooks and representative type tuples. Runtime lookup establishes dispatch only for each sampled tuple. The source fallback recognizes ordinary qualified extension definitions and compares positional counts with the core method table. Types, keywords and macro-generated definitions can escape it. An intentional extra arity can be flagged.
- The [ExplicitImports probe](explicitimports_probe.jl) (28 lines) passes the actual `test/runtests.jl` to ExplicitImports. Strict explicit-import analysis returned `nothing` for the top-level runner. Relaxed mode and qualified-access analysis found seeded references to existing private bindings in an included file. They missed an undefined qualified name and an object property. The syntax checker covers those cases when the receiver is recognizable. The fixture script adds 84 lines. Counts include comments and blank lines.

## Reproduce

Run from the repository root with Julia 1.11.7. This PowerShell example creates a separate temporary project. The versions used for the review were JuliaSyntax 1.0.2, ExplicitImports 1.15.0, SIMD 3.8.2 and CUDA 6.4.2.

```powershell
$review = julia --startup-file=no -e 'print(mktempdir(; cleanup=false))'
julia --startup-file=no "--project=$review" -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.add(["JuliaSyntax", "ExplicitImports", "SIMD", "CUDA", "SpecialFunctions", "KernelAbstractions", "FFTW", "AtomicAndPhysicalConstants"])'
julia --startup-file=no "--project=$review" quality-prototype/fixtures.jl
julia --startup-file=no "--project=$review" quality-prototype/test_api.jl
julia --startup-file=no "--project=$review" quality-prototype/explicitimports_probe.jl
julia --startup-file=no "--project=$review" quality-prototype/hooks.jl
julia --startup-file=no "--project=$review" quality-prototype/hooks.jl --source
julia --startup-file=no "--project=$review" -e 'include("quality-prototype/test_api.jl"); for f in ("test/test_gaussian.jl", "test/test_mesh.jl"); old = "82a7cdb:$f"; foreach(println, test_findings(read(`git show $old`, String), old)); end'
```

The two backend commands each exit with status 1 on this revision for the CUDA finding. The fixture and API commands exit with status 0. For the fixtures, API check and source-only hook check, the temporary project needs only this SpaceCharge checkout and JuliaSyntax.
