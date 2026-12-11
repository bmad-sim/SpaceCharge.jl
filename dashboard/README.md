# Benchmark history

The dashboard builds one static dataset from the grouped schema-1 JSON files written by the benchmark runner. It uses Python 3's standard library and runs in a browser without a package install. Run the following from the repository root to preview a directory of real or private test records. Choose a fresh or empty output directory.

```sh
python dashboard/build.py /path/to/run-directory /tmp/spacecharge-site
python -m http.server 8000 --bind 127.0.0.1 --directory /tmp/spacecharge-site
```

To reproduce the public build locally, run `python dashboard/build.py --perlmutter --git-order ../spacecharge-benchmarks/runs /tmp/spacecharge-history` from the reviewed code checkout, with a full `benchmarks` checkout beside it.

Open `http://127.0.0.1:8000/`. Choose a solver and toggle CPU or GPU. Float32 and Float64 share one runtime axis. IGF3D has a line for each field method and precision. When a precision has no observations its line is absent.

Each solver uses one physical case across both devices and precisions in a suite. The particle count beside the device toggle comes from the accepted records. The fixed history suite uses 10M particles for IGF3D (both methods on a 64³ mesh) and GaussianSC, 100k for BarnesHutSC, and 10k for DirectSC.

Iteration numbers are shared across solvers and devices within a suite. The first accepted observation of each distinct source revision assigns the next integer. The history build reads submission order from the branch’s first-parent Git history. A late submission keeps its place even when it contains an earlier measurement. Runs added together are ordered by recorded UTC time. A private preview outside the history checkout uses recorded UTC time throughout. For a repeated measurement in the same series and revision, the chart displays the last run in that order. Its point shows that run's sample median and measurement time, with links to the source and suite commits. The archive retains every run. Missing iterations leave a gap.

Use the runner's optional `--label "release v1.4.0"` or `--label "PR #31"` to annotate an iteration. Labels from accepted runs at the same source revision within a suite appear together above its highest visible point and in point details. The source commit identifies the iteration. Older schema-1 records can omit the label.

For each solver the dashboard selects the most recently introduced suite, then shows the latest matching hardware, software and affinity for the selected device. Both precision series use matching constructor settings for a given method. A device with no matching data shows an empty chart. Pin the suite checkout while measuring successive source revisions.

## Which runs belong here?

Use the **Fixed version-history suite** command in the [benchmark runner guide](../benchmark/README.md). A run can select any subset of the fixed suite. For example, one `IGF3D` configuration in `Float32` on the reference GPU qualifies if it uses the prescribed case and records all five `end_to_end` samples. Submit the runner's original grouped JSON from that run's history output directory. The standardized cross-solver comparison and scaling commands write to separate local directories. Keep those records in private scratch, along with development and smoke runs.

Official CPU history uses one pinned AMD EPYC 7763 core on a Perlmutter CPU node. GPU history uses one visible NVIDIA A100 40 GB and one pinned host core on a Perlmutter GPU node. Both use one Julia thread and one FFTW thread. Submit CPU and GPU records separately. The history build checks the resource profile and each submitted measurement's configuration, precision, and five samples. Reviewers verify the job allocation, binding and suite. Keep multithreading studies and IGF stage diagnostics in local analysis. The local build labels its output as a private preview and allows other machines. [Perlmutter architecture](https://docs.nersc.gov/systems/perlmutter/architecture/)

## Submit a run

Use clean source and suite checkouts and the reviewed suite under `benchmark/`. The writer identifies that directory by its Git revision; an external suite file is not identified by the record. Keep custom smoke cases and synthetic records for private previews. Check the machine name and metadata before proposing a public record.

1. Run the version-history selection and keep its printed `run-<uuid>.json`. Start a submission branch from the latest `origin/benchmarks`, for example in a separate worktree:

   ```sh
   git fetch origin benchmarks
   git worktree add -b bench/my-run ../history-submission FETCH_HEAD
   cd ../history-submission
   mkdir -p runs
   cp "$RUN_FILE" runs/  # set RUN_FILE to the runner's printed absolute path
   git add runs/
   git commit -m "Add benchmark run for the measured revision"
   git push -u origin bench/my-run
   gh pr create --base benchmarks
   ```

2. In the PR, identify the source change, suite, NERSC job ID, allocation and binding command, and configurations tested. Link the history PR from the related code PR when applicable. A reviewer checks the raw metadata, accepted suite and timing conditions. Submit a fresh run with its original UUID for a repeat measurement.
3. The PR build rejects changes or deletions to previously accepted run files and checks that the full archive builds. Merging the reviewed PR pushes to `benchmarks`, rebuilds the complete dataset and publishes it to Pages.

## Building the combined Pages site

One Pages artifact contains the [development manual](https://bmad-sim.github.io/SpaceCharge.jl/dev/), the stable manual when available, and the [benchmark dashboard](https://bmad-sim.github.io/SpaceCharge.jl/benchmarks/). The [site root](https://bmad-sim.github.io/SpaceCharge.jl/) redirects to `stable/` when configured and to `dev/` otherwise. The dashboard stays at `benchmarks/` for both versions.

Pushes to `dev` and `benchmarks` both run the [site builder](../docs/make.jl) from `dev` against the accepted records. PRs validate the combined build without deploying. Record PRs use the proposed archive and the reviewed builder.

To reproduce the combined site from the code checkout, place a full checkout of `benchmarks` at `../spacecharge-benchmarks` and run:

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
python -I dashboard/build.py --perlmutter --git-order ../spacecharge-benchmarks/runs docs/build/benchmarks
python -m http.server 8000 --bind 127.0.0.1 --directory docs/build
```

Open the manual at `http://127.0.0.1:8000/` and the dashboard at `http://127.0.0.1:8000/benchmarks/`.

## Selecting the stable manual

Leave `STABLE_TAG = nothing` until SpaceCharge 2.0.0 is registered. The `v1.3.0` tag has no manual. Tagging a release alone does not change the site.

1. Verify that the registered release tag contains this versioned builder and that its `Project.toml` version matches the tag.
2. Open a PR against `dev` that sets `const STABLE_TAG = "v2.0.0"` in [docs/make.jl](../docs/make.jl). For subsequent releases, update that one tag.
3. Run the combined build above. Check that the root opens `stable/`, the picker switches between `stable/` and `dev/`, and `benchmarks/` loads. Merging the reviewed change publishes the selected release.

Each build checks out the selected tag in a temporary directory and builds its own manual with its own package. A missing or mismatched tag fails the build.

## Synchronizing the records branch

The orphan `benchmarks` branch keeps its records and one workflow file. After a change to [the Pages workflow](../.github/workflows/benchmarks.yml) merges into `dev`, copy the reviewed file in a separate PR based on the latest `origin/benchmarks`. In that submission checkout:

```sh
git fetch origin dev
git restore --source=FETCH_HEAD -- .github/workflows/benchmarks.yml
git add .github/workflows/benchmarks.yml
git commit -m "Sync the reviewed Pages workflow"
git push -u origin HEAD
gh pr create --base benchmarks
```

Changes confined to the site builder or release selection need no workflow sync. Keep **Benchmark history / build** as the record PR check. The `github-pages` environment must permit `dev` and `benchmarks` for publication. The build and archive checks run independently of deployment approval.
