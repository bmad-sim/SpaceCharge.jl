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

Use the **Fixed version-history suite** command in the [benchmark runner guide](../benchmark/README.md). Copy records only from that run's history output directory. A grouped run can hold several solvers and configurations; the page displays one solver and case at a time. The standardized cross-solver comparison and scaling commands write to separate local directories. Keep those records in private scratch, along with development and smoke runs.

Official CPU history uses one pinned AMD EPYC 7763 core on a Perlmutter CPU node. GPU history uses one visible NVIDIA A100 40 GB and one pinned host core on a Perlmutter GPU node. Both use one Julia thread and one FFTW thread. Submit CPU and GPU records separately. The history build checks the resource profile and the five named configurations in the runner guide, in Float32 or Float64 with five samples each. Reviewers verify the job allocation, binding and suite. Keep multithreading studies and IGF stage diagnostics in local analysis. The local build labels its output as a private preview and allows other machines. [Perlmutter architecture](https://docs.nersc.gov/systems/perlmutter/architecture/)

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

## One-time maintainer setup

The renderer lives in `dashboard/` on `dev` and follows the package into `main`. The `benchmarks` branch tracks `runs/run-<uuid>.json` and one workflow file. Its PR builds use the proposed merge commit for records and a separate checkout of reviewed `dev` for the builder and browser assets.

When ready to publish, select **GitHub Actions** in **Settings → Pages** and allow deployments from `benchmarks` in the `github-pages` environment. After this workflow has merged into `dev`, create the new data branch once in a fresh worktree. Its initial commit contains only the workflow. The first submission adds `runs/`.

```sh
git fetch origin
git worktree add --detach ../spacecharge-benchmarks origin/dev
cd ../spacecharge-benchmarks
git switch --orphan benchmarks
git restore --source=origin/dev --staged --worktree -- .github/workflows/benchmarks.yml
git commit -m "Initialize benchmark records branch"
git push -u origin benchmarks
```

Require reviewed PRs and the **Benchmark history / build** check for `benchmarks`. Record PRs add files under `runs/`. Reserve workflow-file changes for maintainer review. GitHub evaluates a PR workflow from the proposed merge commit, so a change to the workflow changes the check itself. GitHub takes the push workflow from the accepted commit, so the workflow must be present on the data branch. [Workflow triggers](https://docs.github.com/en/actions/concepts/workflows-and-actions/workflows#workflow-triggers)

## Rebuild after a renderer change

Every accepted data push picks up the latest reviewed `dev` renderer. To rebuild the current records sooner, run `gh workflow run benchmarks.yml --ref benchmarks` once the workflow is also present on the default branch (`main`). Before then, **Re-run all jobs** on the push run for the **current** `benchmarks` tip, if it is within GitHub's 30-day rerun window. Both routes read the renderer from `dev` again. Only changes to the workflow file itself need to be copied to the data branch. [Manual runs](https://docs.github.com/actions/managing-workflow-runs/manually-running-a-workflow) · [Re-running workflows](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs)
