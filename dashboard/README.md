# Benchmark history

The dashboard builds one static dataset from the grouped schema-1 JSON files written by the benchmark runner. It uses Python 3's standard library and runs in a browser without a package install. Run the following from the repository root to preview a directory of real or private test records. Choose a fresh or empty output directory.

```sh
python dashboard/build.py /path/to/run-directory /tmp/spacecharge-site
python -m http.server 8000 --bind 127.0.0.1 --directory /tmp/spacecharge-site
```

Open `http://127.0.0.1:8000/`. An empty input directory displays the empty history. Each bar is the median of one measurement's `samples_ms`. Repeated runs have separate bars and links to the measured source commit and the original JSON. The dataset contains only observed measurements.

## Read the charts

- **Revision history** holds the physical case (including particle count), solver and full named configuration fixed. Revision order follows the first selected observation of each commit. The record timestamp is the measurement date.
- **Scaling** fixes source revision, solver, precision and measurement. Choose the dimension to vary:
  - **Particle count** groups phase 2's `gaussian-1k`, `gaussian-10k` and `gaussian-100k` when the recorded counts match their definitions. Other cases keep their exact names. Additional case properties, the full solver configuration and the machine profile stay fixed.
  - **Constructor setting** fixes the exact physical case and all other constructor settings. Tuple settings such as `grid_size` retain their dimensions.
  - **Matched threads** compares CPU runs where Julia and FFTW each used the indicated count. Select the widest observed CPU affinity mask. Smaller runs must use the corresponding prefix of the same ordered cores, with one allowed CPU per thread. Runs without recorded affinity have their own selection. The physical case and full solver configuration stay fixed.
- **Solver comparison** holds source revision and physical case fixed. Choose one measured configuration per solver. The labels show the actual settings. These are timings for different physical models and do not establish equal accuracy.

All views select one suite revision, backend, hardware/software profile, precision and measurement. Expand **Environment details** for the CPU, thread counts, Julia and package versions, FFT provider, and reported CUDA device and runtime for GPU measurements. CPU comparisons use CPU metadata even when the same invocation also measured CUDA.

## Official reference profiles

Accepted history is for NERSC Perlmutter. Use one AMD EPYC 7763 socket on a CPU node, pinned to physical cores. Routine CPU history uses 1, 8 and 64 cores. An optional scaling run uses 1, 2, 4, 8, 16, 32 and 64 cores for a representative configuration. Set Julia and FFTW threads to the selected physical-core count and retain the same core ordering as the allocation grows. For CUDA use one visible NVIDIA A100 40 GB on a GPU node. Submit CPU and GPU invocations separately. [Perlmutter architecture](https://docs.nersc.gov/systems/perlmutter/architecture/)

The history workflow builds with `--perlmutter` to check reported hardware and thread counts. Reviewers verify the NERSC job allocation, socket placement and binding from the submission. Matching Perlmutter compute nodes share a series; original hostnames remain in each raw JSON. The local preview command above keeps individual machine identities and accepts other hardware.

## Submit a run

Use clean source and suite checkouts and the reviewed suite under `benchmark/`. The writer identifies that directory by its Git revision; an external suite file is not identified by the record. Keep custom smoke cases and synthetic records for private previews. Check the machine name and metadata before proposing a public record.

1. Run the benchmark and keep its printed `run-<uuid>.json`. Start a submission branch from the latest `origin/bench-history`, for example in a separate worktree:

   ```sh
   git fetch origin bench-history
   git worktree add -b bench/my-run ../history-submission FETCH_HEAD
   cd ../history-submission
   mkdir -p runs
   cp "$RUN_FILE" runs/  # set RUN_FILE to the runner's printed absolute path
   git add runs/
   git commit -m "Add benchmark run for the measured revision"
   git push -u origin bench/my-run
   gh pr create --base bench-history
   ```

2. In the PR, identify the source change, suite, NERSC job ID, allocation and binding command, and configurations tested. Link the history PR from the related code PR when applicable. A reviewer checks the raw metadata, accepted suite and timing conditions. Submit a fresh run with its original UUID for a repeat measurement.
3. The PR build rejects changes or deletions to previously accepted run files and checks that the full archive builds. Merging the reviewed PR pushes to `bench-history`, rebuilds the complete dataset and publishes it to Pages.

## One-time maintainer setup

Creating the history branch and enabling Pages are separate maintainer decisions. After the dashboard code is merged, use these steps when publication is wanted:

1. In repository **Settings → Pages**, select **GitHub Actions** as the build source. Allow `bench-history` to deploy in the `github-pages` environment's deployment branch rules.
2. Create `bench-history` from the reviewed `dev` commit containing both `dashboard/` and `.github/workflows/bench-history.yml`. For example, run `git fetch origin dev`, then `git push origin FETCH_HEAD:refs/heads/bench-history` **once for a new branch**. Require reviewed PRs and the history build on that branch to enforce append-only submissions.
3. Carry future changes to the workflow or `dashboard/` from reviewed code into `bench-history` with a maintenance PR. Preserve `runs/` when updating the renderer.

GitHub reads push workflows from the pushed revision. Keeping the workflow on `bench-history` makes an accepted merge trigger the rebuild even when the default branch is `main`. History PRs only build a preview for validation; the Pages upload and deployment are restricted to pushes to the history branch. [Workflow triggers](https://docs.github.com/en/actions/concepts/workflows-and-actions/workflows#workflow-triggers) · [Custom Pages workflows](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
