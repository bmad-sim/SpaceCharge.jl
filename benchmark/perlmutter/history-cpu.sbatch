#!/bin/bash
#SBATCH --job-name=spacecharge-cpu
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load julia/1.11.7
export OPENBLAS_NUM_THREADS=1

# Pin Julia to one hardware thread within the core assigned to this srun step.
srun -N1 -n1 -c1 --hint=nomultithread --cpu-bind=cores bash -c '
    cpu=$(python3 -c "import os; print(min(os.sched_getaffinity(0)))")
    exec taskset -c "$cpu" "$@"
' bash julia --startup-file=no --compiled-modules=existing --pkgimages=existing --threads=1 --project=benchmark \
    benchmark/run.jl --suite benchmark/history.jl --backend cpu --fft-threads 1 \
    --precision Float32,Float64 --measurement end_to_end --samples 5 \
    --out "$SCRATCH/spacecharge-benchmarks/$SLURM_JOB_ID" "$@"
