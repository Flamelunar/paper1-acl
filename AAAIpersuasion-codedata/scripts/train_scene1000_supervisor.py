"""Schedule the scene-1000 GRPO experiment on physical GPUs 0 and 1."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import scripts.train_parallel_supervisor as supervisor

supervisor.TRAIN_GPU_CANDIDATES = (0, 1)
supervisor.MAX_JOBS_PER_GPU = 1
supervisor.MAX_PARALLEL_TRAIN_JOBS = 2
supervisor.TRAIN_MAX_UTILIZATION = 100
# These two models already ran alongside the BF16 shared inference service.
supervisor.TRAIN_MIN_FREE_MIB = 28 * 1024

if __name__ == '__main__':
    supervisor.main()
