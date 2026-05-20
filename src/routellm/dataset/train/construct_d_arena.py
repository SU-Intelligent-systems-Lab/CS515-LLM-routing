"""Construct normalized D_arena pairwise preference samples."""

from routellm.dataset.train.construct_common import run_construct_cli
from routellm.dataset.train.specs import TrainingSource


if __name__ == "__main__":
    run_construct_cli(TrainingSource.ARENA)
