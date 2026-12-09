"""Environmental GRPO on the ``injguard`` environment: registers it, then runs Halo's stock script.

    torchrun --nproc_per_node=1 competition/injguard/train_injguard.py competition/injguard/configs/<config>.yaml
"""

import injguard_env  # noqa: F401  registers "injguard"
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
