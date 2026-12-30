"""Structure-stage schedule that trains only the conditioning path.

The image projection, cross-attention and its norm train; every other weight
keeps its released value. For Minecraft-only data.
"""

from cobbleflow.training import Config


def get_config() -> Config:
    return Config(
        trainable="conditioning",
        replay_initial=0,
        replay_final=0,
    )
