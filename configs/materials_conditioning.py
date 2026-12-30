"""Material-stage schedule that trains only the conditioning path.

The image projection, cross-attention and its norm train; every other weight
keeps its released value. For Minecraft-only data.
"""

from cobbleflow.training import Config


def get_config() -> Config:
    return Config(
        stage="materials",
        presentations=2_400_000,
        hold_fraction=0.7,
        trainable="conditioning",
        replay_initial=0,
        replay_final=0,
    )
