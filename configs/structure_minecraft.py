"""Structure-stage schedule for Minecraft-only data, without mesh replay."""

from cobbleflow.training import Config


def get_config() -> Config:
    return Config(replay_initial=0, replay_final=0)
