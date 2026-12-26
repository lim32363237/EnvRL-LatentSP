"""Resolve the actual launch overrides without importing GPU dependencies."""

import hydra
from omegaconf import OmegaConf


@hydra.main(config_path="../../verl/trainer/config", config_name="ppo_trainer", version_base=None)
def main(config):
    print(OmegaConf.to_yaml(config, resolve=True))


if __name__ == "__main__":
    main()
