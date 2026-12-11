"""Configuration loader.  All parameters come from configs/default.yaml
(or an override dict); nothing is silently hard-coded in the components."""
import os

import yaml

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "default.yaml")


def _deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            _deep_update(d[k], v)
        else:
            d[k] = v


def load_config(path=None, overrides=None):
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    if overrides:
        _deep_update(cfg, overrides)
    return cfg


def stream_seed(cfg, name):
    """Derive the named generator seed from the base seed (seed + offset)."""
    return int(cfg["seed"]) + int(cfg["streams"][f"{name}_seed_offset"])
