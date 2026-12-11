"""Shared fixtures for the G0 tests (T2, T3, T4, T6, T7)."""
import torch

torch.set_num_threads(1)

import pytest

from a08_oll import config, encoder, ledger, render

TEST_SEED = 0  # dev seed, fixed for reproducibility of the engineering tests


@pytest.fixture(scope="session")
def cfg():
    c = config.load_config()
    c["seed"] = TEST_SEED
    return c


@pytest.fixture(scope="session")
def renderer(cfg):
    return render.Renderer(cfg["seed"], D=cfg["render"]["D"],
                           chanperm_frac=cfg["render"]["chanperm_frac"])


@pytest.fixture(scope="session")
def enc(cfg):
    return encoder.Encoder(cfg["seed"], D=cfg["encoder"]["D"])


@pytest.fixture(scope="session")
def source(cfg, renderer, enc):
    """The source ledger (identity lens), built once and shared."""
    return ledger.build_source_ledger(cfg, renderer, enc)
