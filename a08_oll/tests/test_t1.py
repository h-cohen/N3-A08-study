"""T1: ledger and release reproduction (C1, p_other=0, B2, dev seed).

At t_c + 512, d_P <= 1.2 * d_oracle_P and d_U within 5% of its pre-change value.
"""
import torch

torch.set_num_threads(1)

from a08_oll import config, run as run_mod


def test_t1_release_reproduction():
    cfg = config.load_config()
    h = run_mod.load_h()
    result = run_mod.run(cfg, "C1", p_other=0.0, seed=0, method="B2", h=h)

    t_c = cfg["streams"]["t_c"]
    target = t_c + 512
    evals = {e["t"]: e for e in result["evals"]}
    assert target in evals, f"no evaluation at t={target}"

    d_oracle_P = result["summary"]["d_oracle_P"]
    d_P = evals[target]["d_P"]
    base_t = t_c - 64
    d_U_base = evals[base_t]["d_U"]
    d_U = evals[target]["d_U"]

    ratio_P = d_P / d_oracle_P
    rel_U = abs(d_U - d_U_base) / d_U_base

    print(f"T1 d_P({target})={d_P:.4f} d_oracle_P={d_oracle_P:.4f} "
          f"ratio={ratio_P:.4f} (criterion <= 1.2)")
    print(f"T1 d_U({target})={d_U:.4f} d_U({base_t})={d_U_base:.4f} "
          f"rel change={rel_U:.4f} (criterion <= 0.05)")
    assert ratio_P <= 1.2
    assert rel_U <= 0.05
