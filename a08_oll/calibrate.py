"""Calibrate the CUSUM threshold h on dev seeds 0-2 (spec 5.7).

For each dev seed, build the source ledger, standardise surprise with mu_s, sd_s
from ``audit.std_n`` held-out source transitions, run the CUSUM (k = 0.5) over
``audit.calibration_n`` stationary C11 transitions, and record the maximum C_t.
h is the maximum over seeds (the smallest value with zero alarms per seed, since
the alarm is C_t > h).  Writes ``configs/calibration.yaml`` and freezes.
"""
import argparse
import os

import torch

torch.set_num_threads(1)

from . import audit, config, encoder, hypotheses, ledger, lens, render, streams, world

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "configs", "calibration.yaml")


def max_cusum(cfg, renderer, enc, source, identity, n, k, p_other):
    mu_s, sd_s = audit.compute_surprise_stats(cfg, renderer, enc, identity, source)
    g = torch.Generator().manual_seed(config.stream_seed(cfg, "calibration"))
    C = 0.0
    Cmax = 0.0
    for start in range(0, n, 2000):
        m = min(2000, n - start)
        s = streams.sample_stream_states(m, g, p_other)
        a = world.sample_actions(m, g)
        sp = world.step(s, a, "base", generator=g, sigma_s=cfg["world"]["sigma_s"],
                        world=cfg["world"]["flow"], g=cfg["world"]["g"],
                        amp=cfg["world"]["flow_amp"], patch_push=cfg["world"]["patch_push"])
        z = enc(renderer(s, "base"))
        zp = enc(renderer(sp, "base"))
        with torch.no_grad():
            nll = lens.raw_nll(identity, source, z, a, zp)
        for i in range(m):
            e = (float(nll[i]) - mu_s) / sd_s
            C = max(0.0, C + e - k)
            Cmax = max(Cmax, C)
    return mu_s, sd_s, Cmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    cfg = config.load_config()
    k = cfg["audit"]["k"]
    n = cfg["audit"]["calibration_n"]

    rows = []
    for seed in seeds:
        c = dict(cfg)
        c["seed"] = seed
        renderer = render.Renderer(seed, D=c["render"]["D"],
                                   chanperm_frac=c["render"]["chanperm_frac"])
        enc = encoder.Encoder(seed, D=c["encoder"]["D"])
        source = ledger.build_source_ledger(c, renderer, enc)
        identity = hypotheses.new_lens(
            c, generator=torch.Generator().manual_seed(config.stream_seed(c, "lens_init")))
        mu_s, sd_s, Cmax = max_cusum(c, renderer, enc, source, identity, n, k,
                                     cfg["streams"]["p_other"])
        rows.append({"seed": seed, "mu_s": mu_s, "sd_s": sd_s, "max_C": Cmax})
        print(f"seed {seed}: mu_s={mu_s:.4f} sd_s={sd_s:.4f} max_C={Cmax:.4f}")

    h = max(r["max_C"] for r in rows)
    import yaml
    with open(OUT, "w") as f:
        yaml.safe_dump({"h": float(h), "k": k, "calibration_n": n,
                        "seeds": rows}, f, sort_keys=False)
    print(f"h = {h:.4f} (max over seeds); wrote {OUT}")


if __name__ == "__main__":
    main()
