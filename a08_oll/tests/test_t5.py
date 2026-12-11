"""T5: false alarms.  0 alarms on C11 over 20,000 stationary transitions on dev
seeds with the calibrated h."""
import torch

torch.set_num_threads(1)

from a08_oll import audit, config, encoder, hypotheses, ledger, lens, render, streams, world
from a08_oll import run as run_mod


def _count_alarms(cfg, seed, h, n):
    c = dict(cfg)
    c["seed"] = seed
    renderer = render.Renderer(seed, D=c["render"]["D"],
                               chanperm_frac=c["render"]["chanperm_frac"])
    enc = encoder.Encoder(seed, D=c["encoder"]["D"])
    source = ledger.build_source_ledger(c, renderer, enc)
    identity = hypotheses.new_lens(
        c, generator=torch.Generator().manual_seed(config.stream_seed(c, "lens_init")))
    mu_s, sd_s = audit.compute_surprise_stats(c, renderer, enc, identity, source)
    auditor = audit.Auditor(mu_s, sd_s, h, k=c["audit"]["k"])

    g = torch.Generator().manual_seed(config.stream_seed(c, "calibration"))
    alarms = 0
    for start in range(0, n, 2000):
        m = min(2000, n - start)
        s = streams.sample_stream_states(m, g, c["streams"]["p_other"])
        a = world.sample_actions(m, g)
        sp = world.step(s, a, "base", generator=g, sigma_s=c["world"]["sigma_s"],
                        world=c["world"]["flow"], g=c["world"]["g"],
                        amp=c["world"]["flow_amp"], patch_push=c["world"]["patch_push"])
        z = enc(renderer(s, "base"))
        zp = enc(renderer(sp, "base"))
        with torch.no_grad():
            nll = lens.raw_nll(identity, source, z, a, zp)
        for i in range(m):
            C = auditor.update(float(nll[i]))
            if C > h:
                alarms += 1
                auditor.reset()
    return alarms


def test_t5_no_false_alarms():
    cfg = config.load_config()
    h = run_mod.load_h()  # frozen calibration value (configs/calibration.yaml)
    n = cfg["audit"]["calibration_n"]
    for seed in (0, 1, 2):
        alarms = _count_alarms(cfg, seed, h, n)
        print(f"T5 seed {seed}: {alarms} alarms over {n} transitions (criterion: 0)")
        assert alarms == 0
