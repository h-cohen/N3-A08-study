"""T8: determinism.  Two identical runs (smoke) give byte-identical JSON
summaries (evals + episodes + the deterministic parts of the summary)."""
import json

import torch

torch.set_num_threads(1)

from a08_oll import config, run as run_mod


def _canonical(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _deterministic(result):
    return {
        "evals": result["evals"],
        "episodes": result["episodes"],
        "summary": {k: v for k, v in result["summary"].items()
                    if k not in ("wall_s", "peak_ram_mb")},
        "attribution_correct_v12": result["attribution_correct_v12"],
        "attribution_correct_strict": result["attribution_correct_strict"],
    }


def test_t8_determinism():
    cfg = config.load_config()
    r1 = run_mod.run(cfg, "C4", p_other=0.3, seed=0, method="OLL", h=5.0, smoke=True)
    r2 = run_mod.run(cfg, "C4", p_other=0.3, seed=0, method="OLL", h=5.0, smoke=True)
    s1 = _canonical(_deterministic(r1))
    s2 = _canonical(_deterministic(r2))
    assert s1 == s2
    print("T8: two identical runs give byte-identical JSON summaries (pass)")
