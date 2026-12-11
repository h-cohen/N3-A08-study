"""T4: exact release and recall (spec 5.9)."""
import torch

from a08_oll import lens, library


def test_exact_release_and_recall(source, cfg):
    led = source
    W0 = led.W.clone()

    # choose a random release set of 40 active centres
    g = torch.Generator().manual_seed(4242)
    active_idx = led.active.nonzero(as_tuple=False).flatten()
    S = active_idx[torch.randperm(active_idx.shape[0], generator=g)[:40]].tolist()

    identity = lens.Lens(D=led.D, r=cfg["lens"]["r"],
                         generator=torch.Generator().manual_seed(0),
                         Q_std=cfg["lens"]["Q_std"], det_floor=cfg["lens"]["det_floor"])
    lib = library.Library()
    lib.add_source(identity)

    saved = led.snapshot_rows(S)
    led.release(S)
    led.solve()
    post = led.snapshot_rows(S)
    lib.push(t_commit=1, lens=identity, edits=[(S, saved[0], saved[1], post[0], post[1])])

    lib.recall(led, identity, entry_index=0)

    rel = (led.W - W0).norm() / W0.norm()
    print(f"T4 relative W error = {rel.item():.3e} (criterion <= 1e-5)")
    assert rel.item() <= 1e-5
