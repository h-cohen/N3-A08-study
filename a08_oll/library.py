"""Library and exact recall (spec 5.9).

Entries hold the lens parameters and, per edit, the touched slot ids plus the
saved (pre-edit) and post-edit G/Y rows (full-length F, float32), and the
pre-edit active flags (needed to undo a ``grow``).  Recall restores the saved
rows/columns for every slot touched by an edit since the target entry, restores
the active flags, re-solves, and sets the lens.

An edit is a 5- or 6-tuple
``(slot_ids, saved_G, saved_Y, post_G, post_Y[, was_active])``.  ``was_active``
is a bool tensor (per slot) defaulting to ``True`` (a release keeps the centre
active).  A grown centre is stored with ``was_active=False`` so recall can
deactivate it.
"""
import torch


class Library:
    def __init__(self):
        self.entries = []

    def _lens_params(self, lens):
        return {k: v.detach().to(torch.float32).clone() for k, v in lens.named_parameters()}

    def add_source(self, lens):
        """Register the source entry (identity lens, original ledger, no edits)."""
        self.entries.append({
            "id": 0,
            "t_commit": 0,
            "lens_params": self._lens_params(lens),
            "edits": [],
        })

    def push(self, t_commit, lens, edits, hash_rows=None):
        """Push a new entry. ``edits`` is a list of 5- or 6-tuples
        ``(slot_ids, saved_G, saved_Y, post_G, post_Y[, was_active])``."""
        eid = len(self.entries)
        stored = []
        for edit in edits:
            slot_ids, saved_G, saved_Y, post_G, post_Y = edit[:5]
            was_active = edit[5] if len(edit) > 5 else None
            slot_ids = torch.as_tensor(list(slot_ids), dtype=torch.long)
            if was_active is None:
                was_active = torch.ones(slot_ids.shape[0], dtype=torch.bool)
            else:
                was_active = torch.as_tensor(was_active, dtype=torch.bool)
            stored.append((
                slot_ids,
                saved_G.to(torch.float32),
                saved_Y.to(torch.float32),
                post_G.to(torch.float32),
                post_Y.to(torch.float32),
                was_active,
            ))
        self.entries.append({
            "id": eid,
            "t_commit": t_commit,
            "lens_params": self._lens_params(lens),
            "edits": stored,
            "hash_rows": hash_rows,
        })

    def recall(self, ledger, lens, entry_index):
        """Restore the saved rows/columns and active flags for every slot touched
        by any edit since the target entry, re-solve, and set the lens.

        Edits are undone in reverse (latest-first) order so that a slot touched
        by several edits ends up with the saved rows of the earliest edit, i.e.
        the target entry's state."""
        target = self.entries[entry_index]
        for e in reversed(self.entries[entry_index + 1:]):
            for (slot_ids, saved_G, saved_Y, _post_G, _post_Y, was_active) in e["edits"]:
                ledger.restore_rows(slot_ids.tolist(), (saved_G, saved_Y))
                ledger.active[slot_ids] = was_active
        ledger.solve()
        lens.load_state_dict(target["lens_params"])

    def size_bytes(self):
        total = 0
        for e in self.entries:
            for k, v in e["lens_params"].items():
                total += v.numel() * v.element_size()
            for edit in e["edits"]:
                for t in edit:
                    if isinstance(t, torch.Tensor):
                        total += t.numel() * t.element_size()
        return total
