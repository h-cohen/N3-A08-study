"""Hypotheses and prequential arbitration (spec 5.8).

At alarm time an episode is opened with buffer B = empty.  The hypothesis set is
created from the current committed model M:

  H0   keep M;
  HR_k recall library entry k (up to the 8 most recent non-source entries plus
       the source entry), applied as-is, never fitted;
  HL   lens refit on B, M's ledger unchanged;
  HP   M's lens unchanged, page release + growth on B;
  HLP  lens refit on B, then pages on what remains.

All non-recall hypotheses start from M's lens and ledger.  B is processed in
blocks of m = 16 transitions; each block is scored by the fits from previous
blocks (the first block scores every fitted hypothesis as H0).  Lens hypotheses
refit after every block (300 steps cold, 100 steps warm from the previous fit of
the same hypothesis); page hypotheses refit after every 4th block.  Each refit
recomputes from M's ledger and the whole of B.  Commit rule: |B| >= 32 and
margin >= 10 nats, or forced at |B| = 1,024.  On commit the model becomes M, a
library entry is pushed (recalls restore the entry exactly and push nothing),
and the episode closes.
"""
import copy
import hashlib

import torch

from . import config as _config
from . import hypotheses, lens

ROLE = {"identity": 0, "HL": 1, "HLP": 2, "HP": 3}


def lens_gen(cfg, role):
    return torch.Generator().manual_seed(_config.stream_seed(cfg, "lens_init") + role)


def clone_lens(l):
    return copy.deepcopy(l)


def hash_ledger(ledger):
    return hashlib.sha256(ledger.W.detach().numpy().tobytes()).hexdigest()


class Episode:
    """A change episode: collects B and runs prequential arbitration."""

    def __init__(self, t_alarm, cfg, M_lens, M_ledger, library, M_entry_id):
        self.t_alarm = t_alarm
        self.cfg = cfg
        self.M_lens = M_lens
        self.M_ledger = M_ledger
        self.library = library
        self.M_entry_id = M_entry_id
        self.B_z = []
        self.B_a = []
        self.B_zp = []
        self.switches = 0
        self.prev_h = None
        self.cl_traces = {}
        self.committed = False
        self.forced = False
        self.result = None
        self._build_hyps()

    # -- hypothesis construction ------------------------------------------- #
    def _recall_ids(self):
        n = self.cfg["arbitration"]["n_recent_recall"]
        m = self.M_entry_id
        ids = []
        if 0 != m:  # source, unless M *is* the source
            ids.append(0)
        for k in range(max(1, m - n + 1), m):  # recent entries strictly before current
            ids.append(k)
        return ids

    def _build_hyps(self):
        cfg = self.cfg
        self.order = ["H0"]
        self.hyps = {
            "H0": dict(lens=self.M_lens, ledger=self.M_ledger, CL=0.0, S=[], G=[]),
        }
        for k in self._recall_ids():
            led = hypotheses.clone_ledger(self.M_ledger)
            l = clone_lens(self.M_lens)
            self.library.recall(led, l, k)
            name = f"HR_{k}"
            self.order.append(name)
            self.hyps[name] = dict(lens=l, ledger=led, CL=0.0, S=[], G=[], recall_id=k)
        # HL
        self.order.append("HL")
        self.hyps["HL"] = dict(lens=None, ledger=self.M_ledger, CL=0.0, S=[], G=[],
                               _lens=hypotheses.new_lens(cfg, generator=lens_gen(cfg, ROLE["HL"])),
                               _cold=True)
        # HP (lens = M's lens, unchanged)
        self.order.append("HP")
        self.hyps["HP"] = dict(lens=clone_lens(self.M_lens), ledger=None, CL=0.0, S=[], G=[])
        # HLP
        self.order.append("HLP")
        self.hyps["HLP"] = dict(lens=None, ledger=None, CL=0.0, S=[], G=[],
                                _lens=hypotheses.new_lens(cfg, generator=lens_gen(cfg, ROLE["HLP"])),
                                _cold=True)

    # -- online processing --------------------------------------------------- #
    def add(self, z, a, zp):
        self.B_z.append(z)
        self.B_a.append(a)
        self.B_zp.append(zp)
        if len(self.B_z) % self.cfg["arbitration"]["m"] == 0:
            self._process_block()
        return self.committed

    def _is_ready(self, h):
        return h["lens"] is not None and h["ledger"] is not None

    def _argmin(self):
        best = self.order[0]
        for name in self.order[1:]:
            if self.hyps[name]["CL"] < self.hyps[best]["CL"]:
                best = name
        return best

    def _process_block(self):
        cfg = self.cfg
        m = cfg["arbitration"]["m"]
        bz = torch.stack(self.B_z[-m:])
        ba = torch.stack(self.B_a[-m:])
        bzp = torch.stack(self.B_zp[-m:])
        with torch.no_grad():
            h0_sum = float(lens.raw_nll(self.hyps["H0"]["lens"], self.hyps["H0"]["ledger"],
                                        bz, ba, bzp).sum())
        for name in self.order:
            h = self.hyps[name]
            if self._is_ready(h):
                with torch.no_grad():
                    s = float(lens.raw_nll(h["lens"], h["ledger"], bz, ba, bzp).sum())
            else:
                s = h0_sum
            h["CL"] += s
            self.cl_traces.setdefault(name, []).append(h["CL"])

        hstar = self._argmin()
        if self.prev_h is not None and hstar != self.prev_h:
            self.switches += 1
        self.prev_h = hstar

        self._check_commit()
        if self.committed:
            return
        self._refit(len(self.B_z) // m - 1)

    def _check_commit(self):
        cfg = self.cfg
        nb = len(self.B_z)
        hstar = self._argmin()
        second = min((self.hyps[n]["CL"] for n in self.order if n != hstar),
                     default=float("inf"))
        margin = second - self.hyps[hstar]["CL"]
        if nb >= cfg["arbitration"]["force_commit"]:
            self._commit(hstar, margin, forced=True)
        elif nb >= cfg["arbitration"]["min_commit"] and margin >= cfg["arbitration"]["delta"]:
            self._commit(hstar, margin, forced=False)

    def _commit(self, hstar, margin, forced):
        h = self.hyps[hstar]
        self.committed = True
        self.forced = forced
        t_commit = self.t_alarm + len(self.B_z)

        family = hstar
        new_lens = h["lens"]
        new_ledger = h["ledger"]
        new_entry = self.M_entry_id
        pushed = False
        if family.startswith("HR_"):
            new_entry = h["recall_id"]
        elif family == "H0":
            new_lens = self.M_lens
            new_ledger = self.M_ledger
            new_entry = self.M_entry_id
        else:
            edits = self._edits_for(h)
            hh = hash_ledger(new_ledger)
            self.library.push(t_commit=t_commit, lens=new_lens, edits=edits, hash_rows=hh)
            new_entry = len(self.library.entries) - 1
            pushed = True

        self.result = dict(
            t_alarm=self.t_alarm,
            t_commit=t_commit,
            family=family,
            margin=margin,
            forced=forced,
            n_transitions=len(self.B_z),
            switches=self.switches,
            cl={n: self.cl_traces.get(n, []) for n in self.order},
            new_lens=new_lens,
            new_ledger=new_ledger,
            new_entry=new_entry,
            pushed=pushed,
        )

    def _edits_for(self, h):
        """Library edits for a ledger-changing commit (HP / HLP)."""
        edits = []
        M_led = self.M_ledger
        if len(h["S"]) > 0:
            saved = M_led.snapshot_rows(h["S"])
            post = h["ledger"].snapshot_rows(h["S"])
            edits.append((h["S"], saved[0], saved[1], post[0], post[1],
                          torch.ones(len(h["S"]), dtype=torch.bool)))
        if len(h["G"]) > 0:
            saved = M_led.snapshot_rows(h["G"])
            post = h["ledger"].snapshot_rows(h["G"])
            edits.append((h["G"], saved[0], saved[1], post[0], post[1],
                          torch.zeros(len(h["G"]), dtype=torch.bool)))
        return edits

    # -- refits -------------------------------------------------------------- #
    def _refit(self, j):
        bz = torch.stack(self.B_z)
        ba = torch.stack(self.B_a)
        bzp = torch.stack(self.B_zp)
        self._refit_lens("HL", bz, ba, bzp)
        self._refit_lens("HLP", bz, ba, bzp)
        if j % self.cfg["arbitration"]["page_refit_every"] == \
                self.cfg["arbitration"]["page_refit_every"] - 1:
            self._refit_pages("HP", bz, ba, bzp)
            self._refit_pages("HLP", bz, ba, bzp)

    def _refit_lens(self, name, bz, ba, bzp):
        cfg = self.cfg
        h = self.hyps[name]
        steps = cfg["lens"]["steps_cold"] if h["_cold"] else cfg["lens"]["steps_warm"]
        l = lens.fit_lens(self.M_ledger, h["_lens"], bz, ba, bzp, steps=steps,
                          lr=cfg["lens"]["lr"], lambda_theta=cfg["lens"]["lambda_theta"])
        h["_lens"] = l
        h["lens"] = l
        if h["ledger"] is None:
            h["ledger"] = self.M_ledger
        h["_cold"] = False

    def _refit_pages(self, name, bz, ba, bzp):
        cfg = self.cfg
        h = self.hyps[name]
        led, S, grown = hypotheses.fit_hp(self.M_ledger, bz, ba, bzp, cfg,
                                          l=h["lens"], selective=False)
        h["ledger"] = led
        h["S"] = S
        h["G"] = grown.tolist()

    # -- model in use for planning ------------------------------------------ #
    def current_model(self):
        """(lens, ledger, name) of the provisional h* (or H0 before the first block)."""
        name = self.prev_h if self.prev_h is not None else "H0"
        h = self.hyps[name]
        return h["lens"], h["ledger"], name
