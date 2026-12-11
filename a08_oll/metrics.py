"""Metrics and logging (spec 8).

R, R_rev (recovery time), damage, false alarms and attribution labels, computed
from the evaluation series and the episode log.
"""
from .streams import (ACCEPTED_V12, ACCEPTED_V12_FIRST, REVERSION_CONDITIONS,
                      STRICT_FIRST, STRICT_GT)


def recovery_time(evals, t_start, d_oracle_P, d_oracle_U, T):
    """First eval t >= t_start with both d_P <= 1.1*d_oracle_P and
    d_U <= 1.1*d_oracle_U, holding for 2 consecutive evals.  Returns the first
    ``t``, or None if it never holds."""
    n = len(evals)
    for i in range(n):
        e = evals[i]
        if e["t"] < t_start:
            continue
        ok = e["d_P"] <= 1.1 * d_oracle_P and e["d_U"] <= 1.1 * d_oracle_U
        if ok and i + 1 < n:
            nxt = evals[i + 1]
            if nxt["d_P"] <= 1.1 * d_oracle_P and nxt["d_U"] <= 1.1 * d_oracle_U:
                return e["t"]
    return None


def R_from_evals(evals, t_start, d_oracle_P, d_oracle_U, T):
    t = recovery_time(evals, t_start, d_oracle_P, d_oracle_U, T)
    return (t - t_start) if t is not None else (T - t_start)


def damage(evals, t_c, baseline_t):
    """max over t >= t_c of (d_U(t) - d_U(baseline_t)) / d_U(baseline_t)."""
    base = None
    for e in evals:
        if e["t"] == baseline_t:
            base = e["d_U"]
    if base is None or base == 0.0:
        return None
    worst = 0.0
    for e in evals:
        if e["t"] >= t_c:
            worst = max(worst, (e["d_U"] - base) / base)
    return worst


def false_alarms(episodes, condition, t_c):
    if condition == "C11":
        return len(episodes)
    return sum(1 for e in episodes if e["t_alarm"] < t_c)


def attribution_correct(condition, episodes, t_c, t_r):
    """Return (v12, strict) per-run attribution correctness.

    v12 uses the v1.2 accepted sets; strict uses the v1.1 labels.  C8/C9 score
    the first (change) episode against the first-episode sets and require the
    reversion episode to be a recall of the source entry.  Returns None for a
    label when no episode (or an incomplete C8/C9 pair) is present.
    """
    if condition == "C11" or condition in ("C10a", "C10b"):
        return None, None
    if condition in REVERSION_CONDITIONS:
        first = [e for e in episodes if e["t_alarm"] < t_r]
        rev = [e for e in episodes if e["t_alarm"] >= t_r]
        if not first or not rev:
            return None, None
        f, r = first[0], rev[0]
        v12 = (f["family"] in ACCEPTED_V12_FIRST[condition]) and (r["family"] == "HR_0")
        strict = (f["family"] == STRICT_FIRST[condition]) and (r["family"] == "HR_0")
        return v12, strict
    eps = [e for e in episodes if e["t_alarm"] >= t_c]
    if not eps:
        return None, None
    e = eps[0]
    v12 = e["family"] in ACCEPTED_V12[condition]
    strict = e["family"] == STRICT_GT[condition]
    return v12, strict
