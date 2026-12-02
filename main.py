"""Vibration trend classification and onset estimation (baseline).

Reads <id>.in JSON lines {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR and writes <id>.out JSON lines {"label": ..., "onset_time": ...}
to MAKEFUN_OUTPUT_DIR. Python standard library only.

Pipeline:
  1. Split off low "floor" (inactive-period) readings at the largest
     qualifying multiplicative gap in the value distribution.
  2. insufficient_data rules A (<15 active readings) and B (active span <14d),
     counted on floor-excluded readings, glitches included.
  3. Remove isolated single-point glitches (shape analysis only).
  4. Shape analysis on log values with equal-count bin medians:
     spike (bounded excursion with recovery) first; then a model contest
     between a two-level step and a two-segment linear rise (post-segment
     behaviour and SSE decide); otherwise no_change.
  5. Rule C: an end-only upward departure with 2-5 elevated readings in a
     <7 day window is insufficient_data.
"""

import json
import math
import os
from statistics import median

LABELS_CHANGE = ("sustained_rise", "step_stable", "spike_recovery")

# Tunable thresholds (defaults = original hand-tuned values; the batch
# tuning harness overrides entries in this dict in-process).
CFG = {
    "floor_gap": 1.45,    # min multiplicative gap for a floor split
    "floor_med": 0.30,    # low-side median <= this fraction of high side
    "glitch_dev": 0.9,    # log deviation from neighbour midpoint
    "glitch_nb": 0.35,    # neighbours must agree within this (log)
    "spike_h_lo": 0.28, "spike_h_hi": 0.5, "spike_h_mult": 2.5,
    "spike_peak": 0.45,   # min peak-over-pre on bin medians (log)
    "spike_rec": 0.55,    # post level <= this fraction of peak rise
    "spike_elev": 4,      # min elevated raw readings in a spike
    "step_delta": 0.11,   # min step size (log)
    "step_se": 5.0,       # step size >= this * standard error
    "rise_min": 0.30,     # min second-segment rise (log)
    "rise_sse": 0.72,     # rise SSE <= this * step SSE
    "rise_sse_flat": 0.75,  # ... or this * single-line SSE if no step
    "rise_sse_tot": 0.80,  # total-rise path: rise SSE <= this * step SSE
    "tail_delta": 0.30,   # min tail elevation for rule C (log)
    "quad_gate": 1.0,     # quad hinge SSE <= this * linear hinge SSE
    "quad_w": 0.65,       # weight of the quad departure point when gated on
}


def _med(xs):
    return median(xs) if xs else 0.0


def floor_threshold(values):
    """Threshold separating low floor readings, or None.

    Uses the largest multiplicative gap between sorted distinct values;
    the low side counts as floor when its median is at most 30% of the
    high side's median.
    """
    uniq = sorted(set(values))
    if len(uniq) < 2:
        return None
    best = None
    for j in range(len(uniq) - 1):
        a, b = uniq[j], uniq[j + 1]
        if a <= 0:
            continue
        r = b / a
        if r >= CFG["floor_gap"] and (best is None or r > best[0]):
            best = (r, a, b)
    if best is None:
        return None
    _, a, b = best
    low = [x for x in values if x <= a]
    high = [x for x in values if x >= b]
    if not low or len(high) < 3:
        return None
    # the high side must be a real population, not a handful of upward
    # glitches (which otherwise "cut" the whole series as floor)
    if len(high) < max(8, math.ceil(0.10 * len(values))):
        return None
    if _med(high) <= 0 or _med(low) > CFG["floor_med"] * _med(high):
        return None
    return math.sqrt(a * b)


def split_floor(ts, vs):
    thr = floor_threshold(vs)
    if thr is None:
        return list(ts), list(vs)
    at = [t for t, v in zip(ts, vs) if v >= thr]
    av = [v for v in vs if v >= thr]
    if len(av) < 3:
        return list(ts), list(vs)
    return at, av


def remove_glitches(ts, ys):
    """Drop isolated single-point excursions in log space (shape only)."""
    n = len(ys)
    if n < 3:
        return ts, ys
    keep = [True] * n
    for i in range(1, n - 1):
        nb = 0.5 * (ys[i - 1] + ys[i + 1])
        if abs(ys[i] - nb) > CFG["glitch_dev"] and abs(ys[i - 1] - ys[i + 1]) < CFG["glitch_nb"]:
            keep[i] = False
    return ([t for t, k in zip(ts, keep) if k],
            [y for y, k in zip(ys, keep) if k])


def make_bins(ts, ys):
    n = len(ys)
    if n == 0:
        return [], [], 1
    target = min(360, max(44, n // 80))
    size = max(1, math.ceil(n / target))
    bt, by = [], []
    for s in range(0, n, size):
        bt.append(_med(ts[s:s + size]))
        by.append(_med(ys[s:s + size]))
    return bt, by, size


def refine_step_idx(ct, cy, idx, bin_size):
    """Refine a bin-level split on raw points: maximise the mean level
    difference across a window centred on each candidate index."""
    n = len(cy)
    if bin_size < 6 or n < 40:
        return idx
    w = max(8, min(120, n // 50))
    lo = max(w, idx - 2 * bin_size)
    hi = min(n - w, idx + 2 * bin_size)
    if lo >= hi:
        return idx
    pref = [0.0]
    for y in cy:
        pref.append(pref[-1] + y)
    best = None
    for i in range(lo, hi + 1):
        d = (pref[i + w] - pref[i]) / w - (pref[i] - pref[i - w]) / w
        if best is None or d > best[0]:
            best = (d, i)
    return best[1] if best else idx


def linfit(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, my
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx, my


def sse_const(ys, c=None):
    c = _med(ys) if c is None else c
    return sum((y - c) ** 2 for y in ys)


def sse_line(xs, ys):
    if len(xs) < 2:
        return sse_const(ys)
    slope, my = linfit(xs, ys)
    mx = sum(xs) / len(xs)
    return sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))


def best_two_seg(bt, by):
    """Best two-segment (independent lines) fit:
    (sse, break_bin, seg2_slope, seg2_rise, seg1_slope, total_fitted_rise)."""
    nb = len(by)
    best = None
    for m in range(2, nb - 1):
        e = sse_line(bt[:m], by[:m]) + sse_line(bt[m:], by[m:])
        if best is None or e < best[0]:
            s1, my1 = linfit(bt[:m], by[:m])
            s2, my2 = linfit(bt[m:], by[m:])
            mx1 = sum(bt[:m]) / m
            mx2 = sum(bt[m:]) / (nb - m)
            tot = (my2 + s2 * (bt[-1] - mx2)) - (my1 + s1 * (bt[0] - mx1))
            best = (e, m, s2, s2 * (bt[-1] - bt[m]), s1, tot)
    return best


def hinge_tau(bt, by):
    """Breakpoint of the best continuous piecewise-linear (hinge) fit on bins."""
    n = len(bt)
    best = None
    for mi in range(2, n - 2):
        tau = bt[mi]
        # normal equations for [1, t, max(0, t-tau)]
        ata = [[0.0] * 3 for _ in range(3)]
        atb = [0.0] * 3
        for x, y in zip(bt, by):
            row = (1.0, x, max(0.0, x - tau))
            for i in range(3):
                atb[i] += row[i] * y
                for j in range(3):
                    ata[i][j] += row[i] * row[j]
        # gaussian elimination with partial pivoting
        aug = [ata[i] + [atb[i]] for i in range(3)]
        ok = True
        for c in range(3):
            p = max(range(c, 3), key=lambda r: abs(aug[r][c]))
            if abs(aug[p][c]) < 1e-12:
                ok = False
                break
            aug[c], aug[p] = aug[p], aug[c]
            for r in range(3):
                if r != c:
                    f = aug[r][c] / aug[c][c]
                    for cc in range(4):
                        aug[r][cc] -= f * aug[c][cc]
        if not ok:
            continue
        beta = [aug[i][3] / aug[i][i] for i in range(3)]
        e = sum((y - (beta[0] + beta[1] * x + beta[2] * max(0.0, x - tau))) ** 2
                for x, y in zip(bt, by))
        if best is None or e < best[0]:
            best = (e, tau)
    return best


def quad_hinge(bt, by):
    """Best flat + quadratic-departure fit y = c + b*max(0, t-tau)^2
    (b > 0): (sse, tau) or None. Prefix sums make each tau O(1).
    For a u^2-shaped rise this recovers the departure point that the
    linear hinge systematically overshoots."""
    n = len(bt)
    if n < 6:
        return None
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    pt3 = [0.0] * (n + 1)
    pt4 = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pyt = [0.0] * (n + 1)
    pyt2 = [0.0] * (n + 1)
    syy = 0.0
    for i in range(n):
        t, y = bt[i], by[i]
        pt[i + 1] = pt[i] + t
        pt2[i + 1] = pt2[i] + t * t
        pt3[i + 1] = pt3[i] + t * t * t
        pt4[i + 1] = pt4[i] + t * t * t * t
        py[i + 1] = py[i] + y
        pyt[i + 1] = pyt[i] + y * t
        pyt2[i + 1] = pyt2[i] + y * t * t
        syy += y * y
    sy_all = py[n]
    best = None
    for mi in range(2, n - 2):
        tau = bt[mi]
        cnt = n - mi
        st = pt[n] - pt[mi]
        st2 = pt2[n] - pt2[mi]
        st3 = pt3[n] - pt3[mi]
        st4 = pt4[n] - pt4[mi]
        sy = py[n] - py[mi]
        syt = pyt[n] - pyt[mi]
        syt2 = pyt2[n] - pyt2[mi]
        u2 = st2 - 2.0 * tau * st + tau * tau * cnt
        u4 = (st4 - 4.0 * tau * st3 + 6.0 * tau * tau * st2
              - 4.0 * tau * tau * tau * st + tau ** 4 * cnt)
        yu2 = syt2 - 2.0 * tau * syt + tau * tau * sy
        det = n * u4 - u2 * u2
        if det <= 1e-12:
            continue
        b2 = (n * yu2 - u2 * sy_all) / det
        if b2 <= 0:
            continue
        b0 = (sy_all - b2 * u2) / n
        e = syy - b0 * sy_all - b2 * yu2
        if best is None or e < best[0]:
            best = (e, tau)
    return best


def cusum_tau(bt, by):
    """Change-point of a level departure: argmin of the cumulative sum
    of deviations from the early-segment level."""
    k = max(3, len(by) // 5)
    pre = _med(by[:k])
    s, best, tau = 0.0, 0.0, bt[0]
    for j in range(len(by)):
        s += by[j] - pre
        if s < best:
            best, tau = s, bt[j]
    return tau


def rise_onset(bt, by, ct, cy, seg_break_t=None):
    """Onset of a sustained rise: average of the hinge breakpoint and
    the two-segment breakpoint; the CUSUM departure point pulls the
    estimate earlier only when it roughly agrees with that average
    (ungated CUSUM is dragged early by baseline wander, cf. dev-1).
    Accelerating (u^2-shaped) rises make both breakpoints land late;
    when a flat+quadratic hinge fits at least as well as the linear
    hinge, its departure point pulls the estimate earlier with weight
    quad_w. The SSE gate keeps the correction off shapes it would
    hurt (linear/decelerating rises, and dev-1 where the quadratic
    fit collapses: SSE ratio 1.62 there)."""
    hsse_tau = hinge_tau(bt, by)
    tau = hsse_tau[1] if hsse_tau else None
    cands = [x for x in (tau, seg_break_t) if x is not None]
    if not cands:
        return None
    est = sum(cands) / len(cands)
    cu = cusum_tau(bt, by)
    if abs(cu - est) <= 12.0:
        est = 0.6 * est + 0.4 * cu
    if hsse_tau is not None:
        q = quad_hinge(bt, by)
        if q is not None and q[0] <= CFG["quad_gate"] * hsse_tau[0] and q[1] < est:
            est = (1.0 - CFG["quad_w"]) * est + CFG["quad_w"] * q[1]
    return min(max(est, ct[0]), ct[-1])


def analyse(ts, vs, _depth=0):
    """Return (label, onset_time_or_None) for one series."""
    at, av = split_floor(ts, vs)
    if len(av) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    ys_all = [math.log(v) for v in av]
    ct, cy = remove_glitches(at, ys_all)
    if len(cy) < 15:
        ct, cy = at, ys_all
    bt, by, bin_size = make_bins(ct, cy)
    nb = len(by)
    if nb < 5:
        return "no_change", None

    diffs = [abs(cy[i + 1] - cy[i]) for i in range(len(cy) - 1)]
    sigma = max(1.4826 * _med(diffs) / math.sqrt(2.0), 0.02) if diffs else 0.1
    bdiffs = [abs(by[i + 1] - by[i]) for i in range(nb - 1)]
    sigma_b = max(1.4826 * _med(bdiffs) / math.sqrt(2.0), 0.02) if bdiffs else sigma
    base = _med(by)

    def raw_idx_at(tk):
        return next((i for i, t in enumerate(ct) if t >= tk), len(ct))

    # ---------- spike: bounded excursion with recovery ----------
    # Detection runs on the raw log series smoothed by a 3-point rolling
    # median (bin medians dilute narrow bumps on sparse/dense series);
    # validation uses raw pre/post medians and the elevated-point count.
    nraw = len(cy)
    sm = []
    for i in range(nraw):
        if i == 0 or i == nraw - 1:
            sm.append(cy[i])
        else:
            a, b, c = cy[i - 1], cy[i], cy[i + 1]
            sm.append(a + b + c - min(a, b, c) - max(a, b, c))
    sbase = _med(cy)
    h = min(CFG["spike_h_hi"], max(CFG["spike_h_lo"], CFG["spike_h_mult"] * sigma))
    hot = [y >= sbase + h for y in sm]
    runs = []
    s = None
    for j in range(nraw + 1):
        is_hot = j < nraw and hot[j]
        if is_hot and s is None:
            s = j
        if not is_hot and s is not None:
            # tolerate a single cooler point inside a run
            if j + 1 < nraw and hot[j + 1] and sm[j] >= sbase + 0.5 * h:
                continue
            runs.append((s, j - 1))
            s = None
    best_spike = None
    if len(runs) > 12:  # validate only the tallest candidate runs
        runs = sorted(runs, key=lambda r: max(sm[r[0]:r[1] + 1]),
                      reverse=True)[:12]
    for (s0, s1) in runs:
        if s0 < 1 or s1 >= nraw - 1:
            continue
        # pre/post levels from bin medians (raw medians per run would
        # cost a full sort of the series for every candidate run)
        kb0 = 0
        while kb0 < nb and bt[kb0] < ct[s0]:
            kb0 += 1
        kb1 = nb - 1
        while kb1 >= 0 and bt[kb1] > ct[s1]:
            kb1 -= 1
        if kb0 < 1 or kb1 >= nb - 1 or kb1 < kb0:
            continue
        pre = _med(by[:kb0])
        post = _med(by[kb1 + 1:])
        peak = max(sm[s0:s1 + 1])
        if peak - pre < CFG["spike_peak"] or post - pre > CFG["spike_rec"] * (peak - pre):
            continue
        thr_y = pre + 0.5 * (peak - pre)
        elev = [i for i in range(s0, s1 + 1) if cy[i] >= thr_y]
        if len(elev) < CFG["spike_elev"]:
            continue
        # onset from the first reading crossing a quarter of the peak
        # rise (the half-peak crossing is systematically late on
        # smooth bump shapes)
        thr_lo = pre + 0.25 * (peak - pre)
        first = next(i for i in range(s0, s1 + 1) if cy[i] >= thr_lo)
        cand = (peak - pre, first)
        if best_spike is None or cand[0] > best_spike[0]:
            best_spike = cand
    if best_spike is not None:
        _, first = best_spike
        if first >= 6 and len(ct) - first >= 7 and ct[-1] - ct[first] >= 14.0:
            onset = ct[first] if first == 0 else 0.5 * (ct[first - 1] + ct[first])
            return "spike_recovery", onset

    # ---------- step vs rise: model contest on bins ----------
    best = None  # (sse_step, k first post bin) at the SSE-optimal split
    for k in range(3, nb - 2):
        e = sse_const(by[:k], _med(by[:k])) + sse_const(by[k:], _med(by[k:]))
        if best is None or e < best[0]:
            best = (e, k)
    step_ok = False
    step_idx = None
    sse_step = None
    if best is not None:
        sse_step, k = best
        d = _med(by[k:]) - _med(by[:k])
        idx = raw_idx_at(bt[k])
        n1, n2 = idx, len(ct) - idx
        if n1 >= 2 and n2 >= 2:
            se = 1.25 * sigma * math.sqrt(1.0 / n1 + 1.0 / n2)
            if d >= max(CFG["step_delta"], CFG["step_se"] * se) and idx >= 6 and n2 >= 2:
                step_ok = True
                step_idx = refine_step_idx(ct, cy, idx, bin_size)

    seg = best_two_seg(bt, by)
    rise_ok = False
    rise_idx = None
    rise_anchor = None
    if seg is not None:
        sse_rise, m, s2, rise2, s1, rise_tot = seg
        idx = raw_idx_at(bt[m])
        rise_anchor = bt[m]
        sse_ok = (sse_step is None or sse_rise <= CFG["rise_sse"] * sse_step
                  or (not step_ok and sse_rise <= CFG["rise_sse_flat"] * sse_line(bt, by)))
        if (sse_ok and s2 > 0 and rise2 >= CFG["rise_min"]
                and idx >= 6 and len(ct) - idx >= 7):
            rise_ok, rise_idx = True, idx
        elif (sse_step is not None and sse_rise <= CFG["rise_sse_tot"] * sse_step
                and rise_tot >= CFG["rise_min"] and s1 + s2 > 0
                and min(s1, s2) >= -0.5 * max(s1, s2)):
            # the rise may live mostly in segment 1 (linear/decelerating
            # forms whose two-segment break lands late); gate the counts
            # on the CUSUM departure point instead of the break
            idx2 = raw_idx_at(cusum_tau(bt, by))
            if idx2 >= 6 and len(ct) - idx2 >= 7:
                rise_ok, rise_idx = True, idx2

    if rise_ok:
        kind, idx = "sustained_rise", rise_idx
    elif step_ok:
        kind, idx = "step_stable", step_idx
    else:
        # rule C tail check: end-only elevation of 2-5 readings, <7d window
        rest = _med(cy[:-5]) if len(cy) > 5 else base
        for tail in (5, 4, 3, 2):
            if len(cy) - tail < 6:
                continue
            seg_tail = cy[-tail:]
            if min(seg_tail) >= rest + CFG["tail_delta"]:
                mid = 0.5 * (ct[-tail - 1] + ct[-tail])
                if ct[-1] - mid < 7.0:
                    return "insufficient_data", None
                break
        return "no_change", None

    if kind == "sustained_rise":
        ro = rise_onset(bt, by, ct, cy, rise_anchor)
        onset = ro if ro is not None else 0.5 * (ct[idx - 1] + ct[idx]) if 0 < idx < len(ct) else ct[min(idx, len(ct) - 1)]
    else:
        onset = 0.5 * (ct[idx - 1] + ct[idx]) if 0 < idx < len(ct) else ct[min(idx, len(ct) - 1)]

    # ---------- rule C: the detected change may be only an
    # end-of-series departure (2-5 elevated readings, <7d window).
    # It is rule C only when no earlier confirmed change exists;
    # otherwise the earlier change is the answer. ----------
    rest = _med(cy[:-8]) if len(cy) > 8 else _med(cy)
    suf = 0
    while suf < len(cy) and cy[len(cy) - 1 - suf] >= rest + CFG["tail_delta"]:
        suf += 1
    if 2 <= suf <= 5 and suf < len(cy) and _depth == 0:
        mid = 0.5 * (ct[len(ct) - suf - 1] + ct[len(ct) - suf])
        if ct[-1] - mid < 7.0:
            lab2, on2 = analyse(ct[:-suf],
                                [math.exp(y) for y in cy[:-suf]], 1)
            if lab2 in LABELS_CHANGE:
                return lab2, on2
            return "insufficient_data", None
    return kind, onset


def solve_case(ts, vs):
    label, onset = analyse(ts, vs)
    if label in LABELS_CHANGE:
        onset = float(min(max(onset, ts[0]), ts[-1]))
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.readline())
        ans = solve_case(data["timestamps"], data["values"])
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
