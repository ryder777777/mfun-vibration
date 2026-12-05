#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation (make.fun program/v1).

Reads a UTF-8 JSON line {timestamps, values} from MAKEFUN_INPUT_DIR/<stem>.in
(default /input), writes {"label", "onset_time"} to MAKEFUN_OUTPUT_DIR/<stem>.out.
Python 3.13 standard library only. Deterministic.
"""
import json
import math
import os
from statistics import median

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


def mad1(xs):
    if not xs:
        return 0.0
    m = median(xs)
    return median([abs(x - m) for x in xs]) or 1e-9


def p90(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.9 * len(s)))]


def rolling_median(xs, w=5):
    h = w // 2
    n = len(xs)
    return [median(xs[max(0, i - h) : min(n, i + h + 1)]) for i in range(n)]


def split_floor(vs):
    """Floor (inactive) readings: below the biggest log10-gap, kept only when every
    low reading sits >= ~4x below every main reading (sensor floor, not a regime)."""
    n = len(vs)
    idx_all = list(range(n))
    if n < 6:
        return idx_all, []
    lg = [math.log10(v) for v in vs]
    order = sorted(range(n), key=lambda i: lg[i])
    bgap, bidx = 0.0, -1
    for j in range(n - 1):
        d = lg[order[j + 1]] - lg[order[j]]
        if d > bgap:
            bgap, bidx = d, j
    if bidx < 0 or bgap < 0.7:
        return idx_all, []
    low, high = order[: bidx + 1], order[bidx + 1 :]
    if not low or not high:
        return idx_all, []
    if max(vs[i] for i in low) * 4.0 < min(vs[i] for i in high):
        return sorted(high), sorted(low)
    return idx_all, []


def find_glitches(idx, vs):
    """Isolated single readings far (>=~8x) from the local level of both neighbours,
    whose neighbours agree with each other."""
    gl = set()
    lg = [math.log10(vs[i]) for i in idx]
    for k in range(1, len(idx) - 1):
        a, b = lg[k - 1], lg[k + 1]
        if abs(lg[k] - (a + b) / 2.0) > 0.9 and abs(a - b) < 0.45:
            gl.add(idx[k])
    return gl


def scan_candidates(ct, cl):
    """All confirmed two-level splits (>=6 pre spanning >=10d, >=7 post spanning >=14d,
    score = shift / pre-noise >= 2.5, shift >= 0.07). Clustered, best-score per region."""
    m = len(cl)
    if m < 13:
        return []
    stride = max(1, m // 1200)
    st = ct[::stride]
    sl = cl[::stride]
    ms = len(sl)
    step = max(1, ms // 160)
    cands = []
    for k in range(6, ms - 6, step):
        if st[k] - st[0] < 10.0 or st[-1] - st[k] < 14.0:
            continue
        L1 = median(sl[:k])
        L2 = median(sl[k:])
        shift = L2 - L1
        if shift <= 0:
            continue
        nz = mad1(sl[:k]) * 1.4826
        sc = shift / max(nz, 0.02)
        if sc >= 2.5 and shift >= 0.07:
            kf = min(m - 7, max(6, k * stride))
            if ct[kf] - ct[0] < 10.0 or ct[-1] - ct[kf] < 14.0:
                continue
            cands.append([sc, kf])
    if not cands:
        return []
    # score kept candidates on the full series (coarse k is fine: the onset comes
    # from the crossing scan, not from k)
    refined = []
    for sc, kf in cands[:6]:
        L1 = median(cl[:kf])
        L2 = median(cl[kf:])
        shift = L2 - L1
        if shift <= 0:
            continue
        nz = mad1(cl[:kf]) * 1.4826
        refined.append((shift / max(nz, 0.02), kf, L1, L2, nz))
    # cluster by k proximity, keep best of each cluster
    refined.sort(key=lambda c: -c[0])
    kept = []
    for c in refined:
        if all(abs(c[1] - o[1]) > 4 for o in kept):
            kept.append(c)
    return kept[:6]


def onset_runs(ct, cl, level, margin, reach_idx, min_run=8, gap_tol=2, need_end=False,
        need_elevation=False, peak=None):
    """Smoothed-crossing runs above level+margin (tolerating short dips). A crossing
    qualifies when its run is long enough and reaches reach_idx (or the series end, or
    is followed by the elevation peak). Returns the earliest qualifying onset (bracket
    midpoint) or None."""
    thr = level + margin
    sm = rolling_median(cl, 5)
    m = len(sm)
    best = None
    i = 1
    while i < m - 3:
        if sm[i] > thr:
            j = i
            gaps = 0
            last_above = i
            while j < m:
                if sm[j] > thr:
                    last_above = j
                    gaps = 0
                else:
                    gaps += 1
                    if gaps > gap_tol:
                        break
                j += 1
            run_len = last_above - i + 1
            ok = run_len >= min_run
            if ok and need_end:
                ok = last_above >= min(reach_idx, m - 1) - 1
            if ok and need_elevation and peak is not None:
                ok = max(cl[i : min(m, last_above + 10)]) >= peak - 0.05
            if ok and i <= reach_idx:
                best = (ct[i - 1] + ct[i]) / 2.0 if i > 0 else ct[0]
                break
            i = last_above + 1
        else:
            i += 1
    return best


def detect_spike(ct, cl, sm, k_hint=None):
    """Peak-anchored spike_recovery: a genuine multi-reading, multi-day elevation above
    the pre-peak baseline that peaks and then settles back near the earlier band."""
    m = len(cl)
    if m < 20:
        return None
    pk_i = max(range(8, m - 4), key=lambda j: sm[j])
    pk = max(cl)
    pre = sm[: max(6, pk_i - 2)]
    # baseline: the deepest (minimum-median) window among halve/quarter of the pre-peak
    # stretch — elevation only pushes a window's median up, never down
    cands_win = []
    for frac in (2, 4):
        w = pre[: max(8, len(pre) // frac)]
        if len(w) >= 8:
            cands_win.append(w)
    if not cands_win:
        cands_win = [pre]
    base_w = min(cands_win, key=median)
    base = median(base_w)
    nz = mad1(pre[: max(8, len(pre) // 2)]) * 1.4826
    # band top: prefer the candidate split's pre-segment (excludes the change region)
    if k_hint is not None and 8 <= k_hint <= pk_i:
        band_top = p90(cl[:k_hint])
    else:
        band_top = p90(pre[: max(8, len(pre) // 2)])
    if pk - base <= max(3.0 * nz, 0.25):
        return None
    tail_v = median(sm[-max(3, m // 5) :])
    fall = pk - tail_v
    if fall <= max(1.5 * nz, 0.15):
        return None
    if tail_v > band_top + 0.15:
        return None
    # the fall must really come back toward the earlier band
    post_min = min(sm[pk_i:])
    if post_min > band_top + 0.2:
        return None
    # elevation must be sustained: multi-reading and multi-day (not a transient)
    thr_core = (band_top + pk) / 2.0
    core = [j for j in range(max(0, pk_i - 10), min(m, pk_i + 8)) if sm[j] >= thr_core]
    if len(core) < 4 or (ct[core[-1]] - ct[core[0]]) < 1.0:
        return None
    near_peak = pk - 0.05
    reach = next((j for j in range(pk_i, m) if sm[j] >= near_peak), pk_i)
    onset = onset_runs(ct, sm, base, thr_core - base, reach, min_run=6, gap_tol=2,
                       need_elevation=True, peak=pk)
    if onset is None:
        onset = ct[core[0]]
    return "spike_recovery", round(onset, 4)


def trend_rise(ct, cl, sm):
    """Slow sustained rise invisible to the split-scan: the tail quarter sits clearly
    above the head half and the smoothed series ends at its top."""
    m = len(cl)
    if m < 20:
        return None
    head = median(sm[: m // 2])
    tail_v = median(sm[-max(3, m // 5) :])
    nz = mad1(sm[: m // 2]) * 1.4826
    if tail_v - head < max(2.5 * nz, 0.06):
        return None
    if sm[-1] < tail_v - max(1.0 * nz, 0.05):
        return None
    thr_high = head + max(2.0 * nz, 0.06)
    thr_low = head + max(1.0 * nz, 0.03)
    dep = find_departure(ct, cl, thr_high, thr_low)
    if dep is None:
        return None
    dep = walk_back_rise(ct, sm, dep, head, nz)
    onset = (ct[dep - 1] + ct[dep]) / 2.0 if dep > 0 else ct[0]
    return "sustained_rise", round(onset, 4)


def falls_back(ct, cl, sm, dep, level, nz):
    """True when the level, after leaving the baseline band, later falls back into it
    for a sustained stretch (recurring operating levels, not a persistent change)."""
    m = len(sm)
    thr = level + max(1.5 * nz, 0.05)
    below = 0
    for j in range(dep + 4, m):
        if sm[j] <= thr:
            below += 1
            if below >= 5:
                return True
        else:
            below = 0
    return False


def walk_back_rise(ct, sm, dep, level, nz, band_top=None):
    """For rises: walk the departure back to the start of the continuous rising stretch,
    stopping at a real backward drop or where the local slope fades to noise."""
    m = len(sm)
    j = dep
    floor_lim = max(1, dep - 60)
    drop = max(1.0 * nz, 0.05)
    post_span = max(1.0, ct[m - 1] - ct[dep])
    slope_min = max(0.35 * (sm[m - 1] - sm[dep]) / post_span, 0.001)
    while j - 1 > floor_lim:
        if sm[j - 1] < sm[j] - drop:
            break
        dt = max(1e-9, ct[j] - ct[j - 1])
        if (sm[j] - sm[j - 1]) / dt < slope_min:
            break
        j -= 1
    return j


def recurring_level(ct, cl, dep, thr_high, thr_low):
    """An earlier sustained run above thr_high that later returned below thr_low means
    the 'new' level is a recurring operating level, not a persistent change."""
    sm = rolling_median(cl, 5)
    m = len(sm)
    i = 1
    while i < m - 3:
        if sm[i] > thr_high:
            j = i
            gaps = 0
            last_above = i
            while j < m:
                if sm[j] > thr_high:
                    last_above = j
                    gaps = 0
                else:
                    gaps += 1
                    if gaps > 2:
                        break
                j += 1
            run_len = last_above - i + 1
            if run_len >= 6 and last_above < dep - 2:
                below = 0
                for jj in range(last_above + 1, dep):
                    if sm[jj] <= thr_low:
                        below += 1
                        if below >= 3:
                            return True
                    else:
                        below = 0
            i = last_above + 1
        else:
            i += 1
    return False


def find_departure(ct, cl, thr_high, thr_low):
    """The reading where the baseline leaves and never returns: the first index of the
    thr_high run reaching the series end, refined back to the start of the thr_low run
    containing it (the sustained low-threshold run)."""
    m = len(cl)
    sm = rolling_median(cl, 5)

    def runs_at(thr):
        out = []
        i = 1
        while i < m - 3:
            if sm[i] > thr:
                j = i
                gaps = 0
                last_above = i
                while j < m:
                    if sm[j] > thr:
                        last_above = j
                        gaps = 0
                    else:
                        gaps += 1
                        if gaps > 2:
                            break
                    j += 1
                out.append((i, last_above))
                i = last_above + 1
            else:
                i += 1
        return out

    dep_high = None
    for a, b in runs_at(thr_high):
        if b >= m - 4:
            dep_high = a
            break
    if dep_high is None:
        return None
    for a, b in runs_at(thr_low):
        if a <= dep_high <= b:
            return a
    return dep_high


def rule_c_tail(ct, cl, act_ts, glitches):
    """Rule C: clear upward departure ONLY at the very end — 2-5 elevated active
    readings (post glitch-exclusion) and last-active − midpoint(last pre-departure
    active, first elevated tail) < 7 days."""
    m = len(cl)
    base = median(cl[: max(6, m // 2)])
    nz = mad1(cl[: max(6, m // 2)]) * 1.4826
    thr = base + max(4.0 * nz, 0.18)
    lg = dict(zip(ct, cl))
    run = []
    for i in range(len(act_ts) - 1, -1, -1):
        t = act_ts[i]
        v = lg.get(t)
        if v is not None and v > thr:
            run.append(t)
        elif t in glitches:
            continue
        else:
            break
    run.reverse()
    elev_clean = [t for t in run if t not in glitches]
    if not run or not (2 <= len(elev_clean) <= 5):
        return False
    pre = None
    for t in act_ts:
        if t >= run[0]:
            break
        v = lg.get(t)
        if (v is not None and v <= thr) or (v is None and t in glitches):
            pre = t
    if pre is None:
        return False
    mid = (pre + run[0]) / 2.0
    return (act_ts[-1] - mid) < 7.0


def classify(ts, vs):
    idx, floors = split_floor(vs)
    if len(idx) < 15:  # rule A
        return "insufficient_data", None
    ats = [ts[i] for i in idx]
    if ats[-1] - ats[0] < 14.0:  # rule B
        return "insufficient_data", None

    glitches = find_glitches(idx, vs)
    ct, cl = [], []
    for i in idx:
        if i not in glitches:
            ct.append(ts[i])
            cl.append(math.log10(vs[i]))
    m = len(cl)
    if m < 13:
        return "insufficient_data", None

    sm = rolling_median(cl, 5)

    cands = scan_candidates(ct, cl)

    # --- spike_recovery FIRST: peak-anchored, independent of any split ---
    spk = detect_spike(ct, cl, sm, cands[0][1] if cands else None)
    if spk is not None:
        label, onset = spk
        onset = min(max(onset, ts[0]), ts[-1])
        return label, round(onset, 4)

    if not cands:
        # trend fallback: a slow sustained rise the split-scan cannot see
        tr = trend_rise(ct, cl, sm)
        if tr is not None:
            label, onset = tr
            onset = min(max(onset, ts[0]), ts[-1])
            return label, round(onset, 4)
        if rule_c_tail(ct, cl, ats, glitches):
            return "insufficient_data", None
        return "no_change", None

    sc, k, L1, L2, nz = cands[0]

    # --- departure for rise/step: the run that leaves the baseline and never returns ---
    thr_high = L1 + max(2.2 * nz, 0.06)
    thr_low = L1 + max(2.0 * nz, 0.035)
    dep = find_departure(ct, cl, thr_high, thr_low)
    if dep is None:
        if rule_c_tail(ct, cl, ats, glitches):
            return "insufficient_data", None
        return "no_change", None

    if recurring_level(ct, cl, dep, thr_high, thr_low):
        if rule_c_tail(ct, cl, ats, glitches):
            return "insufficient_data", None
        return "no_change", None

    post = cl[dep:]
    tail_v = median(post[-max(3, len(post) // 4) :])
    mid_v = median(post[: max(3, len(post) // 3)])
    band_top = p90(cl[:dep])
    # recurring operating levels: the level falls back into the baseline band later
    if falls_back(ct, cl, sm, dep, cands[0][2], nz):
        if rule_c_tail(ct, cl, ats, glitches):
            return "insufficient_data", None
        return "no_change", None
    if tail_v - mid_v > max(1.2 * nz, 0.06):
        label = "sustained_rise"
    elif abs(tail_v - L2) < max(2.0 * nz, 0.15):
        label = "step_stable"
    elif L2 - L1 >= 0.07:
        label = "sustained_rise"
    else:
        label = "no_change"
    if label == "no_change":
        if rule_c_tail(ct, cl, ats, glitches):
            return "insufficient_data", None
        return "no_change", None

    if label == "sustained_rise":
        dep = walk_back_rise(ct, sm, dep, L1, nz)
    onset = (ct[dep - 1] + ct[dep]) / 2.0 if dep > 0 else ct[0]
    onset = min(max(onset, ts[0]), ts[-1])
    return label, round(onset, 4)


def solve_case(ts, vs):
    label, onset = classify(ts, vs)
    if label in CHANGE_LABELS:
        if onset is None:
            onset = (ts[0] + ts[-1]) / 2.0
        onset = min(max(float(onset), ts[0]), ts[-1])
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def emit_all():
    names = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".in"))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in names:
        stem = name[:-3]
        out = {"label": "no_change", "onset_time": None}
        try:
            with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as fh:
                raw = json.loads(fh.readline())
            ts = [float(x) for x in raw["timestamps"]]
            vs = [float(x) for x in raw["values"]]
            if (
                len(ts) == len(vs)
                and len(ts) >= 4
                and all(map(math.isfinite, ts))
                and all(map(math.isfinite, vs))
            ):
                out = solve_case(ts, vs)
        except Exception:
            out = {"label": "no_change", "onset_time": None}
        with open(os.path.join(OUTPUT_DIR, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    emit_all()
