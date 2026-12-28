"""Measure a composite record: sync, fields, lines, levels, burst, where the picture sits.

Times are microseconds from the 50 % point of the line's falling sync edge. Levels are mV from
blanking (back porch between sync and burst), as measured, never rescaled.
"""
import numpy as np

import vbi

STD = {   # nominal, tolerance
    "625/50": dict(H=(64.0, .032), lpf=312.5, sync=(4.7, .2), amp=(300, 30), white=700,
                   act_start=10.5, act_end=62.5, first=(23, 336), last=(310, 623)),
    "525/60": dict(H=(63.5556, .032), lpf=262.5, sync=(4.7, .2), amp=(286, 29), white=714,
                   act_start=9.4, act_end=62.05, first=(21, 283), last=(263, 525)),
}
# (timing, burst switches): colour systems by carrier. Cycles per line and burst start are None where no
# broadcast standard fixes them (PAL-60 and NTSC-4.43 only exist in players, consoles and generators).
SYSTEMS = {
    ("625/50", True): {
        "PAL": dict(f=4.43361875, cpl=283.7516, start=(5.6, .1), cycles=(10, 1), amp=(300, 30)),
        "PAL-N": dict(f=3.58205625, cpl=229.2516, start=(5.6, .1), cycles=(9, 1), amp=(300, 30))},
    ("525/60", True): {
        "PAL-60": dict(f=4.43361875, cpl=None, start=None, cycles=(10, 1), amp=(300, 30)),
        "PAL-M": dict(f=3.575611, cpl=227.25, start=(5.8, .1), cycles=(9, 1), amp=(286, 29))},
    ("525/60", False): {
        "NTSC": dict(f=3.579545, cpl=227.5, start=(5.3, .1), cycles=(9, 1), amp=(286, 29)),
        "NTSC-4.43": dict(f=4.43361875, cpl=None, start=None, cycles=(10, 1), amp=(286, 29))},
    ("625/50", False): {
        "NTSC colour on 625 lines": dict(f=4.43361875, cpl=None, start=None, cycles=(10, 1), amp=(300, 30)),
        "PAL-N carrier, burst not switching": dict(f=3.58205625, cpl=229.2516, start=(5.6, .1), cycles=(9, 1), amp=(300, 30)),
        "NTSC colour on 625 lines, 3.58 MHz": dict(f=3.579545, cpl=None, start=None, cycles=(9, 1), amp=(300, 30))},
}


class NoVideo(ValueError):
    """The record holds nothing that looks like composite video."""


def system(std, pal, f):
    """Nearest colour system: name and its numbers."""
    return min(SYSTEMS[std, bool(pal)].items(), key=lambda k: abs(k[1]["f"] - f))


def box(x, n):
    """Centred moving average, odd length."""
    n = max(1, int(n) | 1)
    if n == 1:
        return x.astype(np.float32)
    h = n // 2
    c = np.cumsum(np.concatenate([np.zeros(1), np.full(h, x[0], np.float64), x,
                                  np.full(h, x[-1], np.float64)]), dtype=np.float64)
    return ((c[n:] - c[:-n]) / n).astype(np.float32)


def crossings(y, thr):
    b = y < thr
    e = np.flatnonzero(b[1:] != b[:-1])
    return e[b[e + 1]], e[~b[e + 1]]


def refine(y, i, lo, hi, fall, r):
    """Sub-sample position where y crosses halfway lo..hi nearest to i, within r samples."""
    th = (lo + hi) / 2
    a, b = max(0, i - r), min(len(y) - 1, i + r)
    s = y[a:b + 1] < th
    k = np.flatnonzero(s[1:] & ~s[:-1] if fall else ~s[1:] & s[:-1])
    if not len(k):
        return np.nan
    k = a + k[np.argmin(abs(a + k - i))]
    return k + (th - y[k]) / (y[k + 1] - y[k])


def find_pulses(v, fs):
    """All sync pulses: fall, width (us), and the global tip / blanking estimates. fs in MHz."""
    slow = box(box(v, fs / 4.43361875), fs / 3.579545)       # nulls at both subcarriers
    fine = box(v, .1 * fs)
    # local sync tip: minimum per 100 us, smoothed over ~2 ms, so hum and AC coupling do not matter
    bl = max(1, min(len(v), int(100 * fs)))
    nb = max(1, len(v) // bl)
    mins = np.array([slow[k * bl:(k + 1) * bl if k < nb - 1 else None].min() for k in range(nb)])
    pad = np.pad(mins, 10, "edge")
    tips = np.array([np.median(pad[k:k + 21]) for k in range(nb)])
    # Where sync is missing for many lines the lowest level is picture or blanking. Real sync still
    # comes once per field, so do not let the tip drift far from the lowest level within +-21 ms.
    w = min(210, nb - 1)
    calm = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(mins, 1, "edge"), 3), 1)
    floor = np.percentile(np.lib.stride_tricks.sliding_window_view(np.pad(calm, w, "reflect" if w else "edge"),
                                                                 2 * w + 1), 2, axis=1)
    top = float(np.percentile(slow[::7], 99.8))
    tips = np.where(tips - floor > .12 * (top - floor), floor, tips)
    tip = np.interp(np.arange(0, len(v), 64), (np.arange(nb) + .5) * bl, tips)
    tip = np.repeat(tip, 64)[:len(v)].astype(np.float32)
    rel = slow - tip
    thr = .15 * float(np.percentile(rel[::7], 99.8))
    for _ in range(3):                                       # settle on half the sync height
        f, r = crossings(rel, thr)
        if not len(f) or not len(r):
            raise NoVideo("no sync pulses found")
        j = np.searchsorted(r, f, "right")
        ok = j < len(r)
        f, r = f[ok], r[j[ok]]
        w = (r - f) / fs
        n = (w > 3) & (w < 7)
        if not n.any():
            raise NoVideo("no pulse of normal sync width found")
        p = r[n] + int(.55 * fs)
        p = p[p < len(v)]
        amp = float(np.median(rel[p]))
        thr = amp / 2
    out = []
    R = int(.35 * fs)
    for a, b in zip(f, r):
        t = tip[a]
        x, y = refine(fine, a, t, t + amp, True, R), refine(fine, b, t, t + amp, False, R)
        if np.isfinite(x) and np.isfinite(y) and (y - x) / fs > 1:
            out.append((x, (y - x) / fs))
    out = np.array(out).reshape(-1, 2)
    return out[:, 0], out[:, 1], fine, slow, amp


def coarse_carrier(v, fs, falls):
    """Average burst spectrum; None when there is no clear peak between 3 and 5 MHz."""
    a, b = int(5.2 * fs), int(8.2 * fs)
    sel = falls[np.linspace(0, len(falls) - 1, min(400, len(falls))).astype(int)].astype(int)
    sel = sel[sel + b < len(v)]
    if not len(sel) or fs < 12:
        return None
    seg = v[sel[:, None] + np.arange(a, b)]
    x = np.arange(b - a)
    seg = seg - seg.mean(1, keepdims=True)
    seg = seg * np.hanning(b - a)
    n = 1 << 16
    P = (abs(np.fft.rfft(seg, n)) ** 2).mean(0)
    fr = np.fft.rfftfreq(n, 1 / fs)
    m = (fr > 3) & (fr < 5)
    k = np.flatnonzero(m)[np.argmax(P[m])]
    amp = 2 * np.sqrt(P[k]) / np.hanning(len(x)).sum()
    if not 0 < k < len(P) - 1:
        return None
    d = .5 * (P[k - 1] - P[k + 1]) / (P[k - 1] - 2 * P[k] + P[k + 1])
    return (k + d) * fr[1], amp


def demod(v, fs, f, falls, a, b):
    """Burst amplitude (peak) and phase against one continuous carrier, window a..b us, whole cycles."""
    n = int(round(np.floor((b - a) * f) / f * fs))
    i = np.round(falls + a * fs).astype(int)
    ok = (i >= 0) & (i + n < len(v))
    z = np.full(len(falls), np.nan + 0j)
    if ok.any():
        idx = i[ok][:, None] + np.arange(n)
        s = v[idx].astype(np.float64)
        s -= s.mean(1, keepdims=True)
        z[ok] = 2 * (s * np.exp(-2j * np.pi * (f / fs) * idx)).mean(1)
    return z


def lock_carrier(v, fs, f0, falls, H, groups, a, b, std):
    """Refine the carrier from line-to-line phase. Returns f, switching (PAL) or not, swing in degrees."""
    d, par = [], []
    z = demod(v, fs, f0, falls, a, b)
    amp = np.nanmedian(abs(z))
    for g in groups:
        k = np.round((falls[g] - falls[g[0]]) / fs / H).astype(int)
        m = np.flatnonzero((np.diff(k) == 1) & (abs(z[g][1:]) > amp / 2) & (abs(z[g][:-1]) > amp / 2))
        q = z[g][m + 1] / z[g][m]
        d.append(q / abs(q)); par.append(np.where(k[m] % 2, -1, 1))
    if not d or sum(map(len, d)) < 8:
        return None
    same = np.mean([abs(np.mean(q)) for q in d if len(q)])
    alt = np.mean([abs(np.mean(q * p)) for q, p in zip(d, par) if len(q)])
    pal = bool(alt > same)
    err, swing = [], []
    for q, p in zip(d, par):
        if len(q) < 8:
            continue
        A, B = np.angle(q[p > 0].mean()), np.angle(q[p < 0].mean())
        if pal:                                    # +-90 deg alternating around the frequency error
            half = np.angle(np.exp(1j * (A - B))) / 2
            mid = np.angle(np.exp(1j * (A - half)))
            mid = np.angle(np.exp(2j * mid)) / 2   # known modulo 180 deg: take the nearest
            err.append(mid); swing.append(abs(np.degrees(half)))
        else:
            err.append(np.angle(q.mean()))
    # Line-to-line phase leaves steps of one cycle per line (half a cycle with PAL switching). A burst
    # is too short to choose by itself; crystals are within some 100 ppm, so take the step nearest to
    # a standard carrier, within reach of the coarse value (which was 21 kHz off on a VHS tape).
    step = 1 / (2 * H) if pal else 1 / H
    c = f0 + np.median(err) / (2 * np.pi * H) + step * np.arange(-4, 5)
    c = c[abs(c - f0) < .03]
    f = min(c, key=lambda x: min(abs(x - s["f"]) for s in SYSTEMS[std, pal].values()))
    for _ in range(2):                             # then over whole fields
        z = demod(v, fs, f, falls, a, b)
        sl = []
        for g in groups:
            k = np.round((falls[g] - falls[g[0]]) / fs / H).astype(int)
            ok = abs(z[g]) > amp / 2
            if ok.sum() < 20:
                continue
            m = 2 if pal else 1                    # twice the phase removes the +-45 deg... switch
            ph = np.unwrap(np.angle((z[g][ok] / abs(z[g][ok])) ** (2 * m))) / (2 * m)
            sl.append(np.polyfit(falls[g][ok] / fs, ph, 1)[0])
        if sl:
            f += np.median(sl) / (2 * np.pi)
    return f, pal, float(np.median(swing)) if swing else 0.0


def ranges(n):
    """[23,24,25,40] -> '23-25, 40'"""
    n = sorted(int(x) for x in n)
    if not n:
        return "none"
    out, a, p = [], n[0], n[0]
    for x in n[1:] + [None]:
        if x is None or x != p + 1:
            out.append(f"{a}-{p}" if p > a else f"{a}")
            a = x
        p = x
    return ", ".join(out)


def follow(fn, s0, stop, H):
    """Line starts from s0 to stop, each from the sync pulse before it, as a TV follows a tape: fn are the
    pulses of line width, H the line period, all in samples. Returns positions, and which are real pulses."""
    at, real = [s0], [False]
    for x in fn[np.searchsorted(fn, s0 + .1 * H):np.searchsorted(fn, stop - .25 * H)]:
        gap = x - at[-1]
        if gap < .8 * H:                                     # too early: noise, or a pulse in mid line
            continue
        for _ in range(max(1, int(round(gap / H))) - 1):     # lines without a pulse
            at.append(at[-1] + H); real.append(False)
        at.append(x); real.append(True)
    while at[-1] + H < stop - .25 * H:
        at.append(at[-1] + H); real.append(False)
    return np.array(at), real


def analyse(v, dt):
    """v in volts, dt in seconds. Returns a dict with everything measured, and a per-line table."""
    fs = 1e-6 / dt
    v = np.asarray(v, np.float32)
    fall, width, fine, slow, amp0 = find_pulses(v, fs)
    normal = (width > 3.4) & (width < 7)
    fn = fall[normal]
    d = np.diff(fn) / fs
    d = d[(d > 55) & (d < 72)]
    res = dict(sample_rate_MHz=round(fs, 4), duration_ms=round(len(v) * dt * 1e3, 3))
    H = float(np.median(d)) if len(d) else np.nan
    # vertical sync: groups of broad pulses
    broad = np.flatnonzero(width > 10)
    vs = [i for n, i in enumerate(broad) if n == 0 or (fall[i] - fall[broad[n - 1]]) / fs > 5 * 72]
    if len(vs) > 1 and fall[vs[0]] / fs < .55 * (H if np.isfinite(H) else 64):
        vs = vs[1:]                                  # the capture began inside this one: its start is not known
    if len(d) > 50:                                  # fit whole runs for a precise line period
        per, jit, pp = [], [], []
        cuts = np.searchsorted(fn, fall[vs]) if vs else np.array([], int)
        for run in np.split(fn, cuts):
            if len(run) < 60:
                continue
            k = np.round((run - run[0]) / fs / H)
            c = np.polyfit(k, run / fs, 1)
            e = run / fs - np.polyval(c, k)
            per.append(c[0]); jit.append(e.std() * 1e3); pp.append(np.ptp(e) * 1e3)
        if per:
            H = float(np.median(per))
            res["jitter_rms_ns"], res["jitter_pp_ns"] = float(np.median(jit)), float(np.max(pp))
        else:                                        # sync only around vertical blanking: fit across fields
            for _ in range(3):
                k = np.round((fn - fn[0]) / fs / H)
                ok = abs((fn - fn[0]) / fs - k * H) < 3
                if ok.sum() > 20:
                    H = float(np.polyfit(k[ok], fn[ok] / fs, 1)[0])
    # A tape wanders: its lines do not stay on an even grid. When paused or winding, a VCR also makes a vertical
    # sync of its own, one long pulse (so do some computers, with steady lines). Then the lines are followed from pulse to pulse.
    loose = np.isfinite(H) and res.get("jitter_pp_ns", 0) > 1000
    long_v = loose and bool(vs) and float(np.median(width[vs])) > 100
    if loose:
        H = float(np.mean(d[abs(d - np.median(d)) < 2]))
        if len(vs) > 1 and not long_v:                       # within a field a tape runs a little fast or slow, and jumps
            T = np.diff(fall[vs]) / fs                       # back where the heads switch: average over whole fields
            H = float(np.median(T / (np.round(2 * T / H) / 2)))
    res["H_us"] = H
    # fields
    fields = []
    for q, i in enumerate(vs):
        t = fall[i]
        before = fn[(fn < t - .2 * fs)]
        ph = ((t - before[-1]) / fs / H) % 1 if len(before) and np.isfinite(H) else np.nan
        end = fall[vs[q + 1]] if q + 1 < len(vs) else None
        nb = [width[b] for b in broad if 0 <= (fall[b] - t) / fs < 10 * H]
        at = (fall - t) / fs / H * 2                 # equalising pulses sit on the half lines around V
        eq = (width < 3.4) & (abs(at) < 20) & (abs(at - np.round(at)) < .04)
        fields.append(dict(start=t, phase=ph, half=bool(.25 < ph < .75) and not long_v,
                           lines=(end - t) / fs / H if end is not None else None,
                           broad_count=len(nb), broad_us=float(np.median(nb)),
                           equalising=int(eq.sum()),
                           eq_us=float(np.median(width[eq])) if eq.any() else None))
    lpf = [f["lines"] for f in fields if f["lines"]]
    std = "625/50" if (np.median(lpf) > 290 if lpf else (H > 63.78)) else "525/60"
    res["standard"] = std
    if lpf:
        res["lines_per_field"] = [round(x, 3) for x in lpf]
        res["field_rate_Hz"] = 1e6 / (np.mean(lpf) * H)
        halves = [f["half"] for f in fields]
        res["interlaced"] = any(a != b for a, b in zip(halves, halves[1:]))
    if fields:
        for k in ("broad_count", "broad_us", "equalising", "eq_us"):
            res[k] = [f[k] for f in fields]
    # without interlace every field is numbered 1.. , also when its sync starts in mid line
    prog = "interlaced" in res and not res["interlaced"]
    # line numbers
    L = []      # (field index, line number, fall)
    if fields:
        first = (1, 313) if std == "625/50" else (4, 266)
        fl = np.sort(fall)
        # a partial field before the first vertical sync gets the numbers it would have had
        lead = dict(fields[0])
        if len(lpf) and fields[0]["start"] / fs > 12 * H:
            n = lpf[1] if len(lpf) > 1 else lpf[0]
            lead.update(start=fields[0]["start"] - n * H * fs,
                        half=fields[1]["half"] if len(fields) > 1 else fields[0]["half"], lead=True)
            use = [lead] + fields
        else:
            use = fields
        for q, f in enumerate(use):
            s0 = f["start"] + (.5 * H * fs if f["half"] else 0)
            n0 = (first[0] + 1 if prog else first[1] + 1) if f["half"] else first[0]
            stop = use[q + 1]["start"] if q + 1 < len(use) else len(v)
            # a V start in the middle of the line keeps that line in this field
            k = 0
            if loose:
                f["at"], ok = follow(fn, s0, stop, H * fs)
                L += [(q, n0 + k, x, y) for k, (x, y) in enumerate(zip(f["at"], ok))]
                continue
            while s0 + k * H * fs < stop - .25 * H * fs:
                p = s0 + k * H * fs
                j = np.searchsorted(fl, p - 1.5 * fs)
                if j < len(fl) and abs(fl[j] - p) < 1.5 * fs:
                    L.append((q, n0 + k, fl[j], True))
                else:
                    L.append((q, n0 + k, p, False))
                k += 1
    else:
        L = [(0, n, x, True) for n, x in enumerate(fn)]
    order = np.argsort(fall)
    wmap = dict(zip(fall[order], width[order]))
    fld = np.array([x[0] for x in L]); num = np.array([x[1] for x in L]); fa = np.array([x[2] for x in L])
    real = np.array([x[3] for x in L])
    wid = np.array([wmap.get(x, np.nan) for x in fa])
    usual = real & (wid > 3.4) & (wid < 7)
    lost = np.zeros(len(fa), bool)
    if (~real).any() and usual.sum() > 10 and not loose:
        # Lines without a sync pulse that are not part of vertical sync: place them between the
        # lines that have one
        HL = (H if np.isfinite(H) else 64) * fs
        g = np.round((fa - fa[usual][0]) / HL)
        o = np.argsort(g[usual])
        gu, fu = g[usual][o], fa[usual][o]
        est = np.interp(g, gu, fu - gu * HL) + g * HL
        ii = (est + 2.35 * fs).astype(int).clip(0, len(v) - 1)
        iu = (fu + 2.35 * fs).astype(int).clip(0, len(v) - 1)
        low = np.interp(g, gu, slow[iu])
        high = lambda d: slow[(est + d * fs).astype(int).clip(0, len(v) - 1)] > low + .5 * amp0
        lost = ~real & high(2.35) & high(-1.0) & (abs(est - fa) < 1.5 * fs)
        fa = np.where(lost, est, fa)
        wid[lost] = np.median(wid[usual])
    full = fa + (H if np.isfinite(H) else 64) * fs
    keep = (usual | lost) & (fa > 2 * fs) & (full < len(v))               # whole lines only
    lost = lost[keep]
    fld, num, fa, wid, full = fld[keep], num[keep], fa[keep], wid[keep], full[keep]
    if not len(fa):
        raise NoVideo("no normal lines found")
    HH = H if np.isfinite(H) else (64.0 if std == "625/50" else 63.5556)
    res["lines_measured"] = len(fa)
    if lost.all():
        raise NoVideo("no normal lines found")
    res["sync_us"] = float(np.median(wid[~lost]))
    res["sync_us_range"] = [float(x) for x in np.percentile(wid[~lost], (1, 99))]
    # levels per line
    def level(sig, a, b, ref):
        i = np.round(ref + a * fs).astype(int)
        n = max(1, int((b - a) * fs))
        out = np.full(len(ref), np.nan)
        ok = (i >= 0) & (i + n <= len(v))
        if ok.any():
            out[ok] = np.median(sig[i[ok][:, None] + np.arange(n)], 1)
        return out
    rise = fa + wid * fs
    tip = level(fine, 1.0, 3.2, fa)
    own = tip.copy()                                         # on lines without sync this is blanking itself
    blank = level(fine, .25, .65, rise)
    front = level(slow, -.8, -.4, fa)
    has_sync = ~lost
    tip[lost] = own[lost] - np.nanmedian((blank - tip)[has_sync])
    res["sync_mV"] = float(np.nanmedian(blank - tip) * 1e3)
    res["blank_V"], res["tip_V"] = float(np.nanmedian(blank)), float(np.nanmedian(tip))
    res["blank_wander_mV"] = float(np.ptp(np.nanpercentile(blank, (2, 98))) * 1e3)
    res["front_porch_mV"] = float(np.nanmedian(front - blank) * 1e3)
    noise = np.nanstd(v[(np.round(fa[~lost][:, None] + np.arange(int(1.2 * fs), int(3 * fs)))).astype(int).clip(0, len(v) - 1)]
                      - tip[~lost][:, None])
    res["noise_mV_rms"] = float(noise * 1e3)
    # burst
    amp = np.nanmedian(blank - tip)
    c = coarse_carrier(v, fs, fa)
    z_burst = None
    burst = np.full(len(fa), np.nan); phase = np.full(len(fa), np.nan)
    f = None
    if c and c[1] > max(.04 * amp, noise):
        f, pal, swing = c[0], None, None
        groups = [np.flatnonzero(fld == q) for q in np.unique(fld)]
        # burst position from the median envelope
        a, b = int(4.0 * fs), int(11 * fs)
        ncy = max(1, int(round(fs / f)))
        s = fa[np.linspace(0, len(fa) - 1, min(500, len(fa))).astype(int)]
        s = s[(s + b + 2 * ncy < len(v))]
        idx = np.round(s).astype(int)[:, None] + np.arange(a - ncy, b + ncy)
        car = np.exp(-2j * np.pi * f / fs * np.arange(idx.shape[1]))
        x = (v[idx] - np.nanmedian(blank)) * car
        cs = np.cumsum(np.concatenate([np.zeros((len(x), 1)), x], 1), 1)
        # +- a sample of rounding against the true edge is averaged out by the median over lines
        env = np.median(abs(cs[:, ncy:] - cs[:, :-ncy]) / ncy * 2, 0)
        te = (np.arange(len(env)) + a - ncy + (ncy - 1) / 2) / fs
        m = (te > wid.mean() + .3) & (te < 7.6)                    # its middle; later may be picture
        k = np.flatnonzero(m)[np.argmax(env[m])]
        plate = np.median(env[(te > te[k] - .4) & (te < te[k] + .4)])
        i, j = k, k
        while i > 0 and env[i] > plate / 2: i -= 1
        while j < len(env) - 1 and env[j] > plate / 2: j += 1
        bs = te[i] + (plate / 2 - env[i]) / (env[i + 1] - env[i]) / fs
        be = te[j] - (plate / 2 - env[j]) / (env[j - 1] - env[j]) / fs
        wa, wb = bs + .3, max(be - .3, bs + .3 + 3 / f)
        got = lock_carrier(v, fs, f, fa, HH, groups, wa, wb, std)
        if got:
            f, pal, swing = got
        z = demod(v, fs, f, fa, wa, wb)
        burst = 2e3 * abs(z)
        has = burst > .4 * np.nanpercentile(burst, 80)
        # phase against this line's own sync edge
        phase = np.degrees(np.angle(z * np.exp(2j * np.pi * f / fs * fa)))
        phase[~has] = np.nan
        if got and not pal:
            z_burst = np.where(has, z, np.nan)
        dc = level(slow, bs + .6, max(be - .6, bs + .7), fa)
        res.update(carrier_MHz=f, burst_pp_mV=float(np.nanmedian(burst[has])),
                   burst_start_us=float(bs), burst_end_us=float(be), burst_cycles=float((be - bs) * f),
                   burst_dc_mV=float(np.nanmedian(dc - blank) * 1e3), cycles_per_line=f * HH,
                   burst_phase_locked=bool(got))
        if got:
            res.update(colour=system(std, pal, f)[0],
                       pal=pal, burst_swing_deg=2 * swing / 2 if pal else 0.0)
        nob = [int(n) for n in np.unique(num[~has])]
        res["lines_without_burst"] = ranges(nob)
    else:
        res["colour"] = "no burst"
    # Blanking: the porch right after sync can still be settling, or the burst can start inside it.
    # Prefer the stretch after the burst when it is equally flat on nearly all lines and agrees with
    # the front porch, the burst's own DC or the porch after sync; otherwise it may be a border colour.
    porch = float(np.nanmedian((blank - tip)[has_sync]))
    dcb = float(np.nanmedian((dc - tip)[has_sync])) if "burst_dc_mV" in res else porch
    fr = float(np.nanmedian((front - tip)[has_sync]))
    b0 = max(8.0, res.get("burst_end_us", 7.6) + .4)         # black setup can begin at 9.0 us
    late = level(slow, b0, b0 + .3, fa) - tip
    base, res["blank_from"] = porch, "between sync and burst"
    if "burst_start_us" in res and res["burst_start_us"] < res["sync_us"] + .7:
        base, res["blank_from"] = dcb, "as the burst's average"
    if np.isfinite(late).any():
        x = float(np.nanmedian(late[has_sync]))
        if np.nanmean(abs(late[has_sync] - x) < .05 * amp) > .9 and min(abs(x - fr), abs(x - dcb), abs(x - porch)) < .06 * amp:
            base, res["blank_from"] = x, "after burst"
    each = {"after burst": late, "as the burst's average": dc - tip if "burst_dc_mV" in res else None}
    sync_line = each.get(res["blank_from"])                  # measured on each line, for the table
    if sync_line is None:
        sync_line = blank - tip
    if res["blank_from"] != "between sync and burst":
        tip[lost] = own[lost] - base
        blank = tip + base
        res["porch_offset_mV"] = (porch - base) * 1e3
        amp = base
        res["sync_mV"], res["blank_V"] = base * 1e3, float(np.nanmedian(blank))
        res["blank_wander_mV"] = float(np.ptp(np.nanpercentile(blank, (2, 98))) * 1e3)
    res["front_porch_mV"] = (fr - base) * 1e3
    if "burst_dc_mV" in res:
        res["burst_dc_mV"] = (dcb - base) * 1e3
    # picture content per line
    thr = max(.05 * amp, 4 * noise / np.sqrt(max(1, .1 * fs)))
    res["content_threshold_mV"] = float(thr * 1e3)
    # Blanking can sag a little for some lines after vertical sync. That is not picture, so look for picture
    # from the blanking of the line itself, where it was found to be flat.
    here = blank.copy()
    if res["blank_from"] == "after burst":
        near = np.lib.stride_tricks.sliding_window_view(np.pad(tip + late, 2, "edge"), 5)
        near = np.median(near, 1)
        ok = abs(near - blank) < .1 * amp
        here[ok] = near[ok]
    t1 = max(8.0, res.get("burst_end_us", 7.9) + .35)
    n = int((HH - .25 - t1) * fs)
    run = max(2, int(.3 * fs))
    start = np.full(len(fa), np.nan); stop = start.copy(); peak = start.copy(); low = start.copy()
    cmax, cmin = start.copy(), start.copy()
    touch, dips = np.zeros(len(fa), bool), []
    # A thin spike at the same place on lines that are otherwise empty comes from the chip, not from the picture
    i0 = np.round(fa + t1 * fs).astype(int)
    seen = np.zeros(n); empty = 0
    for q in np.flatnonzero((i0 + n <= len(v)) & np.isfinite(blank)):
        s = abs(fine[i0[q]:i0[q] + n] - here[q]) > 3 * thr      # well above small noise
        if s.sum() < .6 * fs:
            seen += s; empty += 1
    spike = seen > .6 * empty if empty > 20 else np.zeros(n, bool)
    if spike.any():
        k = np.flatnonzero(spike)
        spots = [(g[0], g[-1]) for g in np.split(k, np.flatnonzero(np.diff(k) > .1 * fs) + 1)]
        at = ", ".join(f"{t1 + (g + h) / 2 / fs:.2f}" for g, h in spots)
        spike = np.convolve(spike, np.ones(int(.3 * fs) | 1), "same") > .5
    for q in range(len(fa)):
        i = int(round(fa[q] + t1 * fs))
        if i + n > len(v) or not np.isfinite(blank[q]):
            continue
        s = abs(fine[i:i + n] - here[q]) > thr
        pulse = slow[i:i + n] < blank[q] - .45 * amp          # sync pulses in mid line are not picture
        if pulse.any():
            pulse = np.convolve(pulse, np.ones(int(1.2 * fs) | 1), "same") > .5
            s &= ~pulse
        s &= ~spike
        cs = np.cumsum(np.concatenate([[0], s]))
        hit = np.flatnonzero(cs[run:] - cs[:-run] >= .8 * run)
        if not len(hit):
            continue
        a = hit[0] + np.argmax(s[hit[0]:]); b = hit[-1] + run - 1 - np.argmax(s[hit[-1]:hit[-1] + run][::-1])
        # move both ends to half of the local level, so ringing and slow tails do not count as picture
        dev = abs(fine[i:i + n] - here[q]) * ~pulse * ~spike
        w = int(1.2 * fs)
        up = np.flatnonzero(dev[a:a + w] > dev[a:a + w].max() / 2)[0]
        b0 = max(a, b - w)
        a, b = a + up, b0 + np.flatnonzero(dev[b0:b + 1] > dev[b0:b + 1].max() / 2)[-1]
        if b - a < .5 * fs:                                   # a noise blip, not picture
            continue
        start[q], stop[q] = t1 + (i - fa[q] - t1 * fs + a) / fs, t1 + (i - fa[q] - t1 * fs + b) / fs
        if b >= n - .05 * fs:                                 # up to the end of the search: follow it to the next sync
            e = int(round(fa[q] + HH * fs))
            w = v[i + n - int(.3 * fs):e - int(.04 * fs)] - blank[q]
            half = .5 * abs(np.median(w[:int(.2 * fs)]))
            if np.median(w[-max(3, int(.08 * fs)):]) > half:
                stop[q], touch[q] = HH, True
            elif (w > half).any():
                stop[q] = (i + n - int(.3 * fs) + np.flatnonzero(w > half)[-1] - fa[q]) / fs
        dips += short_dips(v, fs, q, fa[q], start[q] - .5, min(stop[q], HH - .1), blank[q] - .5 * amp,
                           .1 if f is None else .18)          # colour alone can be below for half a cycle, .14 us
        y = slow[i + a:i + b + 1] - blank[q]
        clean = ~pulse[a:b + 1]
        y = y[clean]
        if len(y) > fs:
            y = y[int(.3 * fs):-int(.3 * fs)]
        peak[q] = y.max() * 1e3
        flat = box(y, fs) if len(y) > 3 * fs else y           # 1 us average: undershoot at edges is not black level
        low[q] = flat.min() * 1e3
        c0 = (v[i + a:i + b + 1] - blank[q])[clean]
        cmax[q], cmin[q] = c0.max() * 1e3, c0.min() * 1e3
    # lines that carry data or test pulses, not picture
    kind, items = vbi.scan(v, fs, HH, std, fld, num, fa, blank, fall, width, fine)
    data = np.array([k not in ("", "WSS") for k in kind], bool)
    for z in (start, stop, peak, low, cmax, cmin):
        z[data] = np.nan
    # black setup on blanking lines is a flat step, not picture
    setup = np.zeros(len(fa), bool)
    if std == "525/60":
        with np.errstate(invalid="ignore"):
            setup = ((num < 22) | ((num > 263) & (num < 284))) & (low > 20) & (peak < 80) & (peak - low < 20) & (cmax - cmin < 110)
        step = float(np.median((peak + low)[setup] / 2)) if setup.any() else 0
        for z in (start, stop, peak, low, cmax, cmin):
            z[setup] = np.nan
    res["data"] = items
    res["long_vsync_us"] = float(np.median([f["broad_us"] for f in fields])) if long_v else None
    signal(res, fld, num, lost, kind, items, z_burst, HH * fs, fa)
    if spike.any():
        res["notes"].append(f"thin spike at {at} us also on lines without picture: not counted as picture")
    if setup.any():
        res["notes"].append(f"black setup, {step:.0f} mV, also on blanking lines {ranges(np.unique(num[setup]))}: not counted as picture")
    if res.get("colour", "").startswith("PAL-N carrier"):
        res["notes"].append("subcarrier is PAL-N's, but the burst has the same phase on every line; a PAL burst swings by 90 degrees")
    drawn = np.isfinite(start)
    touch &= drawn
    if drawn.any():
        if touch.sum() > .1 * drawn.sum():
            res["notes"].append(f"no front porch on lines {ranges(np.unique(num[touch]))}: the picture runs straight into sync")
        res["dips"] = same_place([d for d in dips if drawn[d[0]]], num, .1 * drawn.sum())
        for d in res["dips"]:
            res["notes"].append(f"short dip to sync level at {d['at_us']:.2f} us, {d['ns']:.0f} ns long, on lines {d['lines']}: "
                                "much shorter than a sync pulse, so a display should ignore it")
        long = drawn & (stop - start > 5)
        ref = long if long.any() else drawn
        res.update(content_first_us=float(np.nanpercentile(start[ref], 2)),
                   content_start_median_us=float(np.nanmedian(start[ref])),
                   content_last_us=float(np.nanpercentile(stop[ref], 98)),
                   content_stop_median_us=float(np.nanmedian(stop[ref])),
                   luma_max_mV=float(np.nanmax(peak)), luma_min_mV=float(np.nanmin(low)),
                   composite_max_mV=float(np.nanmax(cmax)), composite_min_mV=float(np.nanmin(cmin)))
        res["front_porch_us"] = HH - res["content_last_us"]
    seen = {}
    for q in np.unique(fld):
        key = 2 if fields and use[q]["half"] and not prog else 1
        for x, y in zip(num[fld == q], drawn[fld == q]):
            seen.setdefault((key, int(x)), []).append(bool(y))
    res["drawn"] = {k: dict(always=ranges([n for (g, n), y in seen.items() if g == k and all(y)]),
                            count=sum(all(y) for (g, n), y in seen.items() if g == k),
                            sometimes=ranges([n for (g, n), y in seen.items() if g == k and any(y) and not all(y)]))
                    for k in sorted({g for g, _ in seen})}
    per = []
    for q in np.unique(fld):
        m = fld == q
        half = bool(fields and use[q]["half"] and not prog)
        per.append(dict(field=2 if half else 1, lines=f"{num[m].min()}-{num[m].max()}",
                        drawn=ranges(num[m & drawn]), count=int((m & drawn).sum())))
    res["fields"] = per
    table = dict(field=fld, line=num, fall=fa, kind=kind, sync=np.where(lost, np.nan, wid), sync_mV=np.where(lost, np.nan, sync_line * 1e3), tip=tip, blank=blank, burst=burst, phase=phase,
                 start=start, stop=stop, luma_max=peak, luma_min=low)
    if f and np.isfinite(phase).sum() > 20:
        s = [phase[i + 1] - phase[i] for i in range(len(fa) - 1)
             if fld[i] == fld[i + 1] and num[i + 1] == num[i] + 1]
        s = np.array(s); s = s[np.isfinite(s)]
        if len(s) and not res.get("pal"):
            res["burst_step_deg"] = float(np.degrees(np.angle(np.exp(1j * np.radians(s)).mean())))
    if fields:                                               # for drawing whole frames
        table["frames"] = dict(falls=np.sort(np.r_[fl, fa[lost]]), inverted=res["inverted"], H=H, first=first, prog=prog, fields=use)
    return res, table


def short_dips(v, fs, q, fall, a, b, level, least):
    """Dips below level that are too short for a sync pulse: (line index, position us, length us)"""
    i = int(round(fall + a * fs))
    down, up = crossings(v[i:int(fall + b * fs)], level)
    out = []
    for x in down:
        k = np.searchsorted(up, x, "right")
        if k < len(up) and least <= (up[k] - x) / fs < 1:
            out.append((q, (i + x - fall) / fs, (up[k] - x) / fs))
    return out


def same_place(dips, num, least):
    """Dips that come at the same place on at least this many lines; single ones are noise."""
    out, dips = [], sorted(dips, key=lambda d: d[1])
    cuts = [k for k in range(1, len(dips)) if dips[k][1] - dips[k - 1][1] > .1]
    for a, b in zip([0] + cuts, cuts + [len(dips)]):
        g = dips[a:b]
        if len(g) >= max(1, least) and g[-1][1] - g[0][1] < .3:
            out.append(dict(at_us=float(np.median([d[1] for d in g])), ns=float(np.median([d[2] for d in g]) * 1e3),
                            lines=ranges({int(num[d[0]]) for d in g})))
    return out


def signal(res, fld, num, lost, kind, items, z, HL, fa):
    """Notes on what is unusual, and warnings when the numbers cannot be trusted."""
    notes, warn = [], []
    each = lambda m: ranges(np.unique(num[m]))
    if lost.any():
        notes.append(f"no horizontal sync on lines {each(lost)}: their position is worked out from the other lines")
    m = kind == "pseudo-sync"
    if m.any():
        it = [i for i in items if i["kind"] == "pseudo-sync"]
        notes.append(f"pseudo-sync and AGC pulses (Macrovision type) on lines {each(m)}: "
                     f"{int(np.median([i['count'] for i in it]))} pairs per line, "
                     f"to {np.median([i['level_mV'] for i in it]):+.0f} mV")
    res["inverted"] = []
    if z is not None:
        inv = np.zeros(len(z), bool)
        for q in np.unique(fld):
            g = np.flatnonzero((fld == q) & np.isfinite(z))
            if len(g) < 40:
                continue
            u = z[g] / abs(z[g])
            s = (u * np.exp(-.5j * np.angle((u ** 2).sum()))).real
            s *= np.sign(np.median(s))
            inv[g[s < -.7]] = True
        n, c = np.unique(num[inv], return_counts=True)
        if inv.any():
            res["inverted"] = [int(x) for x in n]
            notes.append(f"burst inverted (colour stripe type) on lines {ranges(n)}")
    lp = res.get("lines_per_field", [])
    if res["long_vsync_us"]:
        ms = sorted({round(x * res["H_us"] / 1e3, 2) for x in lp})
        notes.append(f"vertical sync is one long pulse, {res['long_vsync_us']:.0f} us, without the usual short ones: a VCR sends this when "
                     "paused or winding" + (f". Fields are {ms[0]:.2f}" + (f" to {ms[-1]:.2f}" if ms[-1] > ms[0] else "") + " ms long" if ms else ""))
    elif len(lp) > 1 and np.ptp(lp) > 2:
        warn.append(f"field lengths disagree ({min(lp):.1f} to {max(lp):.1f} lines): sync was not found reliably")
    elif lp and not 230 < np.median(lp) < 340:
        warn.append(f"{np.median(lp):.0f} lines per field is not a TV signal, or sync was not found reliably")
    if len(np.unique(fld)) > 1:
        span = (fa.max() - fa.min()) / HL
        if len(fa) < .85 * span:
            warn.append(f"only {len(fa)} of about {span:.0f} lines could be measured")
    if warn:
        warn.append("do not trust the numbers below")
    res["notes"], res["warnings"] = notes, warn


def checks(r):
    """(name, measured text, nominal text, verdict) against the broadcast standard."""
    S = STD[r["standard"]]
    out = []

    def add(name, val, nom, tol, unit, nd=2):
        if val is None or not np.isfinite(val):
            return
        out.append((name, f"{val:.{nd}f} {unit}", f"{nom:g} +-{tol:g}", "ok" if abs(val - nom) <= tol else
                    ("HIGH" if val > nom else "LOW")))
    add("line period", r["H_us"], *S["H"], "us", 4)
    if "lines_per_field" in r:
        m = float(np.mean(r["lines_per_field"]))
        add("lines per field", m, S["lpf"], .02, "", 2)
        out.append(("interlace", "interlaced" if r["interlaced"] else "NOT interlaced", "interlaced",
                    "ok" if r["interlaced"] else "DIFFERS"))
        out.append(("field rate", f"{r['field_rate_Hz']:.3f} Hz", "50" if S is STD["625/50"] else "59.94", ""))
    add("sync width", r["sync_us"], *S["sync"], "us")
    add("sync level", r["sync_mV"], *S["amp"], "mV", 0)
    if "carrier_MHz" in r:
        pal = r.get("pal")
        if pal is None:
            pal = r["standard"] == "625/50"
        name, C = system(r["standard"], pal, r["carrier_MHz"])
        ppm = (r["carrier_MHz"] / C["f"] - 1) * 1e6
        out.append(("subcarrier", f"{r['carrier_MHz']:.6f} MHz", f"{C['f']:.6f}",
                    f"{ppm:+.0f} ppm" if r["burst_phase_locked"] else "coarse only"))
        if r["burst_phase_locked"]:
            n = C["cpl"]
            c = r["cycles_per_line"]
            out.append(("cycles per line", f"{c:.4f}", f"{n}" if n else "not fixed",
                        "" if not n else "ok" if abs(c - n) < .002 else "DIFFERS"))
        if C["start"]:
            add("burst start", r["burst_start_us"], *C["start"], "us")
        else:
            out.append(("burst start", f"{r['burst_start_us']:.2f} us", "not fixed", ""))
        add("burst length", r["burst_cycles"], *C["cycles"], "cycles", 1)
        add("burst level p-p", r["burst_pp_mV"], *C["amp"], "mV", 0)
    if "content_first_us" in r:
        add("picture starts", r["content_first_us"], S["act_start"], .3, "us")
        add("picture ends", r["content_last_us"], S["act_end"], .3, "us")
        w = r["luma_max_mV"]
        out.append(("brightest luma", f"{w:.0f} mV", f"white {S['white']}",
                    "HIGH" if w > 1.05 * S["white"] else ""))
        out.append(("darkest luma", f"{r['luma_min_mV']:.0f} mV", "0" if r["standard"] == "625/50" else "0, or 54 with setup",
                    "BELOW BLANKING" if r["luma_min_mV"] < -20 else ""))
    if r["noise_mV_rms"] > 0:                    # on the sync tip, 20 MHz wide, the scope's own noise included
        out.append(("noise on sync", f"{r['noise_mV_rms']:.1f} mV rms", "",
                    f"{20 * np.log10(S['white'] / r['noise_mV_rms']):.0f} dB below white"))
    return out
