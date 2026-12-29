"""One frame of composite video as a picture, quickly. Any stretch a little longer than a frame will do: every line
is then in it at least once, and lines are put in place by the sync pulses. No trigger is needed."""
import numpy as np

CARRIERS = (4.43361875, 3.579545, 3.575611, 3.58205625)     # PAL, NTSC, PAL-M, PAL-N
X0, WIDE = -1.2, 64.0       # us shown per line, 0 = sync edge
TOP = 4                     # lines shown before vertical sync


def smooth(x, n):
    """Running mean of n samples along the last axis, same length, centred (n odd)."""
    c = np.cumsum(np.concatenate([np.zeros(x.shape[:-1] + (1,), x.dtype), x], -1), -1)
    out = np.zeros_like(x)
    h = n // 2
    out[..., h:x.shape[-1] - h] = (c[..., n:] - c[..., :-n]) / n
    return out


def pulses(v, fs):
    """Falling edges (samples, with fraction) and widths (us) of the sync pulses, and the tip and blanking level."""
    s = smooth(v, int(.23 * fs) | 1)[3:-3]
    tip = np.percentile(s[::7], 2)
    top = np.percentile(s[::7], 99)
    def edges(thr):
        low = s < thr
        e = np.flatnonzero(low[1:] != low[:-1])
        if len(e) and low[0]: e = e[1:]
        e = e[:len(e) // 2 * 2].reshape(-1, 2)
        wide = (e[:, 1] - e[:, 0]) / fs
        return e, wide, (wide > 3.3) & (wide < 6.5)
    def regular(q):                                          # how many pulses come one line after the last
        e, _, line = edges(tip + q * (top - tip))
        d = np.diff(e[line, 0]) / fs
        return int(((d > 62) & (d < 66)).sum())
    many = {q: regular(q) for q in (.05, .1, .16, .25)}      # bright pictures need a low threshold, noisy ones a high one
    best = max(many, key=many.get)
    if many[best] < 50:
        raise ValueError("no sync pulses found")
    e, wide, line = edges(tip + best * (top - tip))
    at = lambda a, b: np.median(s[(e[line][:-1, 0, None] + np.arange(int(a * fs), int(b * fs))).clip(0, len(s) - 1)])
    tip, blank = at(1.2, 3), min(at(-.95, -.4), at(8.4, 9.2))        # before sync, or after the burst if the picture is there
    if blank - tip < .02:
        raise ValueError("no sync pulses found")
    thr = (tip + blank) / 2
    e, wide, line = edges(thr)
    if line.sum() < 50:
        raise ValueError("no sync pulses found")
    f = e[:, 0]
    frac = (s[f] - thr) / (s[f] - s[f + 1])
    return f + frac + 3, wide, line, float(tip), float(blank)


def walk(fn, s, end, H):
    """Line starts from s to the end of the record, each from the sync pulse before it, as a TV follows a tape."""
    at = [s]
    for x in fn[np.searchsorted(fn, s + .1 * H):]:
        gap = x - at[-1]
        if gap < .8 * H:                                     # too early: noise, or a pulse in mid line
            continue
        at += [at[-1] + H * (j + 1) for j in range(max(1, round(gap / H)) - 1)]          # lines without a pulse
        at.append(x)
    while at[-1] + H < end:
        at.append(at[-1] + H)
    return np.array(at)


def loose(lf, first, H, fs):
    """Do the lines wander, as from a tape? Looked at field by field, us from first to last."""
    for a, b in zip([-np.inf, *first], [*first, np.inf]):
        q = lf[(lf > a + 12 * H) & (lf < b - 4 * H)]
        if len(q) < 60: continue
        n = np.cumsum(np.r_[0, np.round(np.diff(q) / H)])
        r = q - np.polyval(np.polyfit(n, q, 1), n)
        if np.ptp(np.percentile(r, [2, 98])) > 1.0 * fs: return True
    return False


def frame(v, fs, colour=True):
    """v: volts, fs: samples per us. Returns (rows x columns x 3 picture, dict of what was found)."""
    v = np.asarray(v, np.float32)
    fall, wide, line, tip, blank = pulses(v, fs)
    d = np.diff(fall[line]) / fs
    ok = d[(d > 60) & (d < 68)]
    if len(ok) < 50:
        raise ValueError("no steady line rate")
    H = float(np.median(ok)) * fs                            # samples
    broad = np.flatnonzero(wide > 15)
    if not len(broad):
        raise ValueError("no vertical sync")
    groups = np.split(fall[broad], np.flatnonzero(np.diff(fall[broad]) > 20 * H) + 1)
    span = max(g[-1] - g[0] for g in groups)                 # first to last broad pulse of a whole vertical sync
    first = np.array([g[-1] - span if g[0] < 12 * H else g[0] for g in groups])     # the record may begin inside one
    lf = fall[line]
    half = []
    for p in first:                                          # does the field start at a line start or half way
        q = lf[np.argsort(abs(lf - p))[:15]]
        z = np.exp(2j * np.pi * (p - q) / H).mean()
        half.append(z.real < 0)
    if len(first) > 1:
        m = np.diff(first) / H
        fields = float(np.median(m[(m > 200) & (m < 350)])) if ((m > 200) & (m < 350)).any() else 0
    else:
        fields = 0
    if not fields: fields = 312.5 if H / fs > 63.8 else 262.5
    tape = loose(lf, first, H, fs)
    long = tape and np.median(wide[broad]) > 100             # a recorder's own vertical sync while it winds or stands still
    inter = len(set(half)) > 1 and not long
    n = int(np.ceil(fields - .1))
    pos = []                                                 # where each line of the picture starts, in samples
    snap = np.sort(fall[line | (wide > 1.5)])
    for par in ((False, True) if inter else (half[0],)):
        s0 = [p + (.5 * H if h and not long else 0) for p, h in zip(first, half) if h == par or long]
        turn = (2 if inter else 1) * fields * H
        if tape:
            p = np.full(n, np.nan)
            for s in sorted(s0, key=lambda p: abs(p - len(v) / 3)):
                on, back = walk(lf, s, len(v), H), -walk(-lf[::-1], -s, 0, H)
                c, m = np.r_[back[:0:-1], on], np.arange(1 - len(back), len(on))       # m: lines from this field's start
                for t in (0, 1, -1):                         # and the same lines one round later or earlier
                    k = m - t * int(round(turn / H)) + TOP
                    use = (k >= 0) & (k < n) & (c + X0 * fs > 1) & (c + (X0 + WIDE) * fs < len(v) - 2)
                    k, z = k[use], c[use]; new = np.isnan(p[k]); p[k[new]] = z[new]
            pos.append(p)
            continue
        s0 = sorted({p + m * turn for p in s0 for m in (-2, -1, 0, 1, 2)}, key=lambda p: abs(p - len(v) / 3))
        k = np.arange(-TOP, n - TOP)
        p = np.full(n, np.nan)
        for s in s0:
            c = s + k * H
            use = np.isnan(p) & (c + X0 * fs > 1) & (c + (X0 + WIDE) * fs < len(v) - 2)
            p[use] = c[use]
        j = np.searchsorted(snap, p).clip(1, len(snap) - 1)
        near = np.where(abs(snap[j - 1] - p) < abs(snap[j] - p), snap[j - 1], snap[j])
        pos.append(np.where(abs(near - p) < 2.0 * fs, near, p))
    pos = np.stack(pos, 1).ravel()                           # weave the two fields
    have = np.isfinite(pos)
    start = np.where(have, pos, 2)
    left = np.floor(start + X0 * fs)
    ii = (left.astype(int)[:, None] + np.arange(int(WIDE * fs))).clip(0, len(v) - 1)
    x = v[ii]
    us = lambda a: int((a - X0) * fs)
    info = dict(H=H / fs, lines=fields, interlaced=inter, sync=(blank - tip) * 1e3, pal=None, carrier=None, burst=None, tape=tape, long=long, missing=int((~have).sum()))
    Y, U, V = x - blank, 0, 0
    if colour:
        b0, b1 = us(5.9), us(7.4)
        step = 2 if inter else 1
        parts = []                                           # runs of consecutive lines in one field
        for q in range(step):
            r = np.arange(q, len(start), step)
            r = r[have[r]]
            parts += [z for z in np.split(r, np.flatnonzero(abs(np.diff(start[r]) - H) > .1 * H) + 1) if len(z) > 8]
        c0 = x[:, b0:b1] - x[:, b0:b1].mean(1, keepdims=True)
        def burst(f):
            """Size of the burst, and how well it fits: turning +-90 degrees from line to line (PAL) or not at all."""
            th = (c0 * np.exp(-2j * np.pi * ((f / fs * ii[:, b0:b1]) % 1))).mean(1)
            t = [(z := th[r] / np.maximum(abs(th[r]), 1e-9))[1:] * z[:-1].conj() for r in parts]
            many = max(1, sum(map(len, t)))
            swing = sum(abs((z.imag * np.where(np.arange(len(z)) % 2, -1, 1)).sum()) for z in t) / many
            return float(np.median(abs(th))), float(swing), float(sum(z.real.sum() for z in t)) / many
        found = [burst(f) for f in CARRIERS]
        size = [z[0] for z in found]
        near = [q for q in range(len(CARRIERS)) if size[q] > .8 * max(size)]
        best = max(near, key=lambda q: max(found[q][1:]))
        f, pal = CARRIERS[best], found[best][1] > max(.4, found[best][2])
        if 2 * max(size) > max(.012, .04 * (blank - tip)):
            w = np.exp(-2j * np.pi * ((f / fs * ii) % 1)).astype(np.complex64)
            m = int(round(2 * fs / f)) | 1                   # about two periods
            base = smooth(x, m)
            C = 2 * smooth((x - base) * w, m)
            Y = x - (C * w.conj()).real - blank
            th = C[:, b0 + 3:b1 - 3].mean(1)
            good = have & (abs(th) > .5 * np.median(abs(th)))
            u = np.where(good, th / np.maximum(abs(th), 1e-9), 0)
            sw, ref = np.ones(len(u)), -u
            if pal:                                          # which lines carry V upside down, run by run
                for part in parts:
                    t = u[part[1:]] * u[part[:-1]].conj()
                    way = np.where(np.arange(len(part)) % 2 == 0, 1, -1)
                    sw[part] = way * (1 if (t.imag * way[:-1]).sum() > 0 else -1)
                ref = u * np.exp(-.75j * np.pi * sw)
            c = C * ref.conj()[:, None]                      # U + jV
            U, V = np.where(good[:, None], c.real, 0), np.where(good[:, None], c.imag * sw[:, None], 0)
            info.update(carrier=f, pal=pal, burst=2e3 * float(np.median(abs(th))))
    lo, hi = -(blank - tip), .72                             # as the page: sync black, blanking dark grey
    y = (Y - lo) / (hi - lo)
    R, B = y + V / (.877 * (hi - lo)), y + U / (.493 * (hi - lo))
    G = y - (.299 / .587 / .877 * V + .114 / .587 / .493 * U) / (hi - lo)
    a = np.empty(y.shape + (3,), np.float32)
    a[..., 0], a[..., 1], a[..., 2] = R, G, B
    q = (start + X0 * fs - left).astype(np.float32)[:, None, None]           # the part of a sample left over
    a[:, :-1] += q * (a[:, 1:] - a[:, :-1])
    a[~have] = .15
    return (a.clip(0, 1) * 255).astype(np.uint8), info


def words(i):
    """The numbers in one line of text."""
    out = [f"{'625' if i['lines'] > 290 else '525'}-line timing", f"{i['lines']:.1f} lines per field", "interlaced" if i["interlaced"] else "not interlaced", *(["tape winding or paused" if i["long"] else "lines wander, as from a tape"] if i["tape"] else []),
           f"line {i['H']:.3f} us", f"sync {i['sync']:.0f} mV"]
    out.append(f"{'PAL' if i['pal'] else 'NTSC'}-type colour, {i['carrier']:.2f} MHz, burst {i['burst']:.0f} mV" if i["carrier"] else "no colour burst")
    return " · ".join(out)
