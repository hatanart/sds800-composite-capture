"""The colour decoder and its comb filter, on synthetic video. Run: python test_page.py [kinds]"""
import sys

import numpy as np

import analyse as A
import page
from test_analyse import FS, synth

HUE, LEVEL, STRIPES = 103.5, .2, .15           # a red block; 3 MHz stripes, volts peak
KINDS = {"pal-i": 2, "ntsc-i": 1, "nes-ntsc": 1, "pal-60-i": 2, "pal-menu-p": 1}      # lines between the ones compared


def check(kind):
    clean = synth(kind, noise=0)[1]
    H, f, F = clean["H"], clean["f"], clean["first"]

    def scene(v, x, n, ln, burst):
        rows = np.zeros(len(v), int)                                   # line of the field's picture
        for q in F: rows += (n >= q) * (n < q + clean["count"]) * (n - q + 1)
        s = np.where(ln % 2, 1, -1) if clean["pal"] else 1
        t = x + ln * H
        block = (rows > 60) & (rows <= 100) & (x > 18) & (x < 34)
        v += block * LEVEL * np.cos(2 * np.pi * f * (t - 3333.0) + s * np.radians(HUE))
        v += ((rows > 40) & (rows <= 140) & (x > 42) & (x < 54)) * STRIPES * np.cos(2 * np.pi * 3.0 * x)

    v, _, _ = synth(kind, noise=.004, post=scene)
    r, t = A.analyse(v, 1e-6 / FS)
    noise = [c for c in A.checks(r) if c[0] == "noise on sync"]
    if len(noise) != 1 or abs(float(noise[0][1].split()[0]) - 4) > .3:
        print(kind, f"FAIL: noise {noise}, want 4 mV")
        return False
    d = page.decode(v, FS, r, t, t["frames"])
    x, bad = d["x"], []
    if not d["comb"] or d["comb"][0] != KINDS[kind]:
        print(kind, f"FAIL: compares {d['comb']}")
        return False
    Y2, U2, V2 = d["combed"]
    c1, c2 = (d["U"] + 1j * d["V"]) * 1e3, (U2 + 1j * V2) * 1e3
    col, fine = (x > 20) & (x < 32), (x > 44) & (x < 52)
    for q in F:
        at = lambda k: np.flatnonzero(d["num"] == q + k - 1)[0]
        mv = lambda c, k, w: float(np.median(abs(c[at(k), w])))
        for name, c in (("simple", c1), ("comb", c2)):
            for k in (61, 62, 80, 99, 100):                            # the block, up to its edges
                z = c[at(k), col].mean()
                off = (np.degrees(np.angle(z)) - HUE + 180) % 360 - 180
                if abs(abs(z) - LEVEL * 1e3) > 12 or abs(off) > 2:
                    bad.append(f"{name} line {k}: colour {abs(z):.0f} mV, {off:+.1f} degrees")
            for k in (58, 59, 60, 101, 102, 103):                      # nothing outside them
                if mv(c, k, col) > 12: bad.append(f"{name} line {k}: {mv(c, k, col):.0f} mV of colour across the edge")
        if mv(c1, 90, fine) < 60: bad.append("simple decoder: no false colour from the stripes")
        left = float(np.sqrt(np.mean(abs(c2[at(90), fine]) ** 2) / np.mean(abs(c1[at(90), fine]) ** 2)))
        if d["comb"][2]:                                               # delay line: one component of two
            if abs(Y2 - d["Y"]).max() > 1e-6: bad.append("delay line: brightness changed")
            if not .6 < left < .8: bad.append(f"delay line: {left:.2f} of the false colour left, want 0.71")
            continue
        if mv(c2, 90, fine) > 10: bad.append(f"comb: {mv(c2, 90, fine):.0f} mV of false colour left")
        size = lambda y: float(np.std(y[at(90), fine]) * 2 ** .5)
        if abs(size(Y2) - STRIPES) > .015 or size(d["Y"]) > .8 * STRIPES:
            bad.append(f"stripes {size(d['Y']):.3f} V, combed {size(Y2):.3f} V")
    print(kind, "FAIL: " + "; ".join(bad)[:900] if bad else "ok")
    return not bad


def steps():
    """Which lines can be compared: none when every line carries the colour in the same phase;
    PAL then averages neighbouring lines."""
    got = [page.comb_step(*a) for a in ((283.7516, True), (227.5, False), (227 + 1 / 3, False), (284.0, True), (228.0, False))]
    ok = [g and g[0] for g in got] == [2, 1, 1, 1, None] and [g and g[2] for g in got] == [False] * 3 + [True, None] and abs(got[2][1] - 1) < .02 and abs(got[1][1] - .5) < .01
    print("steps", "ok" if ok else f"FAIL: {got}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if all([steps()] + [check(k) for k in sys.argv[1:] or KINDS]) else 1)
