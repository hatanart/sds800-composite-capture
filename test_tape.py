"""Signals from a video recorder, whose lines do not stay on an even grid. Run: python test_tape.py [play] [wind] [steady]"""
import sys

import numpy as np

import analyse as A
import page

FS, F, H = 25.0, 4.43361875, 64.0                        # samples per us, MHz, us
HUE, LEVEL = 103.5, .2


def tape(kind, seed=1):
    """play: normal PAL, the lines wander by some us and jump back where the heads switch.
    wind: 327.5 lines per field, one long vertical pulse at any place in a line, lines jump where the heads cross tracks.
    steady: a computer with the same long pulse, 312 even lines. Not a recorder."""
    rng = np.random.default_rng(seed)
    n = int(130e3 * FS); t = np.arange(n) / FS
    v = np.zeros(n, np.float64)
    starts, pulses = [], []
    if kind == "play":
        for q in range(8):
            v0 = 500 + q * 312.5 * H                      # vertical sync, on a line start in every other field
            for k in range(15):                           # equalising, broad, equalising: half lines
                pulses.append((v0 + (k - 5) * H / 2, 27.3 if 5 <= k < 10 else 2.35))
            for k in range(int(round(312.5 - 7.5))):
                x = k / 305
                starts.append(v0 + (5 + (.5 if q % 2 else 0) + k) * H + 6 * np.sin(np.pi * x) ** 2 * (1 + .3 * np.sin(q)))
    else:
        for q in range(7):
            v0 = 500 + q * (20960 if kind == "wind" else 312 * H)
            pulses.append((v0, 193.6))
            at, k = v0 + (193.6 + 23 if kind == "wind" else 4 * H), 0
            while at < v0 + (20960 - 40 if kind == "wind" else 311.5 * H):
                starts.append(at)
                k += 1
                at += H + (rng.uniform(-3, 3) if k % 32 == 0 and kind == "wind" else 0)
    starts = np.array([s for s in starts if s < 130e3 - 70])
    line = np.searchsorted(starts, t, "right") - 1
    x = np.where(line >= 0, t - starts[line.clip(0)], 99)
    v += ((x > 10.5) & (x < 62)) * .25
    v += ((x > 30) & (x < 31)) * .3                       # an upright bar
    v[x < 4.7] = -.3
    for a, w in pulses:
        v[(t >= a - 3) & (t < a + w + 3)] = 0
    for a, w in pulses:
        v[(t >= a) & (t < a + w)] = -.3
    k = np.hanning(int(.25 * FS) | 1); v = np.convolve(v, k / k.sum(), "same")
    s = np.where(line % 2, 1, -1); quiet = v > -.05
    c = 2 * np.pi * F * t                                 # the recorder makes a steady carrier of its own
    v += .15 * np.cos(c + s * np.pi * .75) * ((x >= 5.6) & (x < 5.6 + 10 / F)) * quiet
    v += LEVEL * np.cos(c + s * np.radians(HUE)) * ((x > 40) & (x < 55))
    return (v + .26 + rng.normal(0, .004, n)).astype("f4")


def check(kind):
    v = tape(kind)
    r, t = A.analyse(v, 1e-6 / FS)
    bad = []
    def near(name, got, want, tol):
        if got is None or not np.all(abs(np.asarray(got) - want) <= tol): bad.append(f"{name} {got}, want {want}")
    near("line period", r["H_us"], H, .02)
    near("carrier", r.get("carrier_MHz"), F, 2e-5)
    near("lines per field", r["lines_per_field"], dict(play=312.5, wind=327.5, steady=312)[kind], .15)
    if r["interlaced"] is not (kind == "play") or r.get("colour") != "PAL": bad.append(f"{r['interlaced']} {r.get('colour')}")
    if r["warnings"]: bad.append(f"warnings {r['warnings']}")
    if any("one long pulse, 194 us" in n for n in r["notes"]) != (kind == "wind"): bad.append(f"notes {r['notes']}")
    d = page.decode(v, FS, r, t, t["frames"])
    x, rows = d["x"], (d["k"] > 12) & (d["k"] < 300)
    Y, C = d["Y"][rows], (d["U"] + 1j * d["V"])[rows]
    w = (x > 28) & (x < 33)
    m = (Y[:, w] > .4); at = (m * x[w]).sum(1) / np.maximum(m.sum(1), 1)
    near("upright bar, share of lines in place", float(np.mean(abs(at - 30.5) < .1)), 1, .02)
    z = C[:, (x > 42) & (x < 53)].mean(1)
    off = (np.degrees(np.angle(z)) - HUE + 180) % 360 - 180
    near("colour, share of lines right", float(np.mean((abs(off) < 5) & (abs(abs(z) - LEVEL) < .02))), 1, .05)
    print(kind, "FAIL: " + "; ".join(bad)[:900] if bad else "ok")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if all([check(k) for k in sys.argv[1:] or ("play", "wind", "steady")]) else 1)
