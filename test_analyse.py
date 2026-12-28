"""Synthetic signals with known answers. Run: .venv/bin/python test_analyse.py"""
import sys
import numpy as np
import analyse as A

FS = 50.0


def synth(kind, noise=.003, seed=1, pre=None, post=None):
    """pre, post: functions (v, x, n, ln) that change the signal before and after band limiting.
    kind: pal-i, ntsc-i, nes-ntsc (262 lines, 227 1/3 cycles), pal-p (312 lines),
    pal-menu-p (as pal-p, 283.5 cycles: a VCR's menu)"""
    P = dict(H=64.0, f=4.43361875, n=625, sy=4.7, bs=5.6, bc=10, ba=.15, a=(10.5, 62.5), pal=True, first=(23, 336), count=287)
    if kind in ("pal-p", "pal-menu-p"): P.update(n=312, first=(40,), count=240)
    if kind == "pal-menu-p": P.update(H=283.5 / P["f"])
    if kind == "ntsc-i": P.update(H=63.5556, f=3.579545, n=525, bs=5.3, bc=9, ba=.143, a=(9.4, 62.0), pal=False, first=(21, 284), count=240)
    if kind == "nes-ntsc": P.update(H=227.3333333 / 3.579545, f=3.579545, n=262, bs=5.0, bc=10, ba=.2, a=(12.0, 60.0), pal=False, first=(22,), count=240)
    if kind == "pal-n-i": P.update(f=3.58205625, bc=9)
    if kind == "pal-60-i": P.update(H=63.5556, n=525, a=(9.4, 62.0), first=(21, 284), count=240)
    if kind == "pal-m-i": P.update(H=227.25 / 3.575611, f=3.575611, n=525, bs=5.8, bc=9, ba=.143, a=(9.4, 62.0), first=(21, 284), count=240)
    if kind == "ntsc-443-i": P.update(H=63.5556, f=4.43361875, n=525, bs=5.3, ba=.143, a=(9.4, 62.0), pal=False, first=(21, 284), count=240)
    P["name"] = {"nes-ntsc": "NTSC", "pal-p": "PAL", "pal-menu-p": "PAL"}.get(kind, kind[:-2].upper().replace("443", "4.43"))
    old = P["H"] > 63.8                              # 625-line type sync
    H, inter = P["H"], kind.endswith("-i")
    N = int(170e3 * FS); t = np.arange(N) / FS
    t0 = 3333.0                                      # record starts somewhere in a frame
    ln = np.floor((t + t0) / H).astype(int); x = t + t0 - ln * H
    n = ln % P["n"] + 1                              # line number in the frame
    v = np.zeros(N); half = (x >= H / 2)
    hl = 2 * (n - 1) + half                          # half line index, 0 = start of line 1
    xh = x - half * H / 2
    if inter:
        vs = 0 if old else 6; F = P["n"]; e = 5 if old else 6
        r = np.minimum((hl - vs) % F, 10 ** 6)       # half lines since the V start of this field
        br, eq = r < e, ((r >= e) & (r < 2 * e)) | (r >= F - e)
        low = np.where(br, xh < H / 2 - 4.7, np.where(eq, xh < 2.35, x < P["sy"]))
        blankl = br | eq
    else:
        v0 = 0 if old else 3
        br = (n - 1 >= v0) & (n - 1 < v0 + 3)
        low = np.where(br, x < H - 4.7, x < P["sy"]); blankl = br
    v[low] = -.3
    b = (x >= P["bs"]) & (x < P["bs"] + P["bc"] / P["f"]) & ~blankl
    sw = np.where(ln % 2, 1, -1) * np.pi * .75 if P["pal"] else np.pi
    burst = b * P["ba"] * np.cos(2 * np.pi * P["f"] * t + sw)      # added after the band limiting
    act = np.zeros(N, bool)
    for q in P["first"]:
        act |= (n >= q) & (n < q + P["count"])
    act &= (x >= P["a"][0]) & (x < P["a"][1])
    v += act * (.2 + .45 * (x > 40))
    if pre: pre(v, x, n, ln)
    k = np.hanning(int(.25 * FS) | 1); v = np.convolve(v, k / k.sum(), "same")
    if post: post(v, x, n, ln, burst)
    v += burst + .26 + np.random.default_rng(seed).normal(0, noise, N) + .01 * np.sin(2 * np.pi * 50e-6 * t)
    return v.astype("f4"), P, inter


def check(kind):
    v, P, inter = synth(kind)
    r, _ = A.analyse(v, 1e-6 / FS)
    bad = []
    def near(k, want, tol):
        if not (k in r and abs(r[k] - want) <= tol): bad.append(f"{k} {r.get(k)} want {want}")
    near("H_us", P["H"], .0005); near("sync_us", P["sy"], .03); near("sync_mV", 300, 4)
    near("carrier_MHz", P["f"], 5e-6); near("burst_start_us", P["bs"], .04); near("burst_cycles", P["bc"], .3)
    near("burst_pp_mV", 2e3 * P["ba"], 8); near("content_first_us", P["a"][0], .06); near("content_last_us", P["a"][1], .06)
    near("luma_max_mV", 650, 25)
    if r.get("colour") != P["name"]: bad.append(f"colour {r.get('colour')} want {P['name']}")
    if r.get("pal") is not P["pal"]: bad.append(f"pal {r.get('pal')}")
    if P["pal"]: near("burst_swing_deg", 90, 1)
    if r.get("interlaced") is not inter: bad.append(f"interlaced {r.get('interlaced')}")
    want = P["n"] / 2 if inter else P["n"]
    if any(abs(x - want) > .01 for x in r["lines_per_field"]): bad.append(f"lines {r['lines_per_field']}")
    if kind == "nes-ntsc": near("burst_step_deg", 120, 1)
    got = {f["field"]: f["drawn"] for f in r["fields"][1:-1]}
    for i, q in enumerate(P["first"]):
        w = f"{q}-{q + P['count'] - 1}"
        if got.get(i + 1) != w: bad.append(f"field {i + 1} drawn {got.get(i + 1)} want {w}")
    print(kind, "FAIL: " + "; ".join(bad) if bad else "ok")
    return not bad


if __name__ == "__main__":
    kinds = sys.argv[1:] or ["pal-i", "ntsc-i", "nes-ntsc", "pal-p", "pal-n-i", "pal-m-i", "pal-60-i", "ntsc-443-i"]
    sys.exit(0 if all([check(k) for k in kinds]) else 1)
