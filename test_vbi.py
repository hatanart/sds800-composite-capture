"""Decoders and unusual signals, on synthetic video. Run: python test_vbi.py [names]"""
import sys

import numpy as np

import analyse as A
import vbi
from test_analyse import FS, synth


def put(v, x, n, line, bits, T, t0, level):
    """Bits as a band-limited wave, first bit starting at t0."""
    m = np.flatnonzero((n == line) & (x > t0 - 1) & (x < t0 + len(bits) * T + 1))
    z = (x[m][:, None] - (t0 + np.arange(len(bits) + 1) * T)) / (T / 9)
    s = 1 / (1 + np.exp(-z.clip(-50, 50)))
    v[m] += level * ((s[:, :-1] - s[:, 1:]) * np.asarray(bits)).sum(1)


byte = lambda b: [b >> i & 1 for i in range(8)]
odd = lambda c: c | (0 if bin(c).count("1") % 2 else 128)
ham = {d: c for c, d in vbi.HAM.items() if sum(vbi.HAM.get(c ^ 1 << i) == d for i in range(8)) == 8}


def teletext(v, x, n, ln, burst):
    head = [ham[1], ham[0]] + [ham[0], ham[1]] + [ham[0]] * 6
    d = head + [odd(ord(c)) for c in "HELLO WORLD".ljust(31)] + [odd(7)]
    row = [ham[1 | 0], ham[1]] + [odd(ord(c)) for c in "ROW TWO".ljust(40)]          # magazine 1, row 2
    for line, data in ((20, d), (333, row)):
        put(v, x, n, line, sum(map(byte, [0x55, 0x55, 0x27] + data), []), vbi.TTX_T, 10.3, .462)


def wss(v, x, n, ln, burst):
    b = [1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0]        # 16:9 letterbox, film, subtitles, copyright
    v[(n == 23) & (x > 9)] = 0
    put(v, x, n, 23, list(vbi.WSS_HEAD) + sum(([1, 1, 1, 0, 0, 0] if i else [0, 0, 0, 1, 1, 1] for i in b), []),
        .2, 11.0, .5)


def vps(codes):                                            # the first frame is cut, so four are seen
    def f(v, x, n, ln, burst):
        v[(n == 16) & (x > 9)] = 0
        for k in range(5):
            pil = 15 << 11 | 32 - k << 6 | 63 if codes else 28 << 15 | 12 << 11 | 21 << 6
            b = [0, 0, 0x4F] + [0] * 5 + [pil >> 14, pil >> 6 & 255, (pil & 63) << 2 | 1, 0x81, 0]
            if not codes: assert bytes(b).hex() == "00004f00000000003995018100"      # as measured from a generator
            bits = [c for y in b for i in range(8) for c in ((1, 0) if y >> 7 - i & 1 else (0, 1))]
            put(v, x, np.where(ln // 625 == k, n, 0), 16, list(vbi.VPS_HEAD) + bits, .2, 12.5, .5)
    return f


PDC = bytes.fromhex("49 15 15 EA EA EA 5E 15 38 64 A1 C7 C7 8C 15 D0 02 D0 15 15")       # received from a video recorder


def pdc(v, x, n, ln, burst):                               # packet 8/30 format 2; the first frame is not seen
    v[(n == 10) & (x > 9)] = 0
    codes = [[ham[int(c, 16)] for c in s] for s in ("06408FFFB1800", "06408F7FB1800")]           # timer, stop
    for k, d in enumerate([PDC, PDC[:7] + bytes(codes[0]), PDC[:7] + bytes(codes[1]), PDC, b"\x15" + PDC[1:]]):
        d = [ham[0], ham[15], *d] + [odd(32)] * 20         # the last one is format 1, which is not PDC
        d[12] ^= 4                                         # one wrong bit: Hamming has to repair it
        put(v, x, np.where(ln // 625 == k, n, 0), 10, sum(map(byte, [0x55, 0x55, 0x27] + d), []), vbi.TTX_T, 10.3, .462)


def vps_good(want):
    def f(r):
        d = [d for d in r["data"] if d["kind"] == "VPS"]
        return ({(d["line"], d["title"], d["text"]) for d in d} == {(16, "network 601", w + "; mono, no programme type") for w in want}
                and all(not d["errors"] and abs(d["start_us"] - 12.5) < .1 and abs(d["level_mV"] - 500) < 15 for d in d)
                and r["drawn"][1]["always"] == "23-309")
    return f


def captions(v, x, n, ln, burst):
    T = 63.5556 / 32
    v[((n == 21) | (n == 284)) & (x > 9)] = 0
    frames = ln // 525
    for f in np.unique(frames):
        m = (n == 21) & (frames == f)
        s = [(0x14, 0x25), (ord("H"), ord("i"))][f % 2]
        y = x[m]
        v[m] += .175 * (1 - np.cos(2 * np.pi * (y - 10.5) / T)) * ((y > 10.5) & (y < 10.5 + 7 * T))
        for i, b in enumerate([1] + byte(odd(s[0])) + byte(odd(s[1]))):
            v[m] += .35 * b * ((y >= 27.38 + i * T) & (y < 27.38 + (i + 1) * T))


def cgms(v, x, n, ln, burst):                              # 16:9, copy once; checksum worked out by long division
    b = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    r = [1 ^ c for c in b[:6]] + b[6:] + [0] * 6
    for i in range(14):
        if r[i]:
            for k in (0, 5, 6): r[i + k] ^= 1
    v[((n == 20) | (n == 283)) & (x > 9)] = 0
    for line in (20, 283):
        put(v, x, n, line, [1, 0] + b + r[14:], 2.235, 11.2, .49)


def pulses(v, x, n, ln):
    for a in 20.74 + 5.93 * np.arange(6):
        m = (n >= 9) & (n < 19) | (n >= 321) & (n < 331)
        v[m & (x >= a) & (x < a + 1.78)] = -.24
        v[m & (x >= a + 1.78) & (x < a + 4.48)] = .8


def stripes(v, x, n, ln, burst):
    burst[(n >= 21) & (n < 221) & ((n - 21) % 20 < 4)] *= -1


def nosync(first, last):
    def f(v, x, n, ln):
        for a, b in zip(first, last):
            v[(n >= a) & (n <= b) & (x < 6)] = 0
    return f


def novsync(v, x, n, ln):
    v[(ln // 625 == 1) & (n < 6) & (x > 4.7)] = 0          # one vertical sync missing


def setup(v, x, n, ln):
    blanking = ((n >= 10) & (n < 21)) | ((n >= 273) & (n < 284))
    v[blanking & (x >= 9.05) & (x < 62.35)] = .05


def steady(v, x, n, ln, burst):                            # PAL-N carrier, burst without the PAL swing
    on = burst != 0
    burst[on] = .15 * np.cos(2 * np.pi * 3.58205625 * np.arange(len(v))[on] / FS + np.pi)


def border(v, x, n, ln, burst):                            # no colour, no front porch, short dips at a border's edge
    burst[:] = 0
    on = (n >= 23) & (n < 263) & (x >= 11)
    v[on] = .32
    v[on & (x >= 50) & (x < 50.14)] = -.3


def thin(v, x, n, ln, burst):                              # a front porch of only 0.15 us
    v[(n >= 23) & (n < 263) & (x >= 60) & (x < 227.3333333 / 3.579545 - .15)] = .32


def sag(v, x, n, ln, burst):                               # everything but sync 20 mV low after vertical sync
    v[(n >= 7) & (n < 30) & (x > 4.7)] -= .02


def spike(v, x, n, ln, burst):                             # a thin spike on every line, before the picture
    v[(n >= 10) & (x >= 10) & (x < 10.15)] += .45


def items(r, kind):
    return {(d["line"], d["title"], d["text"]) for d in r["data"] if d["kind"] == kind}


def note(r, s):
    return any(s in x for x in r["notes"])


CASES = {
    "setup": ("ntsc-i", setup, None, lambda r: r["drawn"][1]["always"] == "21-260" and r["drawn"][2]["always"] == "284-523"
              and abs(r["content_first_us"] - 9.4) < .06 and note(r, "blanking lines 10-20, 273-283")),
    "steady burst": ("pal-n-i", None, steady, lambda r: r["colour"].startswith("PAL-N carrier") and note(r, "same phase")),
    "cut sync": ("ntsc-i", None, None, lambda r: all(abs(n - 262.5) < .01 for n in r["lines_per_field"])
                 and r["drawn"][1]["always"] == "21-260" and r["drawn"][2]["always"] == "284-523"),
    "teletext": ("pal-i", None, teletext, lambda r: items(r, "teletext") == {
        (20, "page 110, subcode 0000, header", "HELLO WORLD" + " " * 20 + "[07]"),
        (333, "magazine 1, row 2", "ROW TWO".ljust(40))} and r["drawn"][1]["always"] == "23-309"),
    "wss": ("pal-i", None, wss, lambda r: {t for _, _, t in items(r, "WSS")} == {
        "16:9 letterbox, centre; film mode, teletext subtitles, copyright asserted, subtitles inside the picture"}),
    "vps": ("pal-i", None, vps(False), vps_good(["programme of 28.12. at 21:00"])),
    "pdc": ("pal-i", None, pdc, lambda r: items(r, "PDC") == {
        (10, "network 2601", s + "; mono, no programme type")
        for s in ("timer: use the clock", "stop recording", "programme of 28.12. at 21:00")}),
    "vps codes": ("pal-i", None, vps(True), vps_good(vbi.LABEL_CODES.values())),
    "captions": ("ntsc-i", None, captions, lambda r: {(l, t) for l, _, t in items(r, "closed captions")} == {
        (21, "[14 25 RU2]"), (21, "Hi")}),
    "cgms": ("ntsc-i", None, cgms, lambda r: items(r, "CGMS-A") == {
        (l, "C0-C13 10000010000000", "16:9, normal, copy once") for l in (20, 283)}),
    "agc pulses": ("pal-i", pulses, None, lambda r: note(r, "on lines 9-18, 321-330: 6 pairs") and r["luma_max_mV"] < 690),
    "stripes": ("ntsc-i", None, stripes, lambda r: r["inverted"][:5] == [21, 22, 23, 24, 41] and len(r["inverted"]) == 40),
    "no sync pal": ("pal-i", nosync((23, 336), (310, 622)), None, lambda r: note(r, "no horizontal sync on lines 23-310, 336-622")),
    "no sync ntsc": ("ntsc-i", nosync((21, 284), (260, 523)), None, lambda r: note(r, "no horizontal sync on lines 21-260, 284-523")),
    "border": ("nes-ntsc", None, border, lambda r: note(r, "no front porch on lines 23-262") and r["front_porch_us"] == 0
               and len(r["dips"]) == 1 and abs(r["dips"][0]["at_us"] - 50) < .05 and abs(r["dips"][0]["ns"] - 140) < 25
               and r["dips"][0]["lines"] == "23-262"),
    "thin porch": ("nes-ntsc", None, thin, lambda r: not note(r, "front porch") and abs(r["front_porch_us"] - .15) < .05
                   and not r["dips"]),
    "sag": ("nes-ntsc", None, sag, lambda r: r["drawn"][1]["always"] == "22-261"),
    "spike": ("nes-ntsc", None, spike, lambda r: note(r, "thin spike at 10.0") and r["drawn"][1]["always"] == "22-261"),
    "rough carrier": ("pal-i", None, None, lambda r: r["colour"] == "PAL" and abs(r["burst_swing_deg"] - 90) < 1),
    "damaged": ("pal-i", novsync, None, lambda r: any("field lengths disagree" in w for w in r["warnings"])),
}


def check(name):
    kind, pre, post, good = CASES[name]
    v, P, _ = synth(kind, pre=pre, post=post)
    if name == "cut sync":                                 # begin inside a vertical sync
        v = v[int((525 * P["H"] - 3333 + 3 * P["H"] + 70) * FS):]
    coarse = A.coarse_carrier
    if name == "rough carrier":                            # as from a VHS tape: the first estimate is 21 kHz off
        A.coarse_carrier = lambda *x: (P["f"] - .0208, coarse(*x)[1])
    try:
        r, _ = A.analyse(v, 1e-6 / FS)
    finally:
        A.coarse_carrier = coarse
    bad = [] if good(r) else [f"notes {r['notes']} warnings {r['warnings']} data {r['data'][:3]} drawn {r['drawn']}"]
    if name not in ("damaged", "border", "thin porch"):
        if r["warnings"]: bad.append(f"warnings {r['warnings']}")
        for k, want, tol in (("H_us", P["H"], .0005), ("carrier_MHz", P["f"], 5e-6), ("sync_mV", 300, 5),
                             ("content_first_us", P["a"][0], .1), ("content_last_us", P["a"][1], .1)):
            if abs(r[k] - want) > tol: bad.append(f"{k} {r[k]} want {want}")
    print(name, "FAIL: " + "; ".join(bad)[:900] if bad else "ok")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if all([check(k) for k in sys.argv[1:] or CASES]) else 1)
