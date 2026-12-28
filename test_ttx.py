"""Teletext display. Run: python test_ttx.py"""
import sys
import unicodedata

import ttx
import vbi


def main():
    bad = []
    def want(what, got, exp):
        if got != exp: bad.append(f"{what}: {got!r} want {exp!r}")
    for n in range(1, 64):                                 # names list the lit blocks, 1 = top left .. 6 = bottom right
        if n in (21, 42, 63): continue
        want(f"sextant {n}", unicodedata.name(ttx.sextant(n)), "BLOCK SEXTANT-" + "".join(str(i + 1) for i in range(6) if n >> i & 1))
    want("half blocks", [unicodedata.name(ttx.sextant(n)) for n in (21, 42, 63)], ["LEFT HALF BLOCK", "RIGHT HALF BLOCK", "FULL BLOCK"])
    want("separated", (ord(ttx.sextant(1, True)), ord(ttx.sextant(63, True))), (0x1CE51, 0x1CE8F))
    r = ttx.cells([0x01, 65, 0x1D, 0x07, 66])              # colour from the next place, new background at once
    want("colours", [(c["ch"], c["fg"], c["bg"]) for c in r], [(" ", 7, 0), ("A", 1, 0), (" ", 1, 1), (" ", 1, 1), ("B", 7, 1)])
    r = ttx.cells([0x12, 0x21, 0x7F, 65, 0x1A, 0x7F])
    want("blocks", [c["block"] for c in r], [None, (1, False), (63, False), None, None, (63, True)])
    want("capitals in graphics", r[3]["ch"], "A")
    r = ttx.cells([0x11, 0x7F, 0x1E, 0x12, 0x7F, 0x1F, 0x13])
    want("hold", [c["block"] and c["block"][0] for c in r], [None, 63, 63, 63, 63, 63, None])
    want("parity", ttx.cells([None])[0]["ch"], "\uFFFD")
    want("languages", [(len(s), n) for n, s in ttx.LANGUAGE if len(s) != 13], [])
    want("G2 length", len(ttx.G2), 96)
    want("Finnish", "".join(c["ch"] for c in ttx.cells([0x7B, 0x7C, 0x7D, 0x5D, 65], 2)), "äöåÅA")
    def ham24(d):                                          # parity bits in places 1 2 4 8 16 24
        w, k = 0, 0
        for p in range(1, 24):
            if p & (p - 1): w |= (d >> k & 1) << p - 1; k += 1
        for i in range(5):
            if sum(w >> p - 1 & 1 for p in range(1, 24) if p >> i & 1) % 2 == 0: w |= 1 << (1 << i) - 1
        return w | (bin(w).count("1") % 2 == 0) << 23
    three = lambda w: [w & 255, w >> 8 & 255, w >> 16]
    for d in (0, 1, 0x2AAAA, 0x3FFFF, 0x12345):
        want(f"triplet {d:X}", vbi.hamming2418(three(ham24(d))), d)
        want("one wrong bit", {vbi.hamming2418(three(ham24(d) ^ 1 << i)) for i in range(24)}, {d})
        want("two wrong bits", vbi.hamming2418(three(ham24(d) ^ 0x21)), None)
    tri = lambda a, mode, d: a | mode << 6 | d << 11
    want("accents", ttx.extras([tri(45, 4, 0), tri(3, 0x14, ord("n")), tri(4, 0x0F, 0x7B), None, tri(5, 0x12, ord("o"))]),
         {(5, 3): "ñ", (5, 4): "ß", (5, 5): "ó"})
    row = lambda mag, n, codes, t="": dict(kind="teletext", mag=mag, row=n, codes=codes, title=t)
    p = ttx.pages([row(1, 5, [65] * 40), row(1, 0, [66] * 32, "page 100, subcode 0000, header"), row(1, 1, [0x0D] + [67] * 39),
                   row(1, 2, [68] * 40)])
    want("pages", [(t, sorted(x)) for t, x in p], [("magazine 1, page number not captured", [5]), ("page 100, subcode 0000", [0, 1, 2])])
    want("under double height", p[1][1][2][5]["ch"], " ")
    css = ttx.to_html([("x", {1: ttx.cells([0x11, 0x7F])})])[0]
    want("font", (ttx.FONT.read_bytes()[:4], css.count("@font-face"), "@font-face" in ttx.to_html([])[0]), (b"wOF2", 1, False))
    want("block dots", "background-size:6px 6px,6px 6px,6px 8px,6px 8px,6px 6px,6px 6px" in css, True)
    want("html escapes", "<b>&lt;</b>" in ttx.to_html([("x", {1: ttx.cells([60])})])[1], True)
    print("teletext display", "FAIL: " + "; ".join(bad) if bad else "ok")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
