"""Data carried on lines of the signal: teletext, WSS and VPS (625 lines), closed captions and CGMS-A (525).

Every line is sampled as seen from its own sync edge: x in us, y in volts from blanking.
"""
import numpy as np

TTX_T = 1 / 6.9375                    # us per bit
WSS_T = .2


def bits_of(text):
    return np.array([int(c) for c in text if c in "01"])


TTX_HEAD = bits_of("10101010 10101010 11100100")
WSS_HEAD = bits_of(f"{0x1F1C71C7:029b}{0x1E3C1F:024b}")          # run-in and start code


def find(line, T, head, t0, t1, least=.85):
    """Best start time of a known bit pattern: (time of the first bit's centre, low, high) or None."""
    t = np.arange(t0, t1, T / 10)
    y = line(t[:, None] + np.arange(len(head)) * T)
    h = head - head.mean()
    d = y - y.mean(1, keepdims=True)
    c = (d * h).sum(1) / np.sqrt((d ** 2).sum(1) * (h ** 2).sum() + 1e-12)
    k = int(np.argmax(c))
    if c[k] < least:
        return None
    lo, hi = np.median(y[k][head == 0]), np.median(y[k][head == 1])
    return (t[k], lo, hi) if hi - lo > .1 else None


def hamming84(b):
    """4 data bits of a Hamming 8/4 byte (one wrong bit corrected), or None."""
    return HAM.get(b)


def _table():
    code = {}
    for d in range(16):
        D1, D2, D3, D4 = (d >> i & 1 for i in range(4))
        P1, P2, P3 = 1 ^ D1 ^ D3 ^ D4, 1 ^ D1 ^ D2 ^ D4, 1 ^ D1 ^ D2 ^ D3
        P4 = 1 ^ P1 ^ D1 ^ P2 ^ D2 ^ P3 ^ D3 ^ D4
        code[sum(b << i for i, b in enumerate((P1, D1, P2, D2, P3, D3, P4, D4)))] = d
    out = dict(code)
    for c, d in code.items():
        for i in range(8):
            out[c ^ 1 << i] = d
    return out


HAM = _table()


def hamming2418(b):
    """18 data bits of three Hamming 24/18 bytes (one wrong bit corrected), or None."""
    w = b[0] | b[1] << 8 | b[2] << 16
    bad = 0
    for i in range(5):
        if sum(w >> p - 1 & 1 for p in range(1, 24) if p >> i & 1) % 2 == 0:
            bad |= 1 << i
    whole = bin(w).count("1") % 2 == 1
    if bad and (whole or bad > 23):
        return None
    if bad:
        w ^= 1 << bad - 1
    return w >> 2 & 1 | (w >> 4 & 7) << 1 | (w >> 8 & 127) << 4 | (w >> 16 & 127) << 11


def text(data):
    """Odd parity bytes as text: printable characters as they are, everything else as [hex]."""
    out, bad = "", 0
    for b in data:
        c = b & 127
        bad += bin(b).count("1") % 2 == 0
        out += chr(c) if 32 <= c < 127 else f"[{c:02X}]"
    return out, bad


def pack(bits):
    return [int(sum(int(b) << i for i, b in enumerate(bits[k:k + 8]))) for k in range(0, len(bits), 8)]


LABEL_CODES = {31: "timer: use the clock", 30: "stop recording", 29: "interruption", 28: "continue"}


def label(b, sound):
    """The programme label for video recorders, the same 5 bytes in VPS and PDC: (network, text)."""
    day, month, hour, minute = (b[0] & 63) >> 1, (b[0] & 1) << 3 | b[1] >> 5, b[1] & 31, b[2] >> 2
    if day == 0 and month == 15:
        what = LABEL_CODES.get(hour, f"unknown code {hour}") if minute == 63 else f"unknown code {hour}:{minute}"
    elif 1 <= day <= 31 and 1 <= month <= 12 and hour < 24 and minute < 60:
        what = f"programme of {day}.{month}. at {hour:02d}:{minute:02d}"
    else:
        what = f"impossible date: day {day}, month {month}, {hour:02d}:{minute:02d}"
    kind = f"programme type {b[4]:02X}" if b[4] not in (0, 255) else "no programme type"
    return ((b[2] & 3) << 10 | (b[3] & 0xC0) << 2 | b[0] & 0xC0 | b[3] & 63,
            f"{what}; {('sound not stated', 'mono', 'stereo', 'two languages')[sound]}, {kind}")


def pdc(data):
    """PDC in teletext packet 8/30 format 2: 13 Hamming 8/4 bytes, first bit sent = highest bit here."""
    if hamming84(data[2]) not in (2, 3):
        return None
    h = [hamming84(x) for x in data[9:22]]
    if None in h:
        return dict(kind="PDC", title="damaged", text=" ".join(f"{x:02X}" for x in data[9:22]), errors=h.count(None))
    r = [int(f"{x:04b}"[::-1], 2) for x in h]
    b = [r[i] << 4 | r[i + 1] for i in range(1, 13, 2)]
    cni, what = label(b[1:], b[0] >> 6)
    if r[0] >> 2:
        what += f", label channel {r[0] >> 2}"
    if r[0] & 1:
        what += ", prepare to record"
    return dict(kind="PDC", title=f"network {(b[0] & 15) << 12 | cni:04X}", text=what, errors=0)


def teletext(line):
    f = find(line, TTX_T, TTX_HEAD, 9.0, 13.0)
    if not f:
        return None
    t, lo, hi = f
    y = line(t + (len(TTX_HEAD) + np.arange(336)) * TTX_T)
    data = pack(y > (lo + hi) / 2)
    a, b = hamming84(data[0]), hamming84(data[1])
    r = dict(kind="teletext", level_mV=float((hi - lo) * 1e3), start_us=float(t - TTX_T / 2))
    if a is None or b is None:
        return dict(r, title="address damaged", text=" ".join(f"{x:02X}" for x in data), errors=1)
    mag, row = (a & 7) or 8, a >> 3 | b << 1
    if row <= 24:                                                # for the display, None = wrong parity
        r.update(mag=mag, row=row, codes=[x & 127 if bin(x).count("1") % 2 else None for x in data[2 if row else 10:]])
    if row == 0:
        h = [hamming84(x) for x in data[2:10]]
        s, bad = text(data[10:])
        if None in h:
            return dict(r, title=f"magazine {mag} header, number damaged", text=s, errors=bad + 1)
        page = "time filling" if h[0] == h[1] == 15 else f"page {mag}{h[1]:X}{h[0]:X}"
        r["lang"] = (h[7] & 2) << 1 | (h[7] & 4) >> 1 | h[7] >> 3          # C12 C13 C14
        sub = (h[5] & 3) << 12 | h[4] << 8 | (h[3] & 7) << 4 | h[2]
        return dict(r, title=f"{page}, subcode {sub:04X}, header", text=s, errors=bad)
    if row <= 24:
        s, bad = text(data[2:])
        return dict(r, title=f"magazine {mag}, row {row}", text=s, errors=bad)
    if row == 26:                                               # characters outside the basic set
        r.update(mag=mag, row=26, triplets=[hamming2418(data[k:k + 3]) for k in range(3, 42, 3)])
    if row == 30 and mag == 8 and (p := pdc(data)):
        r["pdc"] = p
    note = {30: "broadcast service data" if mag == 8 else "data"}.get(row, "links and enhancements" if row < 30 else "data")
    return dict(r, title=f"magazine {mag}, packet {row} ({note})", text=" ".join(f"{x:02X}" for x in data[2:]), errors=0)


CC_CODES = {0x20: "RCL", 0x21: "BS", 0x24: "DER", 0x25: "RU2", 0x26: "RU3", 0x27: "RU4", 0x28: "FON", 0x29: "RDC",
            0x2A: "TR", 0x2B: "RTD", 0x2C: "EDM", 0x2D: "CR", 0x2E: "ENM", 0x2F: "EOC"}
CC_ROWS = [(11, 11), (1, 2), (3, 4), (12, 13), (14, 15), (5, 6), (7, 8), (9, 10)]


def captions(line, H):
    T = H / 32
    t = np.arange(11.5, 22.0, .04)
    y = line(t)
    w = np.exp(-2j * np.pi * t / T)
    mean = y.mean()
    amp = 2 * abs(((y - mean) * w).mean())
    if amp < .08 or amp < .6 * np.std(y) * 2 ** .5:
        return None
    s = np.arange(24.0, 30.0, .02)
    z = line(s) > mean
    up = np.flatnonzero(z[1:] & ~z[:-1])
    for k in up:                                   # start bits 0 0 1: the first rise after two low bits
        e = s[k]
        if (line(e - np.array([.5, 1.5]) * T) < mean).all() and line(np.array([e + .5 * T]))[0] > mean:
            break
    else:
        return None
    b = pack(line(e + (1.5 + np.arange(16)) * T) > mean)
    bad = sum(bin(x).count("1") % 2 == 0 for x in b)
    c = [x & 127 for x in b]
    if c == [0, 0]:
        s = "(empty)"
    elif 0x10 <= c[0] < 0x20:
        name = CC_CODES.get(c[1]) if c[0] in (0x14, 0x15, 0x1C, 0x1D) else None
        if c[1] >= 0x40:                           # where the next text goes
            name = f"row {CC_ROWS[c[0] & 7][c[1] >> 5 & 1]}"
        s = f"[{c[0]:02X} {c[1]:02X}{' ' + name if name else ''}]"
    else:
        s = "".join(chr(x) if 32 <= x < 127 else "" if x == 0 else f"[{x:02X}]" for x in c)
    return dict(kind="closed captions", title="", text=s, raw=" ".join(f"{x:02X}" for x in c), errors=bad,
                level_mV=float(2 * amp * 1e3), start_us=float(e))


def cgms(line):
    """CGMS-A / IEC 61880 on line 20: start bits 1 0, then 20 bits of 2.235 us, the last 6 a checksum."""
    T = 2.235
    s = np.arange(10.4, 12.0, .02)
    y = line(s)
    lo, hi = np.median(line(np.arange(9.6, 10.4, .02))), np.median(line(np.arange(11.9, 12.9, .02)))
    if hi - lo < .2:
        return None
    up = np.flatnonzero(y > (lo + hi) / 2)
    if not len(up):
        return None
    t = s[up[0]]
    z = (line(t + (np.arange(22)[:, None] + np.linspace(.3, .7, 9)) * T).mean(1) - lo) / (hi - lo)
    b = (z > .5).astype(int)
    if b[0] != 1 or b[1] != 0 or (abs(z - b) > .25).any():
        return None
    b = b[2:]
    crc = 63                                                     # x^6 + x + 1, preset to ones
    for c in b[:14]:
        crc = (crc << 1 & 63) ^ (3 if c ^ crc >> 5 else 0)
    good = [crc >> 5 - i & 1 for i in range(6)] == list(b[14:])
    out = ["16:9" if b[0] else "4:3", "letterbox" if b[1] else "normal"]
    if not b[2:6].any():
        out.append({(0, 0): "copy free", (1, 0): "copy once", (0, 1): "copy no more", (1, 1): "copy never"}[b[6], b[7]])
        if b[8] or b[9]:
            out.append(f"analogue protection bits {b[8]}{b[9]}")
    elif b[2:6].all():
        out.append("no copy information")
    return dict(kind="CGMS-A", title="C0-C13 " + "".join(map(str, b[:14])),
                text=", ".join(out) + ("" if good else "; checksum wrong"), errors=int(not good),
                level_mV=float((hi - lo) * 1e3), start_us=float(t))


ASPECT = {"0001": "4:3 full format", "1000": "14:9 letterbox, centre", "0100": "14:9 letterbox, top",
          "1101": "16:9 letterbox, centre", "0010": "16:9 letterbox, top", "1011": "wider than 16:9, letterbox, centre",
          "0111": "14:9 full format, centre", "1110": "16:9 full format (anamorphic)"}


def wss(line):
    f = find(line, WSS_T, WSS_HEAD, 10.4, 11.8, .8)
    if not f:
        return None
    t, lo, hi = f
    y = line(t + (len(WSS_HEAD) + np.arange(84)) * WSS_T).reshape(14, 6)
    d = y[:, :3].mean(1) - y[:, 3:].mean(1)                      # 1 is sent as 111000, 0 as 000111
    b = (d > 0).astype(int)
    weak = int((abs(d) < .3 * (hi - lo)).sum())
    a = "".join(map(str, b[:4]))
    on = [n for i, n in ((4, "film mode"), (5, "Colour Plus"), (6, "helper signals"), (8, "teletext subtitles"),
                         (11, "surround sound"), (12, "copyright asserted"), (13, "copying restricted")) if b[i]]
    sub = {(1, 0): "subtitles inside the picture", (0, 1): "subtitles outside the picture"}.get((b[9], b[10]))
    if sub:
        on.append(sub)
    s = ASPECT.get(a, "aspect code with wrong parity") + "; " + (", ".join(on) if on else "no flags set")
    return dict(kind="WSS", title="b0-b13 " + "".join(map(str, b)), text=s, errors=weak + (a not in ASPECT),
                level_mV=float((hi - lo) * 1e3), start_us=float(t - WSS_T / 2))


VPS_HEAD = bits_of("1010101010101010 1000101010011001")            # run-in and start code


def vps(line):
    """Programme start for video recorders on line 16: 13 bytes, each bit sent as 10 or 01."""
    f = find(line, WSS_T, VPS_HEAD, 12.0, 13.2)
    if not f:
        return None
    t, lo, hi = f
    y = line(t + (len(VPS_HEAD) + np.arange(208)) * WSS_T) > (lo + hi) / 2
    bad = int((y[::2] == y[1::2]).sum())
    k = np.flatnonzero(y[1:] == y[:-1])                          # level from the wide pulses: narrow ones come out weaker
    wide = line(t + (len(VPS_HEAD) + k + .5) * WSS_T)
    if y[k].any() and not y[k].all():
        lo, hi = np.median(wide[~y[k]]), np.median(wide[y[k]])
    b = [int(x) for x in np.packbits(y[::2])]
    cni, what = label(b[8:13], b[2] >> 6)
    return dict(kind="VPS", title=f"network {cni:03X}", text=what, errors=bad,
                raw=" ".join(f"{x:02X}" for x in b), level_mV=float((hi - lo) * 1e3), start_us=float(t - WSS_T / 2))


def pulses(fall, width, p, H, fs, fine, blank):
    """Extra sync-like pulses inside a line, each followed by a high level: (count, level in mV)."""
    m = (fall > p + 7.5 * fs) & (fall < p + (H - 4) * fs) & (width < 3.4)
    top = []
    for a, w in zip(fall[m], width[m]):
        i = int(a + (w + .6) * fs)
        top.append(np.median(fine[i:i + int(1.4 * fs)]) - blank)
    return len(top), float(np.median(top) * 1e3) if top else 0.0


def scan(v, fs, H, std, fld, num, fa, blank, fall, width, fine):
    """Look at every blanking line. Returns kind per line and the list of decoded items."""
    kind = np.array([""] * len(fa), dtype=object)
    items = []
    lines = (set(range(6, 24)) | set(range(318, 337))) if std == "625/50" else (set(range(10, 26)) | set(range(272, 290)))
    for q in range(len(fa)):
        n = int(num[q])
        i = int(fa[q])
        if n not in lines or i + int((H + 1) * fs) > len(v) or i < fs:
            continue
        a = i - int(fs)
        seg = v[a:i + int((H + 1) * fs)]
        seg = (np.r_[seg[0], seg[:-1]] + 2 * seg + np.r_[seg[1:], seg[-1]]) / 4 - blank[q]
        ax = np.arange(len(seg))
        line = lambda t, seg=seg, ax=ax, o=fa[q] - a: np.interp(o + np.asarray(t) * fs, ax, seg)
        c, top = pulses(fall, width, fa[q], H, fs, fine, blank[q])
        if c >= 3:
            kind[q] = "pseudo-sync"
            items.append(dict(kind="pseudo-sync", field=int(fld[q]), line=n, count=c, level_mV=top))
            continue
        got = None
        if std == "625/50":
            got = wss(line) if n in (23, 24) else n == 16 and vps(line) or teletext(line)
        elif n in (20, 21, 22, 283, 284, 285):
            got = cgms(line) if n in (20, 283) else None
            if got and got["errors"] and n == 283:               # can be picture
                got = None
            if not got and n > 20:
                got = captions(line, H)
        if got:
            more = got.pop("pdc", None)
            if more:
                items.append(dict(more, level_mV=got["level_mV"], start_us=got["start_us"], field=int(fld[q]), line=n))
            kind[q] = got["kind"]
            items.append(dict(got, field=int(fld[q]), line=n))
    return kind, items
