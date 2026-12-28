"""Teletext level 1 display: rows of codes to coloured characters and block graphics, as HTML or for a terminal.

Block graphics are Unicode "sextants" (2 x 3 blocks): U+1FB00.. and, for separated ones, U+1CE51.. (Unicode 16).
Few fonts have them, so the page draws the blocks itself and keeps the characters for copying.
"""
import base64
import html
import pathlib
import unicodedata

# the 13 places that depend on the page's language: header bits C12 C13 C14, table for western Europe
NATIONAL = dict(zip((0x23, 0x24, 0x40, 0x5B, 0x5C, 0x5D, 0x5E, 0x5F, 0x60, 0x7B, 0x7C, 0x7D, 0x7E), range(13)))
LANGUAGE = [("English", "£$@←½→↑#―¼‖¾÷"), ("German", "#$§ÄÖÜ^_°äöüß"), ("Swedish/Finnish", "#¤ÉÄÖÅÜ_éäöåü"),
            ("Italian", "£$é°ç→↑#ùàòèì"), ("French", "éïàëêùî#èâôûç"), ("Portuguese/Spanish", "ç$¡áéíóú¿üñèà"),
            ("Czech/Slovak", "#ůčťžýířéáěúš")]
# packet 26: accents by number, and the supplementary (G2) characters from code 20 hex
ACCENT = dict(enumerate("\u0300\u0301\u0302\u0303\u0304\u0306\u0307\u0308\u0323\u030A\u0327\u0332\u030B\u0328\u030C", 1))
G2 = (" ¡¢£$¥#§¤‘“«←↑→↓" "°±²³×µ¶·÷’”»¼½¾¿" " `´^~¯˘˙¨.˚¸_˝˛ˇ" "―¹®©™♪₠‰α   ⅛⅜⅝⅞" "ΩÆĐªĦ ĲĿŁØŒºÞŦŊŉ" "ĸæđðħıĳŀłøœßþŧŋ■")


def sextant(n, separated=False):
    """Character for block pattern n: bits 0..5 = top left, top right, middle left, .. bottom right."""
    if n == 0:
        return " "
    if separated:
        return chr(0x1CE51 + n - 1)
    if n in (21, 42, 63):                              # these three existed before
        return {21: "\u258C", 42: "\u2590", 63: "\u2588"}[n]
    return chr(0x1FB00 + n - 1 - (n > 21) - (n > 42))


def cells(codes, lang=None):
    """One row. codes: 7 bit values, None where parity was wrong. Gives dicts, one per column."""
    nat = LANGUAGE[lang][1] if lang is not None and lang < 7 else None
    fg, bg, mosaic, sep, hold, flash, hide, tall, held = 7, 0, False, False, False, False, False, False, None
    out = []
    for c in codes:
        # these act on their own place already
        if c == 0x09: flash = False
        elif c == 0x0C: tall, held = False, None if tall else held
        elif c == 0x18: hide = True
        elif c == 0x19: sep = False
        elif c == 0x1A: sep = True
        elif c == 0x1C: bg = 0
        elif c == 0x1D: bg = fg
        elif c == 0x1E: hold = True
        block, ch = None, " "
        if c is None:
            ch = "\uFFFD"
        elif c >= 32:
            if mosaic and c & 0x20:
                block = held = (c & 31 | (c & 64) >> 1, sep)
            else:
                ch = "\u25A0" if c == 127 else nat[NATIONAL[c]] if nat and c in NATIONAL else chr(c)
        elif hold and mosaic and held:
            block = held
        if block:
            ch = sextant(*block)
            block = block if block[0] else None
        out.append(dict(ch=ch, fg=fg, bg=bg, block=block, flash=flash, hide=hide, tall=tall))
        # and these from the next place on
        if c is None or c >= 32: continue
        if c < 8 or 0x10 <= c < 0x18:
            fg, hide = c & 7, False
            if mosaic != (c >= 16): mosaic, held = c >= 16, None
        elif c == 0x08: flash = True
        elif c == 0x0D: tall, held = True, held if tall else None
        elif c == 0x1F: hold = False
    return out


def extras(triplets):
    """Packet 26: {(row, column): character}. Colours and other later additions are left out."""
    out, row = {}, None
    for t in triplets:
        if t is None:
            continue
        a, mode, d = t & 63, t >> 6 & 31, t >> 11
        if a >= 40:
            if mode in (1, 4): row = a - 40 or 24
            elif mode == 7: row = 0
            elif mode == 31: break
        elif row is not None and d >= 32:
            if mode == 15:
                out[row, a] = G2[d - 32]
            elif mode == 16:
                out[row, a] = "@" if d == 0x2A else chr(d)
            elif mode > 16:
                out[row, a] = unicodedata.normalize("NFC", chr(d) + ACCENT[mode - 16])
    return out


def pages(items):
    """Rows sorted into pages, in the order received: [(title, {row: cells})]. Rows from before the first
    header of their magazine belong to a page whose number was not captured."""
    out, now, known = [], {}, {}
    for d in items:
        if d.get("kind") != "teletext" or "mag" not in d:
            continue
        mag, row, codes = d["mag"], d["row"], d.get("codes")
        if row == 0:
            key = d["title"].rsplit(",", 1)[0]
            if "time filling" in key:
                now.pop(mag, None)
                continue
            if key not in known:
                known[key] = {"lang": d.get("lang"), "x": {}}
                out.append((key, known[key]))
            now[mag] = known[key]
            codes = [32] * 8 + codes
        elif mag not in now:
            now[mag] = {"lang": None, "x": {}}
            out.append((f"magazine {mag}, page number not captured", now[mag]))
        if row == 26:
            now[mag]["x"].update(extras(d["triplets"]))
        else:
            now[mag][row] = codes
    done = []
    for title, p in out:
        lang, x = p.pop("lang"), p.pop("x")
        rows = {n: cells(c, lang) for n, c in p.items()}
        for (n, k), ch in x.items():
            if n in rows: rows[n][k].update(ch=ch, block=None)
        if rows:
            done.append((title + (f", header says {LANGUAGE[lang][0]}" if lang is not None and lang < 7 else ""), rows))
    for _, rows in done:                                # the row under double height shows only its background
        for n in sorted(rows):
            if any(c["tall"] for c in rows[n]) and n < 24:
                rows[n + 1] = [dict(c, ch=" ", block=None, tall=False) for c in rows[n]]
    return done


CSS = """.tt{display:flex;flex-wrap:wrap;gap:20px 28px;margin:12px 0}.tt figure{margin:0;overflow-x:auto}.tt figcaption{color:var(--ink2);font-size:13px;margin-bottom:4px}
.pg{background:#000;padding:9px 10px;width:500px;font:20px/20px Teletext,ui-monospace,Consolas,"DejaVu Sans Mono",monospace;color:#fff}
.pg div{height:20px;white-space:pre;display:flex}.pg .no{background:repeating-linear-gradient(135deg,#1c1c1c 0 5px,#000 5px 10px)}
.pg b{font-weight:400;display:block;width:12px;height:20px;overflow:hidden;text-align:center;background-color:var(--b);color:var(--f)}
.pg .x{color:transparent}.pg .t b{transform:scaleY(2);transform-origin:top;position:relative;z-index:1}.pg .h b{opacity:.45}
@keyframes tt{50%{color:var(--b)}}@media(prefers-reduced-motion:no-preference){.pg .w b:not(.x){animation:tt 1.2s steps(1) infinite}}
"""
# teletext.woff2: the characters teletext uses, cut from Bedstead 3.261 (https://bjh21.me.uk/bedstead/), a font drawn
# after the SAA5050 teletext chip. Its characters are 6 x 10 dots, here 12 x 20 pixels.
FONT = pathlib.Path(__file__).with_name("teletext.woff2")
RGB = ["#000", "#f00", "#0f0", "#ff0", "#00f", "#f0f", "#0ff", "#fff"]


def to_html(pp):
    """(style, body) for the page."""
    used, body = set(), []
    for title, rows in pp:
        h = []
        for n in range(25):
            if n not in rows:
                h.append('<div class="no"></div>')
                continue
            last, s = None, ""
            for c in rows[n]:
                k = f"f{c['fg']} b{c['bg']}" + " t" * c["tall"] + " h" * c["hide"] + " w" * c["flash"]
                if k != last:
                    s += ("</span>" if last else "") + f'<span class="{k}">'
                    last = k
                if c["block"]:
                    used.add(c["block"])
                    s += f'<b class="x {"s" if c["block"][1] else "m"}{c["block"][0]}">{c["ch"]}</b>'
                else:
                    s += f"<b>{html.escape(c['ch'].replace(chr(0x2015), chr(0x2014)))}</b>"     # the font's long dash
            h.append(f"<div>{s}</span></div>")
        body.append(f'<figure><figcaption>{html.escape(title[0].upper() + title[1:])}: {len(rows)} of 25 rows</figcaption>'
                    f'<div class="pg" role="img" aria-label="Teletext {html.escape(title)}">{"".join(h)}</div></figure>')
    css = ""
    if pp and FONT.exists():
        css = ("@font-face{font-family:Teletext;src:url(data:font/woff2;base64," + base64.b64encode(FONT.read_bytes()).decode()
               + ") format('woff2')}\n")
    css += CSS + ".pg span{display:flex}" + "".join(f".f{i}{{--f:{c}}}.b{i}{{--b:{c}}}" for i, c in enumerate(RGB))
    for n, sep in sorted(used):
        at = [(i % 2 * 6, (0, 6, 14)[i // 2], (6, 8, 6)[i // 2]) for i in range(6) if n >> i & 1]     # 3 x 3, 4, 3 dots
        gap = 2 * sep                                  # separated blocks leave a gap at the left and below
        css += (f".{'s' if sep else 'm'}{n}{{background-image:" + ",".join(["linear-gradient(var(--f),var(--f))"] * len(at))
                + ";background-repeat:no-repeat;background-position:" + ",".join(f"{x + gap}px {y}px" for x, y, _ in at)
                + ";background-size:" + ",".join(f"{6 - gap}px {h - gap}px" for _, _, h in at) + "}")
    return css, '<div class="tt">' + "".join(body) + "</div>"


def to_ansi(pp):
    """Lines for a colour terminal. Separated blocks are shown joined: no common font has them yet."""
    out = []
    for title, rows in pp:
        out.append(f"\n  {title}")
        for n in sorted(rows):
            s = ""
            for c in rows[n]:
                s += f"\x1b[{90 + c['fg'] if c['fg'] else 30};{100 + c['bg'] if c['bg'] else 40}m" + (
                    sextant(c["block"][0]) if c["block"] else c["ch"])
            out.append(f"  {n:>2d} {s}\x1b[0m")
    return out
