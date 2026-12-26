"""One self-contained HTML page per capture: the whole frame with sync and blanking, any line's
waveform, the decoded picture, and the numbers. Nothing is loaded from outside."""
import base64
import html
import io
import json
import zlib

import numpy as np
from PIL import Image

import analyse as A
from version import NAME, VERSION
import ttx

X0 = -1.2            # us, left edge of the frame view (front porch), 0 = sync edge
PER_US = 25          # points per us in the pictures; the waveform keeps the scope's own samples
TOP = 4              # lines shown before vertical sync


def pick(fr):
    """One whole frame: list of (field dict, first line number, number of lines)."""
    F, H = fr["fields"], fr["H"]
    for i in range(1, len(F) - 1):
        if not fr["prog"] and (F[i]["half"] or i + 2 >= len(F) or not F[i + 1]["half"]):
            continue
        out = []
        for f in F[i:i + (1 if fr["prog"] else 2)]:
            n0 = (fr["first"][0] + 1 if fr["prog"] else fr["first"][1] + 1) if f["half"] else fr["first"][0]
            out.append((f, n0))
        return out, int(np.ceil(np.mean([f["lines"] for f in F[1:-1]]) - .01))
    return None, 0


def decode(v, fs, r, t, fr):
    """Rows of one frame: raw level, luma, U, V (volts from blanking) and line numbers."""
    H, fl = fr["H"], fr["falls"]
    sel, n = pick(fr)
    if not sel:
        return None
    f = r.get("carrier_MHz") if r.get("burst_phase_locked") else None
    a = int(max(0, sel[0][0]["start"] - (TOP + 2) * H * fs))
    b = int(min(len(v), sel[-1][0]["start"] + (n + 3) * H * fs))
    s = np.asarray(v[a:b], np.float32)
    if f:
        w = np.exp(-2j * np.pi * f / fs * np.arange(a, b))
        per = fs / f
        def lp(x):                       # two passes of one subcarrier period, fractional length
            m = int(per); m -= 1 - m % 2
            k = np.r_[(per - m) / 2, np.ones(m), (per - m) / 2] / per
            for _ in range(2):
                x = np.convolve(x, k, "same")
            return x
        dc = lp(s)
        C = 2 * lp((s - dc) * w)
        Y = s - (C * w.conj()).real
    else:
        C, Y = np.zeros(len(s), complex), s
    x = X0 + np.arange(int(H * PER_US)) / PER_US
    blank = np.nanmedian(t["blank"])
    base = dict(zip(t["fall"], t["blank"]))
    raw, lum, U, V, num, ks, vec, off = [], [], [], [], [], [], [], []
    every = max(1, round(fs / 50))       # all samples up to 50 per us
    cols = int(H * fs / every)
    wa, wb = r.get("burst_start_us", 5.6) + .4, r.get("burst_end_us", 7.8) - .4
    for f0, n0 in sel:
        s0 = f0["start"] + (.5 * H * fs if f0["half"] else 0)
        rows, gain = [], []
        for k in range(-TOP, n - TOP):
            p = s0 + k * H * fs
            j = np.searchsorted(fl, p - 1.5 * fs)
            if j < len(fl) and abs(fl[j] - p) < 1.5 * fs:
                p = fl[j]
            i = p + x * fs - a
            ii = np.arange(len(s))
            lo, hi = max(0, int(i[0]) - 2), min(len(s), int(i[-1]) + 3)
            ax = np.arange(lo, hi)
            B = base.get(p, blank)
            g = lambda z: np.interp(i, ax, z[lo:hi])
            bz = C[int(p - a + wa * fs):int(p - a + wb * fs)].mean() if f else 0
            at = int(np.ceil(i[0])) + every * np.arange(cols)     # unaltered samples, and how late the first one is
            own = np.where((at >= 0) & (at < len(s)), s[at.clip(0, len(s) - 1)], B) - B
            rows.append((own, g(Y) - B, g(C.real) + 1j * g(C.imag), bz, k, n0 + k, round((at[0] - i[0]) / fs, 4)))
            q = i[0] % 1                 # interpolating between samples weakens the carrier a little
            gain.append(abs(1 - q + q * np.exp(-2j * np.pi * f / fs)) if f else 1)
        th = np.array([z[3] for z in rows]); K = np.array([z[4] for z in rows])
        good = abs(th) > .5 * np.median(abs(th)) if f else np.zeros(len(th), bool)
        th = np.where(np.isin([z[5] for z in rows], fr["inverted"]), -th, th)      # as a TV: ignore stripes
        u = np.where(good, th / np.where(abs(th) > 0, abs(th), 1), 0)
        sw = np.ones(len(K))
        if r.get("pal"):                 # the burst sits at 180 -+45 deg: which parity has V inverted
            e, o = u[(K % 2 == 0)].sum(), u[(K % 2 != 0)].sum()
            up = np.angle(o / e) > 0     # odd lines lead: even lines are the +V lines
            sw = np.where((K % 2 == 0) == up, 1, -1)
            mean = (e * np.exp(-1j * np.pi / 4 * (1 if up else 3)) + o * np.exp(-1j * np.pi / 4 * (3 if up else 1)))
            mean /= abs(mean)
        for q, (rr, yy, cc, _, k, no, oo) in enumerate(rows):
            if not f:
                ph = 1
            elif r.get("pal"):
                own = u[q] * np.exp(-1j * np.pi / 4 * (1 if sw[q] > 0 else 3)) if good[q] else mean
                ph = own
            else:
                ph = u[q] / 1j if good[q] else 1
            c = cc / ph                  # V - jU, carrier reference removed
            raw.append(rr); off.append(oo); lum.append(yy)
            U.append(-c.imag); V.append(c.real * sw[q])
            num.append(no); ks.append(k)
            vec.append([int(sw[q]), (-1 if no in fr["inverted"] else 1) if good[q] else 0])
    order = np.arange(len(raw))
    if len(sel) == 2:                    # weave: field 1 line, then the field 2 line below it
        order = np.arange(len(raw)).reshape(2, -1).T.ravel()
    total = 2 * n - 1 if len(sel) == 2 else n
    num = np.array([(z - 1) % total + 1 for z in num])
    P = lambda z: np.array(z, np.float32)[order]
    return dict(x=x, per_us=fs / every, off=[off[z] for z in order], raw=P(raw), Y=P(lum), U=P(U), V=P(V), num=num[order], k=np.array(ks)[order], vec=[vec[z] for z in order], carrier=f,
                per=len(sel), n=n)


def rgb(Y, U, V, black, white):
    """Levels in volts; black..white maps to 0..1. U, V as transmitted (0.493 / 0.877 weighting)."""
    y, u, v = (Y - black) / (white - black), U / .7, V / .7
    R, B = y + v / .877, y + u / .493
    G = y - .299 / .587 * v / .877 - .114 / .587 * u / .493
    return (np.clip(np.stack([R, G, B], -1), 0, 1) * 255).astype(np.uint8)


def jpeg(a, size=None):
    im = Image.fromarray(a)
    if size:
        im = im.resize(size, Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def blocks(ks):
    """Main picture rows: runs of 5 lines or more, first to last."""
    ks = sorted(ks)
    runs, cur = [], ks[:1]
    for k in ks[1:]:
        if k - cur[-1] <= 2:
            cur.append(k)
        else:
            runs.append(cur); cur = [k]
    runs = [c for c in runs + [cur] if len(c) >= 5]
    return (runs[0][0], runs[-1][-1]) if runs else None


def telling_line(d, nominal, a, b):
    """The row to show first: where colour changes most along the line, such as colour bars; without colour
    where brightness does; the middle row if all are flat. Takes the middle of the block of similar rows."""
    q = np.flatnonzero((d["k"] >= nominal[0]) & (d["k"] <= nominal[1]))
    q = q[q % d["per"] == 0]                                 # the first field only
    n = (b - a) // PER_US                                    # 1 us averages: ignores dots and noise
    f = lambda z: z[q, a:a + n * PER_US].reshape(len(q), n, PER_US).mean(2)
    u, v = f(d["U"]), f(d["V"])
    much = np.hypot(u.std(1), v.std(1))
    wide = (np.hypot(u, v) > .05).mean(1)                    # share of the line in colour: avoids gaps in the bars
    for size, score in ((much, much * wide), (f(d["Y"]).std(1),) * 2):
        if size.max() > .03 and score.max() > 0:                                # volts
            i = j = int(score.argmax())
            while i > 0 and score[i - 1] > .93 * score.max(): i -= 1
            while j < len(q) - 1 and score[j + 1] > .93 * score.max(): j += 1
            return int(q[(i + j) // 2])
    return int(np.argmin(abs(d["k"] - sum(nominal) / 2)))


def write(out, v, dt, m, r, t, checks, details, data, teletext=""):
    fs = 1e-6 / dt
    fr = t["frames"]
    d = decode(v, fs, r, t, fr)
    if d is None:
        raise ValueError("no whole frame in this record")
    S = A.STD[r["standard"]]
    pal = r["standard"] == "625/50"
    H, x, per = fr["H"], d["x"], d["per"]
    rows = d["n"]                                            # per field
    sync = r["sync_mV"] / 1e3
    lift = rgb(d["Y"], d["U"], d["V"], -sync, .72)
    nominal = (22, 309) if pal else (17, 259)                # lines from vertical sync, picture area
    a = np.searchsorted(x, S["act_start"]); b = np.searchsorted(x, S["act_end"])
    pr = (d["k"] >= nominal[0]) & (d["k"] <= nominal[1])
    crop = rgb(d["Y"], d["U"], d["V"], 0, .7)[pr][:, a:b]
    # drawn rows measured on this frame
    first = fr["first"]
    ks = []
    for i in np.flatnonzero(np.isfinite(t["start"])):
        f = fr["fields"][t["field"][i]]
        n0 = (first[0] + 1 if fr["prog"] else first[1] + 1) if f["half"] else first[0]
        ks.append(int(t["line"][i] - n0))
    k, c = np.unique(ks, return_counts=True)
    box = blocks(k[c >= .5 * c.max()].tolist()) if len(k) else None
    wave = np.clip(np.round(d["raw"] * 1e3), -32768, 32767).astype("<i2")
    mid = telling_line(d, nominal, a, b)
    broad = [f for f in fr["fields"] if "broad_us" in f][0]
    vs = broad["broad_count"] * (H if broad["broad_us"] > 40 else H / 2) / H
    D = dict(x0=X0, perUs=d["per_us"], off=d["off"], H=H, cols=d["raw"].shape[1], rows=len(d["num"]), per=per, top=TOP,
             num=[int(z) for z in d["num"]], mid=mid, vsync=vs, nominal=nominal, std=[S["act_start"], S["act_end"]],
             drawn=[r["content_first_us"], r["content_last_us"], *box] if box and "content_first_us" in r else None,
             sync=r["sync_us"], burst=[r["burst_start_us"], r["burst_end_us"]] if "burst_start_us" in r else None,
             white=S["white"], syncNom=S["amp"][0],
             vec=d["vec"] if d["carrier"] else None, carrier=d["carrier"], pal=bool(r.get("pal")),   # vectorscope
             setup=54 if any("black setup" in w for w in r["notes"]) else 0,
             aspect=(39.0 / 287.5 if pal else 39.45 / 242.5))   # us of width per line of a field at 4:3
    e = html.escape
    icon = {"ok": ("ok", "✓ ok"), "": ("", ""), "LOW": ("bad", "▼ LOW"), "BELOW BLANKING": ("bad", "▼ BELOW BLANKING"),
            "DIFFERS": ("bad", "≠ DIFFERS")}
    tr = ""
    for a_, b_, c_, q in checks:
        cls, txt = icon.get(q, ("bad", "▲ " + q) if q.isupper() else ("", q))
        tr += f"<tr><td>{e(a_)}</td><td class=n>{e(b_)}</td><td class=n>{e(c_.replace('+-', '±'))}</td><td class='{cls}'>{e(txt)}</td></tr>"
    off = [f"{a_} {b_.strip()}" for a_, b_, _, q in checks if q.isupper()]
    drawn = "; ".join((f"field {i}: " if len(r["drawn"]) > 1 else "") + f["always"] for i, f in r["drawn"].items())
    sub = f"{r['standard']} timing · {r.get('colour', 'burst type not determined')} · {'interlaced' if r.get('interlaced') else 'not interlaced'}"
    meta = " · ".join(str(z) for z in (m.get("time", "").replace("T", " "), m.get("notes"), m.get("termination"),
                                       f"trigger {m.get('trigger')}") if z)
    doc = TEMPLATE
    made = f"Made with {NAME} {VERSION}"
    if m.get("version", VERSION) != VERSION:
        made += f", captured with {m['version']}"
    if m.get("model"):
        made += f" · {m['model']}, firmware {m.get('firmware')}"
    vbi = f"<pre class=data>{e(data)}</pre>" if data else ""
    if teletext:
        head, _, rows = teletext.partition("\n")
        css, body = ttx.to_html(ttx.pages(r["data"]))
        vbi += (f"<style>{css}</style><p>{e(head[0].upper() + head[1:])}</p><p class=q>Pages as far as the capture holds them. Striped rows were not "
                f"sent during it. Concealed text is shown dimmed.</p>{body}<details><summary>Teletext rows as codes</summary><pre class=data>{e(rows)}</pre></details>")
    for key, val in dict(FOOT=e(made), WHICH=e(f"One whole frame, the first {'full' if fr['prog'] else 'interlaced'} one in the capture. The numbers further down use all {r['lines_measured']} lines of the capture."), NOTES="".join(f"<p class=bad>▲ {e(w)}</p>" for w in r["warnings"])
                         + "".join(f"<p>{e(w[0].upper() + w[1:])}.</p>" for w in r["notes"]),
                         VBI=f"<h2>Data in the signal</h2><p class=q>Characters that cannot be printed and control codes are shown as [hex]. Repeats are left out.</p>{vbi}" if vbi else "", NAME=e(m["source"]), SUB=e(sub), META=e(meta),
                         OFF=e("Outside the standard: " + "; ".join(off) if off else "Everything checked is within the standard."),
                         CLIP=(f"<p class=bad>▲ {m['clipped']} samples clipped by the scope: levels are not valid</p>" if m.get("clipped") else ""),
                         ROWS=tr, DRAWN=e(drawn), DETAILS=e(details.strip()), FRAME=jpeg(lift),
                         PICTURE=jpeg(crop, (960, 720)), DATA=json.dumps(D),
                         WAVE=base64.b64encode(zlib.compress(np.diff(wave, axis=1, prepend=wave[:, :1] * 0).astype("<i2").tobytes(), 9)).decode()).items():
        doc = doc.replace("@@" + key + "@@", val)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(doc)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>@@NAME@@</title>
<style>
:root{color-scheme:light;--bg:#fff;--ink:#191919;--ink2:#666;--line:#ddd;--s1:#257de0;--crit:#dc3c3d;--good:#006c10}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#383838;--s1:#338ced;--crit:#eb6263;--good:#0aac23}}
*{box-sizing:border-box}body{margin:0 auto;max-width:1240px;padding:24px 20px 60px;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
h1{font-size:26px;margin:0}h2{font-size:17px;margin:36px 0 4px}p{margin:4px 0;max-width:80ch}.q{color:var(--ink2)}
svg{display:block;width:100%;height:auto;overflow:visible}svg text{fill:var(--ink2);font-size:12px}svg text.k{fill:var(--ink)}
.ax{stroke:var(--ink2);fill:none;stroke-width:1}.grid{stroke:var(--line);stroke-width:1}
#frame{cursor:crosshair;touch-action:none}#frame:focus-visible{outline:2px solid var(--s1);outline-offset:4px}
.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:32px;align-items:start}@media(max-width:900px){.two{grid-template-columns:minmax(0,1fr)}}
.two img{width:100%;display:block;aspect-ratio:4/3;margin-top:8px}
.pick{display:flex;align-items:center;gap:6px;margin:36px 0 4px}.pick h2{margin:0 4px 0 0}.pick input,.pick button{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--ink2);border-radius:4px;height:34px}
.pick input{width:72px;padding:0 8px;font-weight:600;appearance:textfield;-moz-appearance:textfield}.pick input::-webkit-inner-spin-button,.pick input::-webkit-outer-spin-button{appearance:none;margin:0}.pick button{width:38px;cursor:pointer}.pick button:hover{border-color:var(--s1)}.pick :focus-visible{outline:2px solid var(--s1);outline-offset:1px}.pick .q{margin-left:6px}
.pick button.t{width:auto;padding:0 12px;margin-left:10px}.pick button[aria-pressed=true],.pick button[aria-expanded=true]{border-color:var(--s1);box-shadow:inset 0 0 0 1px var(--s1)}
.pick{flex-wrap:wrap}.pick button:disabled{opacity:.4;cursor:default;border-color:var(--ink2)}#wave,#zoom{cursor:crosshair;user-select:none;-webkit-user-select:none}#wave{touch-action:pan-y}
#lw{position:relative}#za{max-width:560px;margin-top:12px}#za .pick{margin:0 0 4px}#zt{font-variant-numeric:tabular-nums}
@media(min-width:1500px){body{max-width:1720px;padding-right:500px}#za{position:absolute;left:100%;bottom:0;width:460px;margin:0 0 0 20px}}
#vs{display:grid;grid-template-columns:minmax(0,480px) minmax(0,1fr);gap:24px;margin-top:16px;align-items:start}#vs[hidden]{display:none}@media(max-width:760px){#vs{grid-template-columns:minmax(0,1fr)}}
#vc{width:100%;aspect-ratio:1;display:block;border-radius:6px;cursor:crosshair}#vs .pick{margin:0 0 8px}#vs .pick button{margin:0}#vr{font-variant-numeric:tabular-nums;min-height:3em}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;margin-top:8px;font-size:14px}td,th{border:1px solid var(--line);padding:4px 9px;text-align:left}th{color:var(--ink2);font-weight:500}.n{font-variant-numeric:tabular-nums}
.bad{color:var(--crit);font-weight:600}.ok{color:var(--good)}
.key{display:flex;gap:20px;flex-wrap:wrap;color:var(--ink2);font-size:13px;margin:6px 0}.key i{display:inline-block;width:24px;height:0;border-top:2px solid var(--s1);vertical-align:middle;margin-right:6px}.key i.d{border-top:2px dashed var(--ink)}
#read{font-variant-numeric:tabular-nums;min-height:1.5em}pre{white-space:pre-wrap;font-size:13px;color:var(--ink2)}
pre.data{color:var(--ink);font:13px/1.55 ui-monospace,Consolas,monospace;overflow-x:auto}
</style></head><body>
<h1>@@NAME@@</h1><p>@@SUB@@</p><p class="q">@@META@@</p>@@CLIP@@<p><b>@@OFF@@</b></p>@@NOTES@@

<h2>The whole frame</h2>
<p class="q">@@WHICH@@ Every line as sent, from vertical sync at the top. Brightness is raised so that sync is black and blanking is dark grey. Point at it to read a level; click to show that line below, zoomed in at that spot, or type its number there. The orange box is the zoom area. Arrow keys step through the lines.</p>
<div class="key"><span id="kd"><i></i>picture as measured</span><span><i class="d"></i>picture area in the standard</span></div>
<svg id="frame" tabindex="0" role="img" aria-label="Whole video frame with sync, burst, blanking and picture areas marked"></svg>

<div class="pick"><h2><label for="ln">Line</label></h2><input id="ln" type="number" inputmode="numeric"><button id="up" type="button" aria-label="Previous line" title="Previous line">▲</button><button id="dn" type="button" aria-label="Next line" title="Next line">▼</button><span id="lr" class="q"></span><button id="vb" class="t" type="button" aria-expanded="false" aria-controls="vs">Vectorscope</button></div>
<p id="read" class="q"></p>
<div id="lw"><svg id="wave" role="img" aria-label="Waveform of the selected line in millivolts from blanking"></svg>
<div id="za"><div class="pick"><h2>Zoom</h2><button id="zl" type="button" aria-label="Earlier" title="Earlier">◀</button><button id="zr" type="button" aria-label="Later" title="Later">▶</button><button id="zo" type="button" aria-label="Wider" title="Wider">−</button><button id="zi" type="button" aria-label="Closer" title="Closer">+</button><span id="zt" class="q"></span></div>
<svg id="zoom" role="img" aria-label="The shaded part of the line, enlarged"></svg></div></div>
<div id="vs" hidden><canvas id="vc" width="960" height="960" role="img" aria-label="Vectorscope: colour as an angle, its strength as distance from the middle"></canvas>
<div><div class="pick"><button id="v1" class="t" type="button" aria-pressed="true">This line</button><button id="v2" class="t" type="button" aria-pressed="false">Whole picture</button></div>
<p id="vr"></p><p class="q" id="vh"></p></div></div>

<div class="two"><div><h2>Decoded picture</h2>
<p class="q">Only the standard's picture area, at 4:3. Levels are as measured, not corrected: 0 mV is black and 700 mV is white, so a weak source looks dark.</p>
<img alt="Decoded picture" src="@@PICTURE@@"></div>
<div><h2>Numbers</h2><div class="scroll"><table><tr><th></th><th>Measured</th><th>Standard</th><th>Result</th></tr>@@ROWS@@</table></div>
<p>Lines drawn: @@DRAWN@@</p></div></div>
@@VBI@@
<details><summary>More measurements</summary><pre>@@DETAILS@@</pre></details>
<p class="q" style="margin-top:28px">@@FOOT@@</p>
<script type="module">
const D=@@DATA@@;
const bin=atob("@@WAVE@@"),by=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)by[i]=bin.charCodeAt(i);
// samples in mV, stored as differences along each line
const W=new Int16Array(await new Response(new Blob([by]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer()),NS="http://www.w3.org/2000/svg";
for(let r=0;r<D.rows;r++)for(let i=1,o=r*D.cols;i<D.cols;i++)W[o+i]+=W[o+i-1];
function el(p,n,a,t){const o=document.createElementNS(NS,n);for(const k in a)o.setAttribute(k,a[k]);if(t!=null)o.textContent=t;p.appendChild(o);return o}
const L=58,R=132,T=44,PW=1010,f=document.getElementById("frame"),us=PW/D.H,fieldRows=D.rows/D.per;
const lh=D.aspect*us,PH=fieldRows*lh,X=t=>L+(t-D.x0)*us,Yk=k=>T+(k+D.top)*lh;   // k = lines after vertical sync
f.setAttribute("viewBox",`0 0 ${L+PW+R} ${T+PH+34}`);
el(f,"image",{href:"@@FRAME@@",x:L,y:T,width:PW,height:PH,preserveAspectRatio:"none"});
function brX(a,b,t,y,anchor){const m=(X(a)+X(b))/2;el(f,"path",{class:"ax",d:`M${X(a)} ${T-4}V${y}H${X(b)}V${T-4}`});el(f,"text",{class:"k",x:m,y:y-4,"text-anchor":anchor||"middle"},t)}
brX(0,D.sync,"sync",T-10);
if(D.burst)brX(D.burst[0],D.burst[1],"burst",T-10);
if(D.drawn)brX(D.drawn[0],Math.min(D.drawn[1],D.x0+D.H),"picture "+D.drawn[0].toFixed(2)+"–"+D.drawn[1].toFixed(2)+" µs",T-10);
const xr=L+PW;function brY(a,b,t){a=Math.max(a,-D.top);b=Math.min(b,fieldRows-D.top);el(f,"path",{class:"ax",d:`M${xr+4} ${Yk(a)+1}H${xr+10}V${Yk(b)-1}H${xr+4}`});el(f,"text",{class:"k",x:xr+15,y:(Yk(a)+Yk(b))/2+4},t)}
brY(0,D.vsync,"vertical sync");
if(D.drawn){brY(D.vsync+.6,D.drawn[2],"blanking");brY(D.drawn[2],D.drawn[3]+1,"picture")}
for(let t=0;t<=60;t+=10){el(f,"path",{class:"ax",d:`M${X(t)} ${T+PH}v5`});el(f,"text",{x:X(t),y:T+PH+18,"text-anchor":"middle"},t+(t==60?" µs":""))}
for(let k=0;k<fieldRows-D.top;k+=1){const r=(k+D.top)*D.per,n=D.num[r];if(n%50==0||k==0){el(f,"path",{class:"ax",d:`M${L-5} ${Yk(k)}h5`});el(f,"text",{x:L-8,y:Yk(k)+4,"text-anchor":"end"},(k==0?"line ":"")+n)}}
function rect(a,b,c,d,o){const g={x:X(a),y:Yk(c),width:X(b)-X(a),height:Yk(d+1)-Yk(c),fill:"none"};el(f,"rect",{...g,stroke:"#000","stroke-width":4,"stroke-opacity":.55});el(f,"rect",{...g,...o})}
rect(D.std[0],D.std[1],D.nominal[0],D.nominal[1],{stroke:"#fff","stroke-width":1.5,"stroke-dasharray":"7 5"});
if(D.drawn)rect(D.drawn[0],Math.min(D.drawn[1],D.x0+D.H),D.drawn[2],D.drawn[3],{stroke:"#338ced","stroke-width":2});else document.getElementById("kd").remove();
const mark=el(f,"path",{stroke:"#f2a600","stroke-width":1.5,fill:"none"}),spot=el(f,"g",{"pointer-events":"none"}),tip=el(f,"g",{visibility:"hidden","pointer-events":"none"});
const spots=[["#000",4],["#f2a600",2]].map(([stroke,k])=>el(spot,"rect",{fill:"none",stroke,"stroke-width":k,height:14,rx:2})),dot=el(spot,"circle",{r:4.5,fill:"#f2a600",stroke:"#000","stroke-width":1.5,visibility:"hidden"});   // zoom area and pointer, shown in the picture
const rowY=()=>T+(row+.5)*PH/D.rows;
const tb=el(tip,"rect",{width:190,height:24,rx:4,style:"fill:var(--bg);stroke:var(--line)"}),tt=el(tip,"text",{class:"k",x:8,y:16});
// waveform: the whole line, and beside it the shaded part of it enlarged
const w=document.getElementById("wave"),zs=document.getElementById("zoom");
const T0=r=>D.x0+D.off[r],colAt=t=>Math.max(0,Math.min(D.cols-1,Math.round((t-T0(row))*D.perUs)));
function nice(span,n){const p=10**Math.floor(Math.log10(span/n));for(const k of [1,2,5,10])if(span/(k*p)<=n)return k*p}
function plot(svg,l,width,right,height,id){svg.setAttribute("viewBox",`0 0 ${l+width+right} ${height+30}`);el(el(svg,"clipPath",{id}),"rect",{x:l,y:0,width,height:height+4});
const axes=el(svg,"g",{}),band=el(svg,"rect",{y:14,height:height-14,visibility:"hidden",style:"fill:var(--s1);fill-opacity:.16"}),g=el(svg,"g",{"clip-path":`url(#${id})`}),line=el(g,"path",{fill:"none",style:"stroke:var(--s1)","stroke-width":1.2,"stroke-linejoin":"round"}),dots=el(g,"path",{fill:"none",style:"stroke:var(--s1)","stroke-width":5,"stroke-linecap":"round"}),cur=el(svg,"path",{class:"ax",visibility:"hidden"});
const o={a:0,b:1,lo:0,hi:1,band,cur,x:t=>l+(t-o.a)*width/(o.b-o.a),y:v=>14+(o.hi-v)*(height-14)/(o.hi-o.lo),time:x=>o.a+(x-l)/width*(o.b-o.a),has:x=>x>=l&&x<=l+width,
axes(dt,dv,names){axes.replaceChildren();const n=Math.max(0,-Math.floor(Math.log10(dt)+1e-9));
for(let i=Math.ceil(o.lo/dv-1e-9);i*dv<=o.hi+1e-6;i++){el(axes,"path",{class:"grid",d:`M${l} ${o.y(i*dv)}h${width}`});el(axes,"text",{x:l-8,y:o.y(i*dv)+4,"text-anchor":"end"},i*dv+((i+1)*dv>o.hi+1e-6?" mV":""))}
for(let i=Math.ceil(o.a/dt-1e-9);i*dt<=o.b+1e-9;i++){if(!names)el(axes,"path",{class:"grid",d:`M${o.x(i*dt)} 14V${height}`});el(axes,"text",{x:o.x(i*dt),y:height+18,"text-anchor":"middle"},(i*dt).toFixed(n)+((i+1)*dt>o.b+1e-9?" µs":""))}
for(const [v,t] of [[D.white,"white "+D.white],[0,"blanking 0"],[-D.syncNom,"sync −"+D.syncNom]])if(v>=o.lo&&v<=o.hi){el(axes,"path",{class:"ax",d:`M${l} ${o.y(v)}h${width}`,"stroke-dasharray":"2 4"});if(names)el(axes,"text",{class:"k",x:l+width+8,y:o.y(v)+4},t)}
for(const t of D.std)if(t>=o.a&&t<=o.b)el(axes,"path",{class:"ax",d:`M${o.x(t)} 14V${height}`,"stroke-dasharray":"7 5"});
if(names){el(axes,"text",{x:o.x(D.std[0])+5,y:26},"standard picture start");el(axes,"text",{x:o.x(D.std[1])-5,y:26,"text-anchor":"end"},"end")}},
draw(){const n=row*D.cols,i0=Math.max(0,colAt(o.a)-1),i1=Math.min(D.cols-1,colAt(o.b)+1),few=i1-i0<220;let s="",q="";
for(let i=i0;i<=i1;i++){const p=o.x(T0(row)+i/D.perUs).toFixed(1)+" "+o.y(W[n+i]).toFixed(1);s+=(i>i0?"L":"M")+p;if(few)q+="M"+p+"h0"}line.setAttribute("d",s);dots.setAttribute("d",q)},
point(c){const x=o.x(T0(row)+c/D.perUs);cur.setAttribute("d",`M${x} 14V${height}`);cur.setAttribute("visibility",o.has(x)?"visible":"hidden")}};return o}
const A=plot(w,L,PW,R,330,"cp"),B=plot(zs,58,392,10,330,"cz");Object.assign(A,{a:D.x0,b:D.x0+D.H,lo:-400,hi:1000});A.axes(10,200,true);
let zm=D.burst?(D.burst[0]+D.burst[1])/2:D.drawn?D.drawn[0]+1:D.sync,zw=3.5;      // zoom area: middle and width, us
function drawZoom(){zw=Math.max(.5,Math.min(32,zw));zm=Math.max(A.a+zw/2,Math.min(A.b-zw/2,zm));B.a=zm-zw/2;B.b=zm+zw/2;
let lo=1e9,hi=-1e9;for(let i=colAt(B.a);i<=colAt(B.b);i++){const v=W[row*D.cols+i];if(v<lo)lo=v;if(v>hi)hi=v}const h=Math.max(20,(hi-lo)*.54),m=(lo+hi)/2,dv=Math.max(5,nice(2*h,7));B.lo=Math.floor((m-h)/dv)*dv;B.hi=Math.ceil((m+h)/dv)*dv;
B.axes(nice(zw,7),dv,false);B.draw();A.band.setAttribute("x",A.x(B.a));A.band.setAttribute("width",A.x(B.b)-A.x(B.a));A.band.setAttribute("visibility","visible");
for(const o of spots){o.setAttribute("x",X(B.a));o.setAttribute("width",X(B.b)-X(B.a));o.setAttribute("y",rowY()-7)}
document.getElementById("zt").textContent=`${B.a.toFixed(2)} to ${B.b.toFixed(2)} µs`;document.getElementById("zi").disabled=zw<=.5;document.getElementById("zo").disabled=zw>=32}
for(const [i,g] of [["zl",()=>zm-=zw/2],["zr",()=>zm+=zw/2],["zo",()=>zw*=2],["zi",()=>zw/=2]])document.getElementById(i).addEventListener("click",()=>{unpoint();g();drawZoom()});
const ln=document.getElementById("ln"),rowOf=new Map();D.num.forEach((n,r)=>{if(!rowOf.has(n))rowOf.set(n,r)});
const lo=Math.min(...D.num),hi=Math.max(...D.num);ln.min=lo;ln.max=hi;document.getElementById("lr").textContent="of "+hi;
function step(d){let n=D.num[row];do{n+=d;if(n>hi)n=lo;if(n<lo)n=hi}while(!rowOf.has(n));show(rowOf.get(n))}   // by line number, round the ends
ln.addEventListener("input",()=>{const n=+ln.value;if(ln.value!==""&&rowOf.has(n))show(rowOf.get(n))});
ln.addEventListener("change",()=>{ln.value=D.num[row]});ln.addEventListener("focus",()=>ln.select());
ln.addEventListener("keydown",ev=>{const d={ArrowUp:-1,ArrowDown:1}[ev.key];if(d){ev.preventDefault();step(d)}});
document.getElementById("up").addEventListener("click",()=>step(-1));document.getElementById("dn").addEventListener("click",()=>step(1));
let row=D.mid,vecDraw=null,vecAll=false;const read=document.getElementById("read"),idle="Dotted lines: nominal levels. Dashed: where the standard's picture starts and ends. Point at a curve to read it. Click or drag on the line to move the zoom area.";
function show(r){row=Math.max(0,Math.min(D.rows-1,r));A.draw();drawZoom();if(+ln.value!==D.num[row])ln.value=D.num[row];const y=rowY();mark.setAttribute("d",`M${L-14} ${y-4}l8 4l-8 4zM${L} ${y}H${L+PW}`);unpoint();if(vecDraw&&!vecAll)vecDraw()}
function at(s,ev){const p=new DOMPoint(ev.clientX,ev.clientY).matrixTransform(s.getScreenCTM().inverse());return{x:p.x,y:p.y,c:Math.floor((p.x-L)/us*D.perUs),r:Math.floor((p.y-T)/PH*D.rows)}}
const txt=(r,c)=>`${W[r*D.cols+c]} mV · line ${D.num[r]} · ${(T0(r)+c/D.perUs).toFixed(2)} µs`;
f.addEventListener("pointermove",ev=>{const p=at(f,ev);if(p.c<0||p.c>=D.cols||p.r<0||p.r>=D.rows){tip.setAttribute("visibility","hidden");return}
tt.textContent=txt(p.r,p.c);tb.setAttribute("width",tt.getComputedTextLength()+16);tip.setAttribute("transform",`translate(${Math.min(p.x+12,L+PW-180)} ${Math.max(p.y-32,2)})`);tip.setAttribute("visibility","visible")});
f.addEventListener("pointerleave",()=>tip.setAttribute("visibility","hidden"));
f.addEventListener("click",ev=>{const p=at(f,ev);if(p.r>=0&&p.r<D.rows&&p.c>=0&&p.c<D.cols){zm=D.x0+(p.x-L)/us;show(p.r)}});
f.addEventListener("keydown",ev=>{const d={ArrowUp:-1,ArrowDown:1,PageUp:-20,PageDown:20}[ev.key];if(d){ev.preventDefault();for(let i=Math.abs(d);i--;)step(Math.sign(d))}});
function unpoint(){for(const o of [A,B])o.cur.setAttribute("visibility","hidden");dot.setAttribute("visibility","hidden");read.textContent=idle}
function point(o,x){if(!o.has(x)){unpoint();return}const c=colAt(o.time(x));A.point(c);B.point(c);dot.setAttribute("cx",X(T0(row)+c/D.perUs));dot.setAttribute("cy",rowY());dot.setAttribute("visibility","visible");read.textContent=txt(row,c)}
let held=false;const move=x=>{zm=A.time(x);drawZoom()};
w.addEventListener("pointerdown",ev=>{const p=at(w,ev);if(ev.button||!A.has(p.x))return;held=true;w.setPointerCapture(ev.pointerId);move(p.x);point(A,p.x)});
w.addEventListener("pointermove",ev=>{const x=at(w,ev).x;if(held)move(x);point(A,x)});
for(const k of ["pointerup","pointercancel"])w.addEventListener(k,()=>held=false);
zs.addEventListener("pointermove",ev=>point(B,at(zs,ev).x));
for(const o of [w,zs])o.addEventListener("pointerleave",()=>{if(!held)unpoint()});
// vectorscope: the same decoder as the picture (two passes of one carrier period), worked out from the samples in the page
const vb=document.getElementById("vb"),vs=document.getElementById("vs");
if(!D.vec)vb.remove();else{
const vc=document.getElementById("vc"),g=vc.getContext("2d"),N=960,M=N/2,FS=480,px=v=>v/FS*M,cache=new Map(),per=D.perUs/D.carrier,m0=Math.floor(per),m=m0-(m0%2?0:1),e=(per-m)/2,h=(m+1)/2;
const lp=a=>{for(let p=0;p<2;p++){const o=new Float32Array(a.length);for(let i=h;i<a.length-h;i++){let s=e*(a[i-h]+a[i+h]);for(let j=1-h;j<h;j++)s+=a[i+j];o[i]=s/per}a=o}return a};
const col=t=>Math.round((t-D.x0)*D.perUs),A0=col(D.std[0]),A1=Math.min(D.cols-14,col(D.std[1])),B0=col(D.burst[0]),B1=col(D.burst[1]),C0=col(D.burst[0]+.4),C1=col(D.burst[1]-.4);
function vec(r){if(cache.has(r))return cache.get(r);const [sw,k]=D.vec[r];let out=null;if(k){const n=D.cols,s=Float32Array.from(W.subarray(r*n,r*n+n)),dc=lp(s);let I=new Float32Array(n),Q=new Float32Array(n);
for(let i=0;i<n;i++){const a=2*Math.PI*D.carrier*i/D.perUs,x=2*(s[i]-dc[i]);I[i]=x*Math.cos(a);Q[i]=-x*Math.sin(a)}I=lp(I);Q=lp(Q);
let bi=0,bq=0;for(let i=C0;i<C1;i++){bi+=I[i];bq+=Q[i]}const amp=Math.hypot(bi,bq)/(C1-C0)*Math.abs(k),th=Math.atan2(bq*k,bi*k)-(D.pal?(sw>0?1:3)*Math.PI/4:Math.PI/2),c=Math.cos(th),d=Math.sin(th),K=Math.abs(k),U=new Float32Array(n),V=new Float32Array(n);
for(let i=0;i<n;i++){U[i]=-(Q[i]*c-I[i]*d)*K;V[i]=(I[i]*c+Q[i]*d)*K*sw}out={U,V,amp}}cache.set(r,out);return out}
const sat=D.white-D.setup,targets=[["R",1,0,0],["Mg",1,0,1],["B",0,0,1],["Cy",0,1,1],["G",0,1,0],["Yl",1,1,0]].map(([n,R,G,B])=>{const y=.299*R+.587*G+.114*B;return[n,.493*(B-y)*sat*.75,.877*(R-y)*sat*.75]});
const bn=D.pal?[-150*Math.SQRT1_2,150*Math.SQRT1_2]:[-D.syncNom/2,0];
function graticule(){g.globalAlpha=1;g.fillStyle="#0c100d";g.fillRect(0,0,N,N);g.strokeStyle="#3d4a40";g.lineWidth=2;for(const v of [100,200,300,400]){g.beginPath();g.arc(M,M,px(v),0,7);g.stroke()}
g.beginPath();g.moveTo(0,M);g.lineTo(N,M);g.moveTo(M,0);g.lineTo(M,N);g.stroke();g.fillStyle="#8b9a8f";g.font="22px system-ui,sans-serif";g.textAlign="left";g.fillText("U",N-26,M-12);g.fillText("V",M+12,28);for(const v of [200,400])g.fillText(v+(v==400?" mV":""),M+px(v)*.7071+6,M+px(v)*.7071+22)}
function marks(){g.globalAlpha=1;g.lineWidth=2.5;g.strokeStyle="#e8eee9";g.fillStyle="#e8eee9";g.font="600 24px system-ui,sans-serif";g.textAlign="center";
for(const [n,u,v] of targets){const x=M+px(u),y=M-px(v),l=Math.hypot(u,v);g.strokeRect(x-17,y-17,34,34);g.fillText(n,x+u/l*78,y-v/l*78+8)}
g.beginPath();g.moveTo(M,M);g.setLineDash([6,6]);g.lineTo(M+px(bn[0]),M-px(bn[1]));g.stroke();g.setLineDash([]);const l=Math.hypot(...bn);g.fillText("burst",M+px(bn[0])+bn[0]/l*44,M-px(bn[1])-bn[1]/l*24+(D.pal?0:-16))}
const vr=document.getElementById("vr"),vh=document.getElementById("vh");let info="";
vh.textContent="Angle is the colour, distance from the middle is its strength. Boxes: 75 % colour bars in the standard"+(D.setup?", with black setup":"")+"; dashed: its burst. Every line is turned so that its own burst points there, so an error in the burst's phase shows as all colours turned."+(D.pal?" The PAL switch is undone: all lines fall on the same boxes.":"")+" Strength is as measured, not corrected.";
vecDraw=()=>{if(vs.hidden)return;graticule();
if(!vecAll){const z=vec(row);if(z){g.lineWidth=2;g.lineJoin="round";g.strokeStyle="#4be37d";for(const [a,b] of [[B0-6,B1+6],[A0,A1]]){g.globalAlpha=.55;g.beginPath();for(let i=a;i<b;i++)g.lineTo(M+px(z.U[i]),M-px(z.V[i]));g.stroke();g.globalAlpha=.9;g.fillStyle="#a9ffc4";for(let i=a;i<b;i++)g.fillRect(M+px(z.U[i])-1.5,M-px(z.V[i])-1.5,3,3)}}
info=z?`Line ${D.num[row]}: burst ${Math.round(2*z.amp)} mV peak to peak.`:`Line ${D.num[row]} has no usable burst, so its colours have no reference.`}
else{const S=480,H=new Uint32Array(S*S);let n=0,sum=0;const lim=D.nominal;for(let r=0;r<D.rows;r++){const k=Math.floor(r/D.per)-D.top;if(k<lim[0]||k>lim[1])continue;const z=vec(r);if(!z)continue;n++;sum+=z.amp;
for(const [a,b] of [[B0,B1],[A0,A1]])for(let i=a;i<b;i++){const x=S/2+z.U[i]/FS*S/2|0,y=S/2-z.V[i]/FS*S/2|0;if(x>=0&&y>=0&&x<S&&y<S)H[y*S+x]++}}
let top=1;for(const v of H)if(v>top)top=v;const q=Math.log(1+Math.min(top,400));for(let i=0;i<S*S;i++)if(H[i]){g.globalAlpha=Math.min(1,.18+.82*Math.log(1+H[i])/q);g.fillStyle=H[i]>60?"#c9ffd9":"#4be37d";g.fillRect(i%S*2,(i/S|0)*2,2,2)}
info=n?`${n} lines of one frame. Burst ${Math.round(2*sum/n)} mV peak to peak on average.`:"No line has a usable burst."}
marks();vr.textContent=info};
vb.addEventListener("click",()=>{vs.hidden=!vs.hidden;vb.setAttribute("aria-expanded",!vs.hidden);vecDraw()});
const mode=v=>{vecAll=v;document.getElementById("v1").setAttribute("aria-pressed",!v);document.getElementById("v2").setAttribute("aria-pressed",v);vecDraw()};
document.getElementById("v1").addEventListener("click",()=>mode(false));document.getElementById("v2").addEventListener("click",()=>mode(true));
vc.addEventListener("pointermove",ev=>{const b=vc.getBoundingClientRect(),u=((ev.clientX-b.left)/b.width*2-1)*FS,v=(1-(ev.clientY-b.top)/b.height*2)*FS;vr.textContent=info+` Pointer: ${Math.round(Math.hypot(u,v))} mV from the middle, ${Math.round((Math.atan2(v,u)*180/Math.PI+360)%360)}°.`});
vc.addEventListener("pointerleave",()=>vr.textContent=info)}
show(row);
</script></body></html>
"""
