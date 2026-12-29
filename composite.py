#!/usr/bin/env python3
"""Capture composite video with a Siglent SDS824X HD and report timing, levels and picture position.

  composite.py capture nes-pal --trigger PAL     set up scope, capture 200 ms, restore, report
  composite.py live                              the picture in a window, about once a second
  composite.py read nes-pal                      read what a stopped scope already holds
  composite.py report captures/nes-pal.npz       report again (also takes a scope CSV)
  composite.py html captures/nes-pal.npz         page with the whole frame, waveforms and numbers
  composite.py lines captures/nes-pal.npz 20-30  per-line numbers
  composite.py table captures/*.npz              sources side by side
"""
import re
import argparse
import contextlib
import datetime
import io
import json
import os
import sys

import numpy as np

import analyse as A
import scope
import ttx
from version import NAME, VERSION


SETTINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")


def settings():
    """Optional defaults: {"host": "...", "termination": "..."}; see README."""
    if not os.path.exists(SETTINGS):
        return {}
    with open(SETTINGS) as f:
        return json.load(f)


def clipped(raw):
    """Samples at the ends of the scope's range; 0 for less than 0.01 %, a few noise peaks."""
    n = int(np.count_nonzero(raw >= scope.LIMIT) + np.count_nonzero(raw <= -scope.LIMIT))
    return n if n > 1e-4 * len(raw) else 0


def load(path):
    if path.lower().endswith(".csv"):
        rows = open(path).read().splitlines()
        k = next(i for i, l in enumerate(rows) if l.startswith("Second")) + 1
        d = np.loadtxt(rows[k:], delimiter=",", usecols=(0, 1))
        return d[:, 1], (d[-1, 0] - d[0, 0]) / (len(d) - 1), dict(source=os.path.basename(path), notes="scope CSV")
    z = np.load(path)
    m = json.loads(str(z["meta"]))
    raw = z["raw"]
    m["clipped"] = clipped(raw)                  # counted again: up to 1.1.0 the saved number was too low
    return raw.astype(np.float32) * m["gain"] + m["offset"], m["dt"], m


def draw(head, rows):
    """Print a boxed table; first column left, the rest as given."""
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    bar = lambda a, b, c: print(a + b.join("─" * (x + 2) for x in w) + c)
    line = lambda r: print("│" + "│".join(f" {c:<{x}} " for c, x in zip(r, w)) + "│")
    bar("┌", "┬", "┐")
    line(head)
    for r in rows:
        bar("├", "┼", "┤")
        line(r)
    bar("└", "┴", "┘")


def data_text(r, kinds=("WSS", "VPS", "PDC", "CGMS-A", "teletext", "closed captions")):
    """Decoded teletext, captions, WSS, VPS and PDC, repeats left out."""
    out, seen = [], set()
    for kind in kinds:
        it = [d for d in r["data"] if d["kind"] == kind]
        if not it:
            continue
        lines = A.ranges({d["line"] for d in it})
        bad = sum(d["errors"] for d in it)
        out.append(f"\n{kind} on line{'s' if len(set(d['line'] for d in it)) > 1 else ''} {lines}: "
                   f"{np.median([d['level_mV'] for d in it]):.0f} mV, " + (f"{bad} errors" if bad else "no errors"))
        if kind == "closed captions":
            for n in sorted({d["line"] for d in it}):
                s = [d["text"] for d in it if d["line"] == n]
                k = 1
                while k < len(s):                      # control codes are sent twice: show them once
                    if s[k] == s[k - 1] and re.match(r"\[1[0-9A-F] ", s[k]):
                        del s[k]
                    k += 1
                s = "(empty)" if set(s) == {"(empty)"} else "".join(x for x in s if x != "(empty)")
                out.append(f"  line {n}: {s}")
            continue
        for d in it:
            key = (kind, d["title"], d["text"])
            if key not in seen:
                seen.add(key)
                out.append(f"  {d['line']:>3d}  {d['title']}: {d['text']}")
    return out


def report(path, data=None):
    if data is None:
        v, dt, m = load(path)
        r, _ = A.analyse(v, dt)
    else:
        v, dt, m, r, _ = data
    print(f"\n{m['source']}   {m.get('time', '')}  {m.get('notes', '')}")
    if "termination" in m:
        print(f"termination {m['termination']}, probe x{m['probe']:g}, trigger {m.get('trigger')}")
    if m.get("clipped"):
        print(f"WARNING: {m['clipped'] / len(v):.2%} of the samples cut off by the scope's voltage range: levels are not valid")
    print(f"{r['standard']} timing, {r['colour'] if 'colour' in r else 'burst found, type not determined'}; "
          f"{r['lines_measured']} lines measured\n")
    for w in r["warnings"]:
        print("WARNING:", w)
    for w in r["notes"]:
        print("Note:", w)
    draw([m["source"], "Measured", "Standard", "Result"], A.checks(r))
    print("Lines drawn: " + "; ".join(f"field {k}: {f['always']}" for k, f in r["drawn"].items()))
    for t in data_text(r):
        print(t)
    if sys.stdout.isatty() and "NO_COLOR" not in os.environ:
        for t in ttx.to_ansi(ttx.pages(r["data"])):
            print(t)
    print()
    if "lines_per_field" in r:
        print("lines in each field:", ", ".join(f"{x:g}" for x in r["lines_per_field"]))
    if "broad_us" in r:
        print("vertical sync: broad pulses", r["broad_count"], "of", ", ".join(f"{x:.2f}" for x in r["broad_us"]),
              "us; equalising pulses", r["equalising"])
    if "jitter_rms_ns" in r:
        print(f"line jitter {r['jitter_rms_ns']:.1f} ns rms, {r['jitter_pp_ns']:.0f} ns p-p")
    if "cycles_per_line" in r:
        print(f"subcarrier cycles per line {r['cycles_per_line']:.4f}", end="")
        print(f", burst phase step {r['burst_step_deg']:+.1f} deg/line" if "burst_step_deg" in r else
              f", burst swing {r['burst_swing_deg']:.1f} deg (90)" if r.get("pal") else "")
        print(f"burst {r['burst_start_us']:.2f}..{r['burst_end_us']:.2f} us, sits {r['burst_dc_mV']:+.0f} mV from "
              f"blanking; lines without burst: {r['lines_without_burst']}")
    print(f"blanking at {r['blank_V'] * 1e3:.0f} mV absolute, wanders {r['blank_wander_mV']:.0f} mV, measured {r['blank_from']}"
          + (f" (just after sync it is {r['porch_offset_mV']:+.0f} mV)" if "porch_offset_mV" in r else "") + "; "
          f"noise {r['noise_mV_rms']:.1f} mV rms")
    if "content_first_us" in r:
        print(f"composite peaks {r['composite_min_mV']:.0f}..{r['composite_max_mV']:.0f} mV from blanking")
        print(f"visible content {r['content_first_us']:.2f}..{r['content_last_us']:.2f} us "
              f"(median line {r['content_start_median_us']:.2f}..{r['content_stop_median_us']:.2f}), "
              + (f"then {r['front_porch_us']:.2f} us to the next sync" if r["front_porch_us"] > .03 else
                 "straight into the next sync: no front porch"))
    print("lines with visible content (differs from blanking by more than "
          f"{r['content_threshold_mV']:.0f} mV; black at blanking level cannot be seen):")
    for k, f in r["drawn"].items():
        some = "" if f["sometimes"] == "none" else f"; only in some fields: {f['sometimes']}"
        print(f"  field {k}: {f['always']}  = {f['count']} lines{some}")
    if not path.lower().endswith(".csv"):
        json.dump(r, open(os.path.splitext(path)[0] + ".json", "w"), indent=1)
    return r


def no_video(path, why):
    """What to say when the record holds no composite video."""
    v, _, m = load(path)
    lo, hi = np.percentile(v[::7], [1, 99])
    print(f"\n{os.path.basename(path)}: no composite video found ({why}).\n"
          f"The signal is between {lo:.2f} and {hi:.2f} V, probe x{m.get('probe', 1):g}. Composite video is about 1 V from "
          "lowest to highest.\nCheck that the source is on, that the cable is in the right channel (--channel) and that the "
          "probe factor is right.", file=sys.stderr)


def each(work, files):
    """Run work on every file; a file without video does not stop the others."""
    bad = 0
    for f in files:
        try:
            work(f)
        except A.NoVideo as e:
            no_video(f, e)
            bad = 1
    if bad:
        sys.exit(1)


def html(path):
    """Write a self-contained page next to the capture, and print the usual report."""
    import page
    v, dt, m = load(path)
    r, t = A.analyse(v, dt)
    data = (v, dt, m, r, t)
    report(path, data)
    out = os.path.splitext(path)[0] + ".html" if not path.lower().endswith(".csv") else None
    if out is None or "frames" not in t:
        print("no whole frame in this record: no HTML page")
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report(path, data)
    page.write(out, v, dt, m, r, t, A.checks(r), buf.getvalue().split("\n\n")[-1],
               "\n".join(data_text(r, ("WSS", "VPS", "PDC", "CGMS-A", "closed captions"))).strip(),
               "\n".join(data_text(r, ("teletext",))).strip())
    print(f"\npage: {os.path.abspath(out)}")


def save(name, raw, meta, args):
    os.makedirs(args.dir, exist_ok=True)
    path = os.path.join(args.dir, name + ".npz")
    if os.path.exists(path) and not args.force:
        sys.exit(f"{path} exists: use another name or --force")
    meta.update(source=name, time=datetime.datetime.now().isoformat(timespec="seconds"), notes=args.notes,
                termination=args.termination, clipped=clipped(raw))
    np.savez_compressed(path, raw=raw, meta=json.dumps(meta))
    print(f"saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    return path


def wait_enter():
    """Hold the capture until Enter. Keys pressed while the scope was being set up do not count."""
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (ImportError, OSError, ValueError):
        pass
    except Exception as e:                       # termios.error: the input is not a terminal
        if type(e).__name__ != "error":
            raise
    print("Scope ready. Press Enter at the moment to capture (Ctrl-C stops).", flush=True)
    if not sys.stdin.readline():
        raise KeyboardInterrupt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"{NAME} {VERSION}")
    conf = settings()
    sub = ap.add_subparsers(dest="what", required=True)
    for c in ("capture", "read"):
        p = sub.add_parser(c)
        p.add_argument("name")
        p.add_argument("--host", default=conf.get("host"), help="scope address (or set it in settings.json)")
        p.add_argument("--port", type=int, default=5025)
        p.add_argument("--channel", type=int, default=1)
        p.add_argument("--notes", default="")
        p.add_argument("--termination", default=conf.get("termination", "not stated"),
                       help="how the signal is terminated and probed; stored with the capture")
        p.add_argument("--dir", default="captures")
        p.add_argument("--force", action="store_true")
        if c == "capture":
            p.add_argument("--trigger", choices=("PAL", "NTSC", "free"), default="free")
            p.add_argument("--wait", action="store_true", help="set the scope up, then capture when you press Enter")
    p = sub.add_parser("live", help="the picture in a window, about once a second",
                       description="space: hold the picture, s: full capture, p: save the picture, q: quit")
    p.add_argument("--host", default=conf.get("host"), help="scope address (or set it in settings.json)")
    p.add_argument("--port", type=int, default=5025)
    p.add_argument("--channel", type=int, default=1)
    p.add_argument("--dir", default="captures", help="where s and p save")
    p.add_argument("--restore", action="store_true", help="put back the scope's settings after a live view that did not end well")
    p = sub.add_parser("report"); p.add_argument("files", nargs="+")
    p = sub.add_parser("html"); p.add_argument("files", nargs="+")
    p = sub.add_parser("table"); p.add_argument("files", nargs="+")
    p.add_argument("--columns", type=int, default=4, help="sources side by side")
    p = sub.add_parser("lines"); p.add_argument("file"); p.add_argument("which", nargs="?", default="1-625")
    a = ap.parse_args()
    missing = [f for f in getattr(a, "files", [getattr(a, "file", None)]) if f and not os.path.isfile(f)]
    if missing:
        sys.exit("file not found: " + ", ".join(missing))
    if a.what in ("capture", "read", "live") and not a.host:
        sys.exit('give the scope\'s address with --host, or put {"host": "..."} in settings.json')
    if a.what == "live":
        import live
        try:
            sys.exit(live.run(a))
        except OSError as e:
            sys.exit(f"no connection to the scope at {a.host}: {e}")
    if a.what in ("capture", "read"):
        if os.path.exists(os.path.join(a.dir, a.name + ".npz")) and not a.force:
            sys.exit("that name is already captured: use another name or --force")
        try:
            sc = scope.Scope(a.host, a.port)
        except OSError as e:
            sys.exit(f"no connection to the scope at {a.host}: {e}")
        try:
            model, firmware = scope.identify(sc)
            print(f"{model}, firmware {firmware}")
            if model not in scope.TESTED:
                print(f"WARNING: only tested on {', '.join(scope.TESTED)}. Check levels and timing against the "
                      "scope's own screen, and that your settings come back.")
            prog = lambda g, t: print(f"  {g / 1e6:.1f} of {t / 1e6:.1f} Mpts", flush=True)
            if a.what == "capture":
                raw, meta = scope.capture_frames(sc, a.channel, a.trigger, progress=prog, ready=wait_enter if a.wait else None)
            else:
                if sc.ask(":TRIGger:STATus?").lower() != "stop":
                    sys.exit("the scope is running: stop it first")
                raw, meta = scope.read_waveform(sc, a.channel, prog)
        except KeyboardInterrupt:
            sys.exit("\nstopped: nothing saved")
        finally:
            sc.close()
        meta.update(model=model, firmware=firmware, version=VERSION)
        each(html, [save(a.name, raw, meta, a)])
    elif a.what == "report":
        each(report, a.files)
    elif a.what == "html":
        each(html, a.files)
    elif a.what == "lines":
        v, dt, _ = load(a.file)
        try:
            _, t = A.analyse(v, dt)
        except A.NoVideo as e:
            no_video(a.file, e)
            sys.exit(1)
        lo, _, hi = a.which.partition("-")
        lo, hi = int(lo), int(hi or lo)
        print("field line  sync us  sync mV  burst mV  phase  start us  stop us  luma min..max mV")
        for i in np.flatnonzero((t["line"] >= lo) & (t["line"] <= hi)):
            print(f"{t['field'][i]:5d} {t['line'][i]:4d} {t['sync'][i]:8.3f} {t['sync_mV'][i]:8.1f}"
                  f" {t['burst'][i]:9.1f} {t['phase'][i]:6.0f} {t['start'][i]:9.2f} {t['stop'][i]:8.2f}"
                  f" {t['luma_min'][i]:8.0f}..{t['luma_max'][i]:.0f}  {t['kind'][i]}")
    else:
        got = []
        for f in a.files:
            try:
                v, dt, m = load(f)
                r, _ = A.analyse(v, dt)
            except Exception as e:
                print(f"{os.path.basename(f)}: failed: {e}")
                continue
            c = {n: x + ("" if q in ("ok", "") else f" ({q})") for n, x, _, q in A.checks(r)}
            c["timing"], c["colour"] = r["standard"], r.get("colour", "?")
            for k, d in r["drawn"].items():
                c[f"lines drawn, field {k}"] = d["always"]
            got.append((m["source"], c))
        names = ["timing", "colour"]
        for _, c in got:
            names += [n for n in c if n not in names]
        for i in range(0, len(got), a.columns):          # a few sources side by side, then the next few
            part = got[i:i + a.columns]
            draw([""] + [n for n, _ in part], [[n] + [c.get(n, "-") for _, c in part] for n in names])


if __name__ == "__main__":
    main()
