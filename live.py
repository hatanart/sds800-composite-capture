"""Live view: about one or two whole frames a second in a window. Started with: composite.py live

The scope is asked for data only when it has stopped, one request at a time, and a transfer is never cut short.
Its settings are written to a file first, and put back at the end. If that failed: composite.py live --restore"""
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import picture
import scope

HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = os.path.join(HERE, "scope-settings.json")            # exists only while the scope has our settings
WAVE = [":WAVeform:SOURce", ":WAVeform:STARt", ":WAVeform:POINt", ":WAVeform:INTerval", ":WAVeform:WIDTh"]
RATIO = 4 / 3 * 1.1                                         # width to height of a whole frame, blanking included
REST = .05                                                  # seconds between requests while waiting


class Feed:
    """Frames from the scope: setup(), then volts() again and again, then restore()."""

    def __init__(self, host, port, channel):
        self.sc, self.ch = scope.Scope(host, port, timeout=10), channel

    def setup(self):
        ask, cmd = self.sc.ask, self.sc.cmd
        model = scope.identify(self.sc)[0]
        if model not in scope.TESTED:
            print(f"WARNING: only tested on {', '.join(scope.TESTED)}, this is {model}. Check that your settings come back.", flush=True)
        ch = f":CHANnel{self.ch}:"                          # put back in reverse order: the offset's range depends on V/div
        if os.path.exists(KEEP):
            raise RuntimeError("the scope still has settings from a live view that did not end well: run composite.py live --restore")
        old = dict(saved={q: ask(q + "?") for q in [ch + "SWITch"] + scope.SETUP + [ch + "BWLimit", ch + "OFFSet", ch + "SCALe"]}, level=ask(scope.LEVEL + "?"),
                   mode=ask(":TRIGger:MODE?"), was=ask(":TRIGger:STATus?"), wave={q: ask(q + "?") for q in WAVE})
        with open(KEEP, "w") as f:
            json.dump(old, f, indent=1)
        if old["was"].lower() == "stop":                    # memory depth is ignored while stopped
            cmd(":TRIGger:MODE AUTO"); cmd(":TRIGger:RUN"); time.sleep(.5)
        for c, s in ((ch + "SWITch ON", .1), (ch + "BWLimit 20M", .1), (ch + "SCALe 2.00E-01", .1), (":TIMebase:SCALe 5.00E-03", .1), (":TIMebase:DELay 0.00E+00", .5),
                     (":ACQuire:MMANagement FMDepth", .4), (":ACQuire:MDEPth 1M", .6)):
            cmd(c); time.sleep(s)
        rate = float(ask(":ACQuire:SRATe?"))
        if rate < 12e6:
            raise RuntimeError(f"scope chose {rate / 1e6:g} MSa/s, too slow for colour")
        scope.fit(self.sc, self.ch)                         # moves the offset if the signal would be cut off
        self.fs, self.n = rate / 1e6, int(41.2e-3 * rate)   # a little over one frame
        for c in (f":WAVeform:SOURce C{self.ch}", ":WAVeform:WIDTh BYTE", ":WAVeform:INTerval 1", ":WAVeform:STARt 0", f":WAVeform:POINt {self.n}"):
            cmd(c); time.sleep(.02)

    def volts(self):
        ask, cmd = self.sc.ask, self.sc.cmd
        cmd(":TRIGger:MODE SINGle"); time.sleep(.15)
        cmd(":TRIGger:MODE FTRIG"); time.sleep(.1)
        end = time.time() + 4
        while ask(":TRIGger:STATus?").lower() != "stop":
            if time.time() > end:
                raise TimeoutError("the scope did not finish recording")
            time.sleep(REST)
        p = scope.parse_preamble(self.sc.block(":WAVeform:PREamble?"))      # each time: the user may turn V/div
        d = np.frombuffer(self.sc.block(":WAVeform:DATA?"), np.int8)
        if len(d) < .95 * self.n:
            raise IOError(f"the scope sent {len(d)} samples instead of {self.n}")
        return (d * (256 / p["code_per_div"] * p["vdiv"]) - p["voffset"]) * p["probe"], bool((abs(d.astype(int)) >= 127).mean() > 1e-4)

    def restore(self):
        with open(KEEP) as f:
            old = json.load(f)
        for q, v in old["wave"].items():
            self.sc.cmd(f"{q} {v}")
        scope.restore(self.sc, old["saved"], old["level"], old["mode"], old["was"])
        if all(self.sc.ask(q + "?") == v for q, v in old["saved"].items()):
            os.remove(KEEP)
            return True
        return False

    def close(self):
        self.sc.close()


class Worker(threading.Thread):
    """Owns the scope. Everything the window wants goes through `todo`; pictures come back through `out`."""

    def __init__(self, a):
        super().__init__()
        self.a, self.stop, self.hold = a, threading.Event(), threading.Event()
        self.todo, self.out, self.ok = queue.Queue(), queue.Queue(2), True

    def say(self, **k):
        try:
            self.out.put(k, timeout=1)
        except queue.Full:
            pass

    def run(self):
        while not self.stop.is_set():
            feed = None
            try:
                feed = Feed(self.a.host, self.a.port, self.a.channel)
                feed.setup()
                self.show(feed)
            except Exception as e:
                self.ok = False
                self.say(error=f"{e}")
                self.stop.set()
            finally:
                if feed and os.path.exists(KEEP):
                    self.back(feed)
                elif feed:
                    feed.close()
            if self.todo.qsize() and self.ok:
                self.todo.get()
                self.full()
                self.stop.clear()
                if self.closing: break
            else:
                break

    closing = False

    def back(self, feed):
        for again in range(2):
            try:
                if again:                                   # once more, on a fresh connection
                    time.sleep(2)
                    feed = Feed(self.a.host, self.a.port, self.a.channel)
                if feed.restore():
                    return
            except Exception as e:
                print(f"restoring the scope failed: {e}", flush=True)
            finally:
                feed.close()
        self.ok = False
        print("THE SCOPE STILL HAS THE LIVE VIEW'S SETTINGS. Run: composite.py live --restore", flush=True)

    def show(self, feed):
        """Decode one picture while the scope records the next: no extra load on the scope."""
        last, job, fitted = None, None, 0
        with ThreadPoolExecutor(1) as pool:
            while not self.stop.is_set() and not self.todo.qsize():
                if self.hold.is_set():
                    time.sleep(.1); continue
                v, clipped = feed.volts()
                if clipped and time.time() - fitted > 10:   # another source, or V/div was turned
                    scope.fit(feed.sc, feed.ch); fitted = time.time(); last = None
                    continue
                now = time.time(); rate = 1 / (now - last) if last else None; last = now
                if job: job.result()                        # never more than one waiting
                job = pool.submit(self.draw, v, feed.fs, clipped, rate)
            if job: job.result()

    def draw(self, v, fs, clipped, rate):
        try:
            p, i = picture.frame(v, fs)
            text = picture.words(i) + (" · CUT OFF by the scope's voltage range" if clipped else "")
        except ValueError as e:
            p, text = None, f"{e}: {np.ptp(v) * 1e3:.0f} mV peak to peak on channel {self.a.channel}"
        if not self.hold.is_set():
            self.say(picture=p, text=text, rate=rate)

    def full(self):
        name = time.strftime("live-%Y%m%d-%H%M%S")
        self.say(text=f"full capture {name} ...")
        r = subprocess.run([sys.executable, os.path.join(HERE, "composite.py"), "capture", name, "--host", self.a.host, "--port", str(self.a.port),
                            "--channel", str(self.a.channel), "--dir", self.a.dir])
        self.say(text=f"saved {os.path.join(self.a.dir, name)}.html" if r.returncode == 0 else "the full capture failed: see the terminal")


def window(root, work):
    import tkinter as tk
    from PIL import Image, ImageTk
    root.title("composite live"); root.configure(bg="#191919")
    high = min(760, root.winfo_screenheight() - 120)        # room for the title bar and the desktop's own panels
    wide = min(960, root.winfo_screenwidth() - 40, int((high - 90) * RATIO)); root.geometry(f"{wide}x{high}")
    pic = tk.Label(root, bg="#191919", bd=0, highlightthickness=0, anchor="n"); info = tk.Label(root, bg="#191919", fg="#efefef", anchor="w", justify="left", font=("TkDefaultFont", 11), wraplength=940)
    foot = tk.Label(root, bg="#191919", fg="#9c9c9c", anchor="w", text="space: hold   s: full capture   p: save picture   q: quit")
    foot.pack(side="bottom", fill="x", padx=10, pady=(0, 8)); info.pack(side="bottom", fill="x", padx=10, pady=4); pic.pack(fill="both", expand=True)
    root.last, root.fitted = None, False

    def draw():
        if root.last is None: return
        w, h = max(80, pic.winfo_width()), max(60, pic.winfo_height())
        w = min(w, int(h * RATIO)); h = min(h, int(w / RATIO))
        root.photo = ImageTk.PhotoImage(root.last.resize((w, h), Image.BILINEAR)); pic.configure(image=root.photo)

    def look():
        try:
            while True:
                m, fit = work.out.get_nowait(), False
                if m.get("picture") is not None:
                    root.last = Image.fromarray(m["picture"]); draw()
                    fit = not root.fitted
                if "error" in m:
                    info.configure(text="Stopped: " + m["error"], fg="#eb6263")
                elif "text" in m:
                    info.configure(text=m["text"] + (f" · {m['rate']:.1f} pictures/s" if m.get("rate") else ""))
                if fit and m.get("rate"):                   # once, with the text in place: no empty space round the picture
                    root.fitted = True; root.update_idletasks()
                    if (root.winfo_width(), root.winfo_height()) == (wide, high):        # not if the user has changed it
                        root.geometry(f"{wide}x{min(high, int(wide / RATIO) + high - pic.winfo_height())}")
        except queue.Empty:
            pass
        if work.closing and not work.is_alive():
            root.destroy(); return
        root.after(40, look)

    def leave(*_):
        if not work.closing:
            work.closing = True; work.stop.set()
            info.configure(text="putting the scope's settings back ...")

    def key(ev):
        k = ev.keysym
        if k in ("q", "Escape"): leave()
        elif k == "space":
            (work.hold.clear if work.hold.is_set() else work.hold.set)()
            root.title("composite live" + (" - HELD" if work.hold.is_set() else ""))
        elif k == "s" and not work.todo.qsize(): work.todo.put("full")
        elif k == "p" and root.last is not None:
            os.makedirs(work.a.dir, exist_ok=True); name = os.path.join(work.a.dir, time.strftime("picture-%Y%m%d-%H%M%S.png")); root.last.resize((1170, 798)).save(name); info.configure(text="saved " + name)
    root.bind("<Key>", key); root.protocol("WM_DELETE_WINDOW", leave); pic.bind("<Configure>", lambda e: (info.configure(wraplength=max(200, e.width - 24)), draw()))
    for g in (signal.SIGINT, signal.SIGTERM):
        signal.signal(g, leave)
    look(); root.mainloop()


def run(a):
    """a: host, port, channel, dir and restore. Returns the exit code, or a text that says what is wrong."""
    if a.restore:
        if not os.path.exists(KEEP):
            return "nothing to restore"
        f = Feed(a.host, a.port, a.channel)
        try:
            return 0 if f.restore() else 1
        finally:
            f.close()
    if os.path.exists(KEEP):
        return "a live view did not end well and the scope may still have its settings: run composite.py live --restore first"
    try:                                                    # the window first: without one the scope is left alone
        import tkinter as tk
        from PIL import ImageTk                             # noqa: F401
    except ImportError as e:
        return f"the live view needs Tk ({e}). On Debian, Ubuntu and Mint: sudo apt install python3-tk"
    try:
        root = tk.Tk()
    except tk.TclError as e:
        return f"the live view needs a desktop to open its window on: {e}"
    w = Worker(a); w.start()
    try:
        window(root, w)
    finally:
        w.closing = True; w.stop.set(); w.join()
    return 0 if w.ok else 1
