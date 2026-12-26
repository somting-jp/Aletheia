"""dashboard.py - Green-on-black ANSI terminal dashboard for Aletheia training."""
from __future__ import annotations

import os
import re
import shutil
import sys
import time
from collections import deque

APP_NAME = "ALETHEIA"   # shown in the dashboard header
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"


def fg(n: int) -> str:
    return f"\033[38;5;{n}m"


def bg(n: int) -> str:
    return f"\033[48;5;{n}m"


# green-on-black palette: dark -> bright "matrix" ramp
GRAD = (22, 28, 34, 40, 46, 82, 118)
LIME, MINT, MOSS, FOREST = 118, 156, 34, 22
INK, DIMINK, FAINT, TRACK = 252, 108, 65, 236
GREEN, YELLOW, RED = 46, 214, 196      # YELLOW/RED only used for the VRAM safety readout

ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def vislen(s: str) -> int:
    return len(ANSI_RE.sub("", s))


def pad(s: str, w: int) -> str:
    gap = w - vislen(s)
    return s + " " * gap if gap > 0 else s


SPIN = "⠋⠙⠹⠸⠴⠦⠧⠇⠏"
BLOCKS = "▁▂▃▄▅▆▇█"


def grad(i: int, n: int) -> int:
    """Colour for cell i of n along the green ramp."""
    return GRAD[min(len(GRAD) - 1, int(i / max(1, n - 1) * (len(GRAD) - 1)))]


def sparkline(vals, width: int = 30) -> str:
    vals = list(vals)[-width:]
    if len(vals) < 2:
        return fg(FAINT) + "·" * width + RESET
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    out = []
    for v in vals:
        lvl = max(0, min(7, int((v - lo) / rng * 7)))
        out.append(fg(GRAD[lvl * (len(GRAD) - 1) // 7]) + BLOCKS[lvl])
    return "".join(out) + RESET


def bar(frac: float, width: int, color: int | None = None) -> str:
    """Smooth gradient bar; pass color to force a single colour (e.g. VRAM)."""
    frac = max(0.0, min(1.0, frac))
    filled = frac * width
    full = int(filled)
    parts = " ▏▎▍▌▋▊▉█"
    s = ""
    for i in range(full):
        s += fg(color if color is not None else grad(i, width)) + "█"
    if full < width:
        s += fg(color if color is not None else grad(full, width)) + parts[int((filled - full) * 8)]
        s += fg(TRACK) + "░" * (width - full - 1)
    return s + RESET


def trend(hist) -> str:
    h = list(hist)
    if len(h) < 8:
        return fg(FAINT) + "·" + RESET
    half = len(h) // 2
    a, b = sum(h[:half]) / half, sum(h[half:]) / (len(h) - half)
    if b < a * 0.995:
        return fg(GREEN) + BOLD + "▼" + RESET
    if b > a * 1.005:
        return fg(DIMINK) + "▲" + RESET
    return fg(MOSS) + "▬" + RESET


def vram_info(frac: float) -> tuple[int, str]:
    if frac < 0.85:
        return GREEN, "NORMAL"
    if frac < 0.95:
        return YELLOW, "HIGH"
    return RED, "CRITICAL"


def fmt_time(s: float) -> str:
    s = max(0, int(s))
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


class Dashboard:
    """Alternate-screen ANSI training TUI with graceful fallback on errors."""

    def __init__(self, cfg, params, target_tokens, tag, enabled=True, elapsed_offset=0.0):
        self.cfg, self.params, self.target, self.tag = cfg, params, target_tokens, tag
        self.enabled = enabled
        self.W = max(60, min(shutil.get_terminal_size().columns - 2, 78))
        self.hist = deque(maxlen=60)
        self.frame = 0
        self.sample = ""
        self.t0 = time.time() - elapsed_offset
        self._saved_err = None
        self._tty = None
        self.banner = None
        self._last = None
        self.info = {}   # extra diagnostics shown in METRICS (grad stats, EMA compare, health)
        if enabled:
            # no echo / no line buffering: typing or scrolling can't paint text into the UI
            try:
                import termios
                fd = sys.stdin.fileno()
                old = termios.tcgetattr(fd)
                new = termios.tcgetattr(fd)
                new[3] &= ~(termios.ECHO | termios.ICANON)   # keep ISIG so Ctrl+C still works
                termios.tcsetattr(fd, termios.TCSANOW, new)
                self._tty = (termios, fd, old)
            except Exception:
                self._tty = None
            # stray warnings (torch/triton/compile workers) would scribble over the TUI:
            # send fd 2 to a log file while the dashboard is up
            try:
                sys.stderr.flush()
                self._saved_err = os.dup(2)
                log_fd = os.open("train_stderr.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
                try:
                    os.dup2(log_fd, 2)
                finally:
                    os.close(log_fd)
            except OSError:
                self._saved_err = None
            sys.stdout.write("\033[?1049h\033[?1007l\033[?1000l\033[2J\033[?25l")
            sys.stdout.flush()

    def panel(self, title, body):
        W = self.W
        rows = [fg(MOSS) + "╭" + fg(LIME) + BOLD + f"─{title} " + RESET
                + fg(MOSS) + "─" * max(0, W - 4 - vislen(title)) + "╮" + RESET]
        for line in body:
            rows.append(fg(MOSS) + "│" + RESET + pad(line, W - 2) + fg(MOSS) + "│" + RESET)
        rows.append(fg(MOSS) + "╰" + "─" * (W - 2) + "╯" + RESET)
        return rows

    def draw(self, st, mx, loss, lr, tps, eta, vfrac, vgb, vpeak, vtotal, val, best, done,
             vlive=0.0, vresv=0.0):
        if not self.enabled:
            return
        self._last = (st, mx, loss, lr, tps, eta, vfrac, vgb, vpeak, vtotal, val, best, done, vlive, vresv)
        try:
            self._draw(*self._last)
        except Exception as e:  # the UI must never kill a training run
            self.close()
            self.enabled = False
            print(f"[train] dashboard disabled after error: {e!r}", flush=True)

    def notify(self, text):
        """Show a banner right now (used by Ctrl+C / save) and repaint the last frame."""
        self.banner = text
        if self.enabled and self._last is not None:
            try:
                self._draw(*self._last)
            except Exception:
                pass

    def _draw(self, st, mx, loss, lr, tps, eta, vfrac, vgb, vpeak, vtotal, val, best, done, vlive, vresv):
        self.frame += 1
        W0 = max(60, min(shutil.get_terminal_size().columns - 2, 78))
        if W0 != self.W:  # terminal was resized: redraw cleanly
            self.W = W0
            sys.stdout.write("\033[2J")
        W = self.W
        bw = W - 40
        spin = fg(GRAD[self.frame % len(GRAD)]) + BOLD + SPIN[self.frame % len(SPIN)] + RESET
        live = fg(GREEN if (self.frame // 2) % 2 == 0 else MOSS) + "●" + RESET
        lab = lambda s: f"{fg(DIMINK)}{s}{RESET}"
        val_ = lambda s: f"{fg(INK)}{s}{RESET}"

        title = "".join(fg(grad(i, max(2, len(APP_NAME)))) + c for i, c in enumerate(APP_NAME)) + RESET
        rows = []
        if self.banner:
            rows += self.panel(" ⏻ STOPPING ", [
                f" {bg(FOREST)}{fg(LIME)}{BOLD} {self.banner} {RESET}"])
        rows += self.panel(f" ◆ {title}{fg(LIME)}{BOLD} · {self.cfg.n_layer}L/{self.cfg.n_head}H/{self.cfg.n_embd}d ", [
            f" {live} {fg(GREEN)}{BOLD}TRAINING{RESET}   "
            f"{lab('params')} {val_(f'{self.params/1e6:.1f}M')}   "
            f"{lab('vocab')} {val_(self.cfg.vocab_size)}   "
            f"{lab('lr')} {val_(f'{lr:.1e}')}",
            f" {fg(FAINT)}{self.tag}{RESET}{fg(FAINT)}  ·  {time.strftime('%H:%M:%S')}{RESET}"])

        frac = st / mx if mx else 0
        rows += self.panel(" PROGRESS ", [
            f" {bar(frac, bw)} {fg(LIME)}{BOLD}{frac*100:5.1f}%{RESET}",
            f" {spin} {lab('step')} {val_(f'{st:,}/{mx:,}')}   "
            f"{lab('tokens')} {val_(f'{done/1e9:.3f}B/{self.target/1e9:.2f}B')}",
            f"   {lab('elapsed')} {val_(fmt_time(time.time()-self.t0))}   "
            f"{lab('ETA')} {fg(LIME)}{fmt_time(eta)}{RESET}"])

        vs = val_(f"{val:.4f}") if val is not None else fg(FAINT) + "  —  " + RESET
        metrics = [
            f" {lab('loss ')} {fg(LIME)}{BOLD}{loss:.4f}{RESET} {trend(self.hist)}  {sparkline(self.hist, W - 40)}",
            f" {lab('val  ')} {vs}   {lab('best')} {fg(LIME)}{BOLD}{best:.4f}{RESET}{fg(GREEN) + ' ★' + RESET if (val is not None and val <= best) else ''}   "
            f"{lab('speed')} {fg(GREEN)}{BOLD}{tps/1000:.1f}k{RESET} {lab('tok/s')}"]
        inf = self.info
        if inf.get("val_raw") is not None and inf.get("val_ema") is not None:
            vr, ve = inf["val_raw"], inf["val_ema"]
            win = ve <= vr
            metrics.append(
                f" {lab('ema  ')} {lab('raw')} {val_(f'{vr:.4f}')}  {lab('ema')} {val_(f'{ve:.4f}')}  "
                f"{fg(GREEN if win else YELLOW)}{BOLD}{'EMA wins' if win else 'raw wins'} "
                f"{abs(ve - vr) / max(vr, 1e-9) * 100:.1f}%{RESET}")
        g = inf.get("grad")
        if g:
            metrics.append(
                f" {lab('grad ')} {lab('pre')} {val_(f'{g[0]:.2f}')} {lab('post')} {val_(f'{g[1]:.2f}')} "
                f"{lab('max')} {val_(f'{g[2]:.1f}')} {lab('clip')} {val_(f'{g[3]:.0f}%')} {lab('skip')} {val_(g[5])}")
        h = inf.get("health")
        if h:
            sc, ni, ow, mp = h
            metrics.append(
                f" {lab('health')} {fg(YELLOW if sc else GREEN)}spikes {sc}{RESET} · "
                f"{fg(YELLOW if ni >= ow else GREEN)}val stall {ni}/{ow}{RESET}"
                + (f" · {lab('mask')} {val_(f'{mp:.0f}%')}" if mp is not None else ""))
        rows += self.panel(" METRICS ", metrics)

        vc, label = vram_info(vfrac)
        rows += self.panel(" VRAM ", [
            f" {bar(vfrac, bw, None if vc == GREEN else vc)} {fg(vc)}{BOLD}{vgb:.2f}{RESET}"
            f"{lab(f'/{vtotal:.2f} GB')}",
            f" {fg(vc)}{BOLD}● {label}{RESET}  {fg(FAINT)}live {vlive:.2f} · "
            f"reserved {vresv:.2f} · peak {vpeak:.2f} GB{RESET}"])

        if self.sample:
            s = self.sample.replace("\n", " ")[: (W - 6) * 3]
            lines = [s[i:i + W - 6] for i in range(0, len(s), W - 6)] or [""]
            cur = fg(GREEN) + ("▌" if self.frame % 2 == 0 else " ") + RESET
            body = [f" {fg(MINT)}{l}{RESET}" for l in lines]
            body[-1] += cur
            rows += self.panel(" SAMPLE ", body)
        sys.stdout.write("\033[H" + "\n".join(rows) + "\n")
        sys.stdout.flush()

    def close(self):
        if self.enabled:
            sys.stdout.write("\033[?25h\033[?1049l")
            sys.stdout.flush()
            if self._tty is not None:
                termios, fd, old = self._tty
                try:
                    termios.tcflush(fd, termios.TCIFLUSH)   # drop anything typed during the run
                    termios.tcsetattr(fd, termios.TCSADRAIN, old)
                except Exception:
                    pass
                self._tty = None
            if self._saved_err is not None:
                os.dup2(self._saved_err, 2)
                os.close(self._saved_err)
                self._saved_err = None
