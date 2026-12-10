#!/usr/bin/env python3
"""Documentation-only convergence figures for validation.tex (case 4), doc rounds 3-4.

Produces two vector-PDF figures:
  case4_damping_dt_convergence.pdf
      (a) damping error E vs dt, log-log: the three dt-ladders with pure-power
          guide fits and the 4-point profile-test bound on any dt-floor;
      (b) damping fit ratio delta_fit/delta_ref vs dt: recovery toward the
          oracle, with the damping-fit gate band.
  case4_phase_cn_convergence.pdf
      (a) period excess vs Cn, log-log: the fixed-ratio arm-A family with a
          slope-2 guide, the arm-D family (three rungs, free-slope guide),
          the off-ratio mixed-resolution point, and same-Cn dt-scan repeats
          (dt-insensitivity);
      (b) damping error E vs Cn at matched dt: the weakly non-monotone
          arm-A ladder (Cn-flat to +/-0.005) against the non-monotone
          arm-D share (which crosses above arm A at the finest rung).

Pure standard library: the PDF is written directly (no numpy/matplotlib),
so the figures regenerate anywhere.  The Greek delta is drawn with the
standard Symbol font (character 'd'), so no font embedding is needed.

Data provenance (all re-verified 2026-12-10/11): every E and fit ratio below
is quoted from the campaign metrics.json files synced in out_s54/ (fields
damping_delta_fit, damping_delta_fit_ref, damping_fit_ratio), and every
period excess from the frozen fit pipeline (out_s54/vib_tmp/run_fit.sh),
which reproduces the batch fits bit-exactly.  The arm-D Cn = 0.0125 rung
(run F) is quoted from the campaign stock analyzer; the frozen pipeline
reproduces its delta_fit bit-exactly once the amplitude series is cut to
the window (tau <= 25, the truncation-guard workaround recorded in the
honest notes).  The same numbers are quoted
in the tables of validation.tex; none of these runs enters any gate, and
the underlying run outputs and amplitude series are deliberately NOT in
the repository.
"""
import math
import os
import sys

# --------------------------------------------------------------- verified data

DREF_A = 0.36292377355330024
DREF_D = 0.23806083569519731

# dt-ladders: (dt, delta_fit) from metrics.json
LADDER_D_TWIN = [(5.0e-4, 0.20545007804222043),
                 (2.5e-4, 0.21586703604219076),
                 (1.25e-4, 0.2232376221833294),
                 (6.25e-5, 0.22863065096034926)]
LADDER_D_GATE = [(5.0e-4, 0.21321684812495853),
                 (2.5e-4, 0.2227755136952002),
                 (1.25e-4, 0.22957518252789072)]
LADDER_A_TWIN = [(5.0e-4, 0.3300599308),
                 (2.5e-4, 0.33880914076887036),
                 (1.25e-4, 0.3450387297330044)]

# fit ratios delta_fit/delta_ref from metrics.json
RATIO_D_TWIN = [0.8630150248874608, 0.9067725710186848,
                0.9377335063594967, 0.9603875005004097]
RATIO_D_GATE = [0.8956401732452627, 0.9357923702344397,
                0.9643551063637731]
RATIO_A_TWIN = [0.9094469828, 0.9335545518323882, 0.9507195584208011]

# period excess (%) from the frozen fit pipeline (fit vs arm's own oracle)
EXC = {
    ("A", 0.05, 5.0e-4): 2.304148,   # arm-A gate (certified)
    ("A", 0.025, 5.0e-4): 0.677550,  # arm-A convergence twin
    ("A", 0.025, 2.5e-4): 0.636506,
    ("A", 0.025, 1.25e-4): 0.665961,
    ("A", 0.0125, 5.0e-4): 0.154891,  # run E, Cn/4 rung
    ("D", 0.05, 5.0e-4): 4.762647,    # arm-D gate (certified)
    ("D", 0.05, 2.5e-4): 4.724198,
    ("D", 0.05, 1.25e-4): 4.656981,
    ("D", 0.025, 5.0e-4): 2.475623,   # arm-D convergence twin
    ("D", 0.025, 2.5e-4): 2.385850,
    ("D", 0.025, 1.25e-4): 2.447997,
    ("D", 0.025, 6.25e-5): 2.587604,
    ("D", 0.0125, 5.0e-4): 1.393030,   # run F, arm-D Cn/4 rung (stock analyzer)
    ("A", 0.075, 5.0e-4): 4.265497,   # mixed-resolution screen run
}

FLOOR_BOUND = 0.0009   # 95% profile upper bound on a dt-floor, 4-pt test
CN_FLAT_HALF = 0.005   # arm-A Cn-flatness envelope at matched dt

# arm-A E(Cn) at matched dt 5e-4 (DREF_A - delta_fit)
E_A_CN = [(0.05, DREF_A - 0.33102639804915795),
          (0.025, DREF_A - 0.3300599308),
          (0.0125, DREF_A - 0.3344387936667142)]
# arm-D E(Cn) at matched dt 5e-4 (gate at Cn 0.05, twin at 0.025, run F at 0.0125)
E_D_CN = [(0.05, DREF_D - 0.21321684812495853),
          (0.025, DREF_D - 0.20545007804222043),
          (0.0125, DREF_D - 0.20801225498303927)]

BLUE = (0.122, 0.467, 0.706)     # arm-D twin
ORANGE = (1.0, 0.498, 0.055)     # arm-D gate
GREEN = (0.173, 0.627, 0.173)    # arm-A
GRAY = (0.42, 0.42, 0.42)
RED = (0.839, 0.153, 0.157)

# ------------------------------------------------------------------ PDF writer

HELV_W = {  # Helvetica AFM advance widths /1000
    ' ': 278, '!': 278, '"': 355, '#': 556, '$': 556, '%': 889, '&': 667,
    "'": 191, '(': 333, ')': 333, '*': 389, '+': 584, ',': 278, '-': 333,
    '.': 278, '/': 278, ':': 278, ';': 278, '<': 584, '=': 584, '>': 584,
    '?': 556, '@': 1015, '[': 278, '\\': 278, ']': 278, '^': 469, '_': 556,
    '`': 333, '{': 334, '|': 260, '}': 334, '~': 584,
    'A': 667, 'B': 667, 'C': 722, 'D': 722, 'E': 667, 'F': 611, 'G': 778,
    'H': 722, 'I': 278, 'J': 500, 'K': 667, 'L': 556, 'M': 833, 'N': 722,
    'O': 778, 'P': 667, 'Q': 778, 'R': 722, 'S': 667, 'T': 611, 'U': 722,
    'V': 667, 'W': 944, 'X': 667, 'Y': 667, 'Z': 611,
    'a': 556, 'b': 556, 'c': 500, 'd': 556, 'e': 556, 'f': 278, 'g': 556,
    'h': 556, 'i': 222, 'j': 222, 'k': 500, 'l': 222, 'm': 833, 'n': 556,
    'o': 556, 'p': 556, 'q': 556, 'r': 333, 's': 500, 't': 278, 'u': 556,
    'v': 500, 'w': 722, 'x': 500, 'y': 500, 'z': 500,
}
for d in "0123456789":
    HELV_W[d] = 556

FONTS = {"F1": "Helvetica", "F2": "Helvetica-Bold",
         "F3": "Helvetica-Oblique", "F4": "Helvetica-BoldOblique",
         "F5": "Symbol"}


def run_width(run):
    txt, size = run[0], run[1]
    return sum(HELV_W.get(ch, 556) for ch in txt) * size / 1000.0


def runs_width(runs):
    return sum(run_width(r) for r in runs)


class Pdf:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ops = []
        self.warn = []

    def _ck(self, x, y, what):
        if not (0.5 <= x <= self.w - 0.5 and 0.5 <= y <= self.h - 0.5):
            self.warn.append("%s outside page: (%.1f, %.1f)" % (what, x, y))

    def save(self, path):
        content = "\n".join(self.ops)
        objs = []
        objs.append("<< /Type /Catalog /Pages 2 0 R >>")
        objs.append("<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
        objs.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] "
                    "/Resources << /Font << %s >> >> /Contents 4 0 R >>"
                    % (self.w, self.h,
                       " ".join("/%s %d 0 R" % (k, 4 + i)
                                for i, k in enumerate(sorted(FONTS)))))
        stream = content.encode("latin-1", "replace")
        objs.append(("STREAM", stream))
        for name in sorted(FONTS):
            objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /%s "
                        "/Encoding /WinAnsiEncoding >>" % FONTS[name])
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for i, o in enumerate(objs, 1):
            offsets.append(len(out))
            if isinstance(o, tuple) and o[0] == "STREAM":
                data = o[1]
                out += ("%d 0 obj\n<< /Length %d >>\nstream\n"
                        % (i, len(data))).encode("latin-1")
                out += data + b"\nendstream\nendobj\n"
            else:
                out += ("%d 0 obj\n%s\nendobj\n" % (i, o)).encode("latin-1")
        xref = len(out)
        out += ("xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)).encode()
        for off in offsets[1:]:
            out += ("%010d 00000 n \n" % off).encode()
        out += ("trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
                % (len(objs) + 1, xref)).encode()
        with open(path, "wb") as f:
            f.write(bytes(out))
        for w in self.warn:
            print("WARN:", w)

    # ---- primitives ----

    def line(self, pts, color, w=1.0, dash=None, clip=None):
        if clip:
            self.ops.append("q %.2f %.2f %.2f %.2f re W n" % clip)
        d = "[] 0 d" if dash is None else "[%s] 0 d" % " ".join(str(x) for x in dash)
        self.ops.append("%s %.3f %.3f %.3f RG %.2f w" % (d, color[0], color[1], color[2], w))
        first = True
        for x, y in pts:
            self._ck(x, y, "line pt")
            self.ops.append("%.2f %.2f %s" % (x, y, "m" if first else "l"))
            first = False
        self.ops.append("S")
        if clip:
            self.ops.append("Q")

    def poly_fill(self, pts, rgb):
        self.ops.append("%.3f %.3f %.3f rg" % (rgb[0], rgb[1], rgb[2]))
        first = True
        for x, y in pts:
            self.ops.append("%.2f %.2f %s" % (x, y, "m" if first else "l"))
            first = False
        self.ops.append("h f")

    def rect_fill(self, box, rgb, stroke=None):
        x0, y0, x1, y1 = box
        self.ops.append("%.2f %.2f %.2f %.2f re" % (x0, y0, x1 - x0, y1 - y0))
        if stroke:
            self.ops.append("%.3f %.3f %.3f rg %.3f %.3f %.3f RG 0.5 w B"
                            % (rgb[0], rgb[1], rgb[2],
                               stroke[0], stroke[1], stroke[2]))
        else:
            self.ops.append("%.3f %.3f %.3f rg f" % (rgb[0], rgb[1], rgb[2]))

    def marker(self, x, y, shape, size, color, filled=True):
        self._ck(x, y, "marker")
        if shape == "o":
            k = 0.5523 * size
            self.ops.append(
                "%.2f %.2f m "
                "%.2f %.2f %.2f %.2f %.2f %.2f c "
                "%.2f %.2f %.2f %.2f %.2f %.2f c "
                "%.2f %.2f %.2f %.2f %.2f %.2f c "
                "%.2f %.2f %.2f %.2f %.2f %.2f c h"
                % (x, y + size,
                   x + k, y + size, x + size, y + k, x + size, y,
                   x + size, y - k, x + k, y - size, x, y - size,
                   x - k, y - size, x - size, y - k, x - size, y,
                   x - size, y + k, x - k, y + size, x, y + size))
            if filled:
                self.ops.append("%.3f %.3f %.3f rg f"
                                % (color[0], color[1], color[2]))
            else:
                self.ops.append("%.3f %.3f %.3f RG 1.2 w S"
                                % (color[0], color[1], color[2]))
        elif shape == "s":
            self.rect_fill((x - size, y - size, x + size, y + size), color)
        elif shape == "S":
            self.ops.append("%.2f %.2f %.2f %.2f re %.3f %.3f %.3f RG 1.2 w S"
                            % (x - size, y - size, 2 * size, 2 * size,
                               color[0], color[1], color[2]))
        elif shape == "^":
            s2 = size * 1.2
            self.poly_fill([(x, y + s2), (x - s2, y - s2 * 0.8),
                            (x + s2, y - s2 * 0.8)], color)
        elif shape == "x":
            for dx in (-size, size):
                self.line([(x + dx, y - size), (x - dx, y + size)],
                          color, w=1.2)
        elif shape == "bar":
            self.line([(x, y - size), (x, y + size)], color, w=1.4)
            for yy in (y - size, y + size):
                self.line([(x - size, yy), (x + size, yy)], color, w=1.4)

    def text(self, x, y, runs, align="l", rot=0):
        """runs: list of (txt, size, dy, font); align l/c/r; rot 0 or 90."""
        total = runs_width(runs)
        off = total / 2.0 if align == "c" else (total if align == "r" else 0.0)
        if rot == 90:
            cy = y - off
            for (txt, size, dy, font) in runs:
                if font == "F5":
                    esc = txt.replace("\\", r"\\")
                else:
                    esc = (txt.replace("\\", r"\\")
                              .replace("(", r"\(").replace(")", r"\)"))
                self._ck(x - dy, cy, "text '%s'" % txt[:12])
                self.ops.append(
                    "BT /%s %.2f Tf 0 1 -1 0 %.2f %.2f Tm (%s) Tj ET"
                    % (font, size, x - dy, cy, esc))
                cy += run_width((txt, size, dy, font))
        else:
            cx = x - off
            for (txt, size, dy, font) in runs:
                if font == "F5":
                    esc = txt.replace("\\", r"\\")
                else:
                    esc = (txt.replace("\\", r"\\")
                              .replace("(", r"\(").replace(")", r"\)"))
                self._ck(cx, y + dy, "text '%s'" % txt[:12])
                self.ops.append(
                    "BT /%s %.2f Tf %.2f %.2f Td (%s) Tj ET"
                    % (font, size, cx, y + dy, esc))
                cx += run_width((txt, size, dy, font))

    def legend(self, x, y, entries, align="l", fs=8.0):
        """entries: (label_runs, color, shape, filled); y = top of legend."""
        lh = 13.0
        wmax = max(runs_width(e[0]) for e in entries)
        boxw = wmax + 30.0
        boxh = lh * len(entries) + 8.0
        if align == "r":
            x -= boxw
        elif align == "c":
            x -= boxw / 2.0
        self.rect_fill((x, y - boxh, x + boxw, y), (1, 1, 1),
                       stroke=(0.75, 0.75, 0.75))
        yy = y - 8.0 - lh / 2.0
        for (label, color, shape, filled) in entries:
            self.marker(x + 12.0, yy, shape, 3.4, color, filled)
            self.text(x + 22.0, yy - fs * 0.36, label, "l")
            yy -= lh


def _nice_step(raw):
    e = math.floor(math.log10(raw))
    m = raw / 10.0 ** e
    m = 1 if m < 1.5 else (2 if m < 3.5 else (5 if m < 7.5 else 10))
    return m * 10.0 ** e


def _trim(v, step):
    dec = max(0, -int(math.floor(math.log10(step))))
    return ("%." + str(dec) + "f") % (v + 0.0)


def _logvals(lo, hi):
    """Labeled values on a log axis: decades, or 1/2/5 multiples if sparse."""
    e0 = math.floor(math.log10(lo))
    e1 = math.ceil(math.log10(hi))
    decs = [10.0 ** e for e in range(e0, e1 + 1)
            if lo <= 10.0 ** e <= hi]
    if len(decs) >= 2:
        labeled = decs
    else:
        labeled = [m * 10.0 ** e for e in range(e0, e1 + 1)
                   for m in (1, 2, 5) if lo <= m * 10.0 ** e <= hi]
    minors = [m * 10.0 ** e for e in range(e0, e1 + 1)
              for m in range(1, 10) if lo <= m * 10.0 ** e <= hi]
    return labeled, minors


class Axis:
    def __init__(self, pdf, box, xlim, ylim, xlog=True, ylog=True):
        self.pdf, self.box = pdf, box
        self.xlim, self.ylim = xlim, ylim
        self.xlog, self.ylog = xlog, ylog

    def mx(self, v):
        x0 = self.box[0]
        w = self.box[2] - x0
        if self.xlog:
            f = ((math.log(v) - math.log(self.xlim[0])) /
                 (math.log(self.xlim[1]) - math.log(self.xlim[0])))
        else:
            f = (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0])
        return x0 + f * w

    def my(self, v):
        y0 = self.box[1]
        h = self.box[3] - y0
        if self.ylog:
            f = ((math.log(v) - math.log(self.ylim[0])) /
                 (math.log(self.ylim[1]) - math.log(self.ylim[0])))
        else:
            f = (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0])
        return y0 + f * h

    def grid_ticks(self):
        pdf = self.pdf
        x0, y0, x1, y1 = self.box
        # vertical grid + x ticks
        if self.xlog:
            labeled, minors = _logvals(*self.xlim)
            for v in minors:
                xx = self.mx(v)
                major = any(abs(v / L - 1.0) < 1e-9 for L in labeled)
                pdf.line([(xx, y0), (xx, y1)], (0.88, 0.88, 0.88),
                         w=0.6 if major else 0.35)
            for v in labeled:
                xx = self.mx(v)
                pdf.line([(xx, y0), (xx, y0 - 4)], (0.2, 0.2, 0.2), w=0.8)
                pdf.text(xx, y0 - 15, [("%g" % v, 8, 0, "F1")], "c")
        else:
            lo, hi = self.xlim
            step = _nice_step((hi - lo) / 5.0)
            v = math.ceil(lo / step) * step
            while v <= hi + 1e-12:
                xx = self.mx(v)
                pdf.line([(xx, y0), (xx, y1)], (0.88, 0.88, 0.88), w=0.6)
                pdf.line([(xx, y0), (xx, y0 - 4)], (0.2, 0.2, 0.2), w=0.8)
                pdf.text(xx, y0 - 15, [(_trim(v, step), 8, 0, "F1")], "c")
                v += step
        # horizontal grid + y ticks
        if self.ylog:
            labeled, minors = _logvals(*self.ylim)
            for v in minors:
                yy = self.my(v)
                major = any(abs(v / L - 1.0) < 1e-9 for L in labeled)
                pdf.line([(x0, yy), (x1, yy)], (0.88, 0.88, 0.88),
                         w=0.6 if major else 0.35)
            for v in labeled:
                yy = self.my(v)
                pdf.line([(x0, yy), (x0 - 4, yy)], (0.2, 0.2, 0.2), w=0.8)
                pdf.text(x0 - 6, yy - 2.8, [("%g" % v, 8, 0, "F1")], "r")
        else:
            lo, hi = self.ylim
            step = _nice_step((hi - lo) / 4.5)
            v = math.ceil(lo / step) * step
            while v <= hi + 1e-12:
                yy = self.my(v)
                pdf.line([(x0, yy), (x1, yy)], (0.88, 0.88, 0.88), w=0.6)
                pdf.line([(x0, yy), (x0 - 4, yy)], (0.2, 0.2, 0.2), w=0.8)
                pdf.text(x0 - 6, yy - 2.8, [(_trim(v, step), 8, 0, "F1")], "r")
                v += step
        pdf.ops.append("%.2f %.2f %.2f %.2f re 0.6 w S"
                       % (x0, y0, x1 - x0, y1 - y0))

    def series(self, pts, color, shape="o", size=3.6, filled=True,
               connect=True, lw=1.1, dash=None):
        pdf = self.pdf
        x0, y0, x1, y1 = self.box
        clip = (x0, y0, x1 - x0, y1 - y0)
        if connect:
            pdf.line([(self.mx(px), self.my(py)) for px, py in pts],
                     color, w=lw, dash=dash, clip=clip)
        for px, py in pts:
            pdf.marker(self.mx(px), self.my(py), shape, size, color, filled)

    def guide(self, f, color, n=40, dash=(4, 3), lw=1.0):
        pdf = self.pdf
        x0, y0, x1, y1 = self.box
        if self.xlog:
            xs = [self.xlim[0] * (self.xlim[1] / self.xlim[0]) ** (i / (n - 1.0))
                  for i in range(n)]
        else:
            xs = [self.xlim[0] + (self.xlim[1] - self.xlim[0]) * i / (n - 1.0)
                  for i in range(n)]
        pts = []
        for x in xs:
            y = f(x)
            if self.ylog and y <= 0:
                continue
            if self.ylim[0] * 0.999 <= y <= self.ylim[1] * 1.001:
                pts.append((self.mx(x), self.my(y)))
        pdf.line(pts, color, w=lw, dash=dash,
                 clip=(x0, y0, x1 - x0, y1 - y0))


def lsq_log(xs, ys, fix_slope=None):
    lx = [math.log(v) for v in xs]
    ly = [math.log(v) for v in ys]
    n = len(lx)
    if fix_slope is None:
        mx, my = sum(lx) / n, sum(ly) / n
        cov = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
        var = sum((a - mx) ** 2 for a in lx)
        p = cov / var
        b = math.exp(my - p * mx)
    else:
        p = fix_slope
        b = math.exp(sum(ly) / n - p * sum(lx) / n)
    return p, b


def Tx(t, s=9.0):
    return (t, s, 0, "F1")


def It(t, s=9.0):
    return (t, s, 0, "F3")


def Bd(t, s=9.0):
    return (t, s, 0, "F2")


def Sup(t, s=9.0):
    return (t, s * 0.72, s * 0.34, "F1")


def Sub(t, s=9.0):
    return (t, s * 0.72, -s * 0.22, "F1")


def Delta(s=9.0):
    return ("d", s, 0, "F5")      # Symbol font: 'd' is delta


# ----------------------------------------------------------------- figure A

def fig_damping(out_path):
    W, H = 792, 336
    pdf = Pdf(W, H)
    ax1 = Axis(pdf, (58, 64, 386, 288), (4.4e-5, 1.15e-3), (6.5e-4, 0.075))
    ax2 = Axis(pdf, (470, 64, 788, 288), (4.4e-5, 1.15e-3), (0.76, 1.08),
               xlog=True, ylog=False)

    ladders = [
        ("arm-D twin", LADDER_D_TWIN, DREF_D, BLUE, "o", True, RATIO_D_TWIN),
        ("arm-D gate", LADDER_D_GATE, DREF_D, ORANGE, "s", True, RATIO_D_GATE),
        ("arm-A twin", LADDER_A_TWIN, DREF_A, GREEN, "o", False, RATIO_A_TWIN),
    ]

    ax1.grid_ticks()
    ax2.grid_ticks()

    # ---- panel (a): E vs dt, guides, floor bound
    yy = 284.0
    for name, lad, dref, col, shp, fill, _ in ladders:
        E = [(dt, dref - df) for dt, df in lad]
        p, b = lsq_log([d for d, _ in lad], [e for _, e in E])
        ax1.series(E, col, shp, filled=fill)
        ax1.guide(lambda x, b=b, p=p: b * x ** p, col)
        pdf.line([(66, yy - 3.0), (78, yy - 3.0)], col, w=1.6)
        pdf.text(82, yy - 6.0,
                 [Tx("%s: " % name, 8), It("E", 8), Tx(" = %.2f " % b, 8),
                  It("dt", 8), Sup(" %.2f" % p, 8)], "l")
        yy -= 12.0
    pdf.line([(ax1.box[0], ax1.my(FLOOR_BOUND)), (ax1.box[2], ax1.my(FLOOR_BOUND))],
             RED, w=1.0, dash=(1.5, 2.5))
    pdf.text(ax1.box[2] - 4, ax1.my(FLOOR_BOUND) + 5,
             [Tx("dt-floor 95% bound (4-point profile test)", 7.5)], "r")

    # ---- panel (b): fit ratios vs dt
    for name, lad, dref, col, shp, fill, ratios in ladders:
        ax2.series(list(zip([d for d, _ in lad], ratios)), col, shp,
                   size=3.4, filled=fill)
        p, b = lsq_log([d for d, _ in lad], [1.0 - r for r in ratios])
        ax2.guide(lambda x, b=b, p=p: 1.0 - b * x ** p, col, dash=(4, 3))
    for yv in (0.80, 1.05):
        pdf.line([(ax2.box[0], ax2.my(yv)), (ax2.box[2], ax2.my(yv))],
                 GRAY, w=0.9, dash=(3, 3))
    pdf.text(ax2.box[0] + 4, ax2.my(1.05) + 4,
             [Tx("damping-fit gate band [0.80, 1.05]", 7.5)], "l")
    pdf.line([(ax2.box[0], ax2.my(1.0)), (ax2.box[2], ax2.my(1.0))],
             (0.25, 0.25, 0.25), w=0.9)
    pdf.text(ax2.box[2] - 3, ax2.my(1.0) - 11, [Tx("oracle", 7.5)], "r")

    # ---- legends and titles
    entries = [([Tx("arm-D twin (4 runs)")], BLUE, "o", True),
               ([Tx("arm-D gate (3 runs)")], ORANGE, "s", True),
               ([Tx("arm-A twin (3 runs)")], GREEN, "o", False)]
    pdf.legend(384, 200, entries, align="r")

    pdf.text(222, 316, [Bd("(a) damping error ", 10.5), It("E", 10.5),
                        Tx(" vs ", 10.5), It("dt", 10.5),
                        Tx(" (log-log)", 10.5)], "c")
    pdf.text(629, 316, [Bd("(b) damping fit ratio ", 10.5), Delta(10.5),
                        Sub("fit", 10.5), Tx("/", 10.5), Delta(10.5),
                        Sub("ref", 10.5), Tx(" vs ", 10.5),
                        It("dt", 10.5)], "c")
    pdf.text(222, 22, [It("dt", 10), Tx("  (s)", 10)], "c")
    pdf.text(629, 22, [It("dt", 10), Tx("  (s)", 10)], "c")
    pdf.text(24, 176, [It("E", 10), Tx(" = ", 10), Delta(10), Sub("ref", 10),
                       Tx(" - ", 10), Delta(10), Sub("fit", 10)], "c", rot=90)
    pdf.text(436, 176, [Delta(10), Sub("fit", 10), Tx(" / ", 10),
                        Delta(10), Sub("ref", 10)], "c", rot=90)
    pdf.save(out_path)


# ----------------------------------------------------------------- figure B

def fig_phase(out_path):
    W, H = 792, 336
    pdf = Pdf(W, H)
    ax1 = Axis(pdf, (58, 64, 386, 288), (0.011, 0.085), (0.12, 8.5))
    ax2 = Axis(pdf, (470, 64, 788, 288), (0.011, 0.056), (0.019, 0.040),
               xlog=True, ylog=False)

    ax1.grid_ticks()
    ax2.grid_ticks()

    # ---- panel (a): period excess vs Cn
    famA = [(0.05, EXC[("A", 0.05, 5.0e-4)]),
            (0.025, EXC[("A", 0.025, 5.0e-4)]),
            (0.0125, EXC[("A", 0.0125, 5.0e-4)])]
    ax1.series(famA, GREEN, "o")
    pA, bA = lsq_log([c for c, _ in famA], [e for _, e in famA], fix_slope=2.0)
    ax1.guide(lambda x: bA * x ** 2, GREEN)

    famD = [(0.05, EXC[("D", 0.05, 5.0e-4)]),
            (0.025, EXC[("D", 0.025, 5.0e-4)]),
            (0.0125, EXC[("D", 0.0125, 5.0e-4)])]
    ax1.series(famD, BLUE, "s")
    qD, bD = lsq_log([c for c, _ in famD], [e for _, e in famD])
    ax1.guide(lambda x: bD * x ** qD, BLUE)

    # same-Cn dt-scan spread bars (min..max excess across dt at that Cn),
    # drawn before the family points so the points sit on top
    spreads = [
        (0.025, EXC[("A", 0.025, 2.5e-4)], EXC[("A", 0.025, 5.0e-4)]),
        (0.025, EXC[("D", 0.025, 2.5e-4)], EXC[("D", 0.025, 6.25e-5)]),
        (0.05, EXC[("D", 0.05, 1.25e-4)], EXC[("D", 0.05, 5.0e-4)]),
    ]
    for cn, elo, ehi in spreads:
        xx = ax1.mx(cn)
        yl, yh = ax1.my(elo), ax1.my(ehi)
        pdf.line([(xx, yl), (xx, yh)], (0.35, 0.35, 0.35), w=1.2)
        for yy in (yl, yh):
            pdf.line([(xx - 3, yy), (xx + 3, yy)],
                     (0.35, 0.35, 0.35), w=1.2)
    ax1.series([(0.075, EXC[("A", 0.075, 5.0e-4)])], GRAY, "S",
               connect=False)

    # guide labels (positions hand-checked clear of guides, points, legend)
    pdf.text(ax1.mx(0.060) + 12, ax1.my(bA * 0.060 ** 2) - 9,
             [Tx("%.0f " % bA, 8), It("Cn", 8), Sup("2", 8)], "l")
    xg = 0.031
    pdf.text(240.0, 270.0,
             [Tx("%.0f " % bD, 8), It("Cn", 8), Sup("%.2f" % qD, 8)], "r")

    entries = [([Tx("arm A (fixed-ratio family)")], GREEN, "o", True),
               ([Tx("arm D (fixed-ratio family)")], BLUE, "s", True),
               ([Tx("mixed-resolution run, off family")], GRAY, "S", False),
               ([Tx("same-Cn dt-scan spread")], (0.35, 0.35, 0.35),
                "bar", True)]
    pdf.legend(384, 150, entries, align="r")

    # ---- panel (b): E vs Cn at matched dt
    meanA = sum(e for _, e in E_A_CN) / 3.0
    for yv in (meanA - CN_FLAT_HALF, meanA + CN_FLAT_HALF):
        pdf.line([(ax2.box[0], ax2.my(yv)), (ax2.box[2], ax2.my(yv))],
                 GREEN, w=0.8, dash=(3, 3))
    ax2.series(E_A_CN, GREEN, "o", filled=False)
    ax2.series(E_D_CN, BLUE, "s")
    pdf.text(ax2.box[2] - 4, ax2.my(meanA + CN_FLAT_HALF) + 4,
             [Tx("arm A: Cn-flat to \u00b10.005, weakly non-monotone", 7.5)],
             "r")
    pdf.text(ax2.box[0] + 4, ax2.my(0.0228),
             [Tx("arm D: non-monotone, crosses above arm A at Cn 0.0125", 7.5)],
             "l")

    pdf.text(222, 316, [Bd("(a) period excess vs ", 10.5), It("Cn", 10.5),
                        Tx(" (log-log)", 10.5)], "c")
    pdf.text(629, 316, [Bd("(b) damping error ", 10.5), It("E", 10.5),
                        Tx(" vs ", 10.5), It("Cn", 10.5),
                        Tx(" at ", 10.5), It("dt", 10.5),
                        Tx(" = 5\u00d710", 10.5), Sup("-4", 10.5)], "c")
    pdf.text(222, 22, [It("Cn", 10)], "c")
    pdf.text(629, 22, [It("Cn", 10)], "c")
    pdf.text(24, 176, [Tx("period excess (%)", 10)], "c", rot=90)
    pdf.text(429, 176, [It("E", 10)], "c", rot=90)
    pdf.save(out_path)


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "reference")
    os.makedirs(outdir, exist_ok=True)
    p1 = os.path.join(outdir, "case4_damping_dt_convergence.pdf")
    p2 = os.path.join(outdir, "case4_phase_cn_convergence.pdf")
    fig_damping(p1)
    fig_phase(p2)
    print("FIGURES DONE: %s, %s" % (p1, p2))


if __name__ == "__main__":
    main()
