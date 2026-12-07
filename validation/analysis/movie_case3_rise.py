#!/usr/bin/env python3
"""case3 rising-drop movie from the pln_*.bin axis cuts.

Usage:
  movie_case3_rise.py <rung_dir> [<out.mp4>] [--fps 24] [--t-full 35]
                       [--every-pre 8] [--ymax 4.35] [--frames-dir DIR]

Each plane file (NY x NXP float32, no header, dt_pln spacing) is decoded with
numpy, the phase field c is drawn on the true (x,y) grid (left panel) with a
black c=0 interface contour, next to the <y>_cg(t) trace with the ycg_stop
level and the detected pinch time (right panel). Frames are piped directly
into ffmpeg (libx264, yuv420p); if ffmpeg is not on PATH, PNG frames are
written instead and the exact ffmpeg command is printed.

The pre-pinch creep is slow, so planes before --t-full are subsampled by
--every-pre (playback speedup); from --t-full on, every plane is used
(pinch and rise at full rate).
"""
import argparse, glob, os, shutil, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

NY, NXP, LX, LY = 257, 234, 3.0, 5.0
VMIN, VMAX = -1.0, 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rung_dir")
    ap.add_argument("out", nargs="?", default=None)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--t-full", type=float, default=35.0,
                    help="use every plane from this time on (default 35)")
    ap.add_argument("--every-pre", type=int, default=8,
                    help="subsample factor before --t-full (default 8)")
    ap.add_argument("--ymax", type=float, default=4.35)
    ap.add_argument("--frames-dir", default=None,
                    help="force PNG frames into DIR instead of calling ffmpeg")
    a = ap.parse_args()

    D = a.rung_dir
    name = os.path.basename(D.rstrip("/"))
    out = a.out or os.path.join(D, name + "_rise.mp4")
    od = os.path.dirname(out)
    if od:
        os.makedirs(od, exist_ok=True)

    plns = sorted(glob.glob(D + "/pln_*.bin"),
                  key=lambda p: float(os.path.basename(p)[4:-4]))
    ts = np.array([float(os.path.basename(p)[4:-4]) for p in plns])
    if not len(plns):
        sys.exit("no pln_*.bin in " + D)
    print(f"{len(plns)} planes, t {ts[0]:.2f}..{ts[-1]:.2f}")

    sel = [i for i in range(len(plns))
           if ts[i] >= a.t_full or i % a.every_pre == 0]
    print(f"{len(sel)} frames "
          f"({sum(1 for i in sel if ts[i] < a.t_full)} subsampled creep + "
          f"{sum(1 for i in sel if ts[i] >= a.t_full)} full-rate)")

    y = 0.5 * LY * (1 - np.cos(np.pi * np.arange(NY) / (NY - 1)))
    x = LX * (np.arange(NXP) / NXP - 0.5)
    X, Y = np.meshgrid(x, y)

    C = np.empty((len(sel), NY, NXP), dtype="<f4")
    for k, i in enumerate(sel):
        C[k] = np.fromfile(plns[i], dtype="<f4").reshape(NY, NXP)
    tsel = ts[sel]

    _y = np.loadtxt(os.path.join(D, "ycg.txt"))
    tsY, ycg = _y[:, 0], _y[:, 1]
    ystop = 0.0
    ri = os.path.join(D, "run_info.txt")
    if os.path.exists(ri):
        for line in open(ri):
            if line.strip().startswith("# ycg_stop"):
                ystop = float(line.split(":")[1].split()[0])

    tpin = None
    for k in range(len(sel)):
        if not np.any(C[k][0, :] > 0.0):
            tpin = float(tsel[k]); break

    fig = plt.figure(figsize=(8.0, 5.0), dpi=120)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.28,
                          left=0.06, right=0.985, top=0.93, bottom=0.07)
    axf = fig.add_subplot(gs[0])
    axt = fig.add_subplot(gs[1])
    axf.set_xlim(-LX / 2, LX / 2)
    axf.set_ylim(0.0, a.ymax)
    axf.set_aspect("equal")
    axf.set_xlabel("x")
    axf.set_ylabel("y")
    im = axf.pcolormesh(x, y, C[0], shading="nearest",
                        cmap="RdBu_r", vmin=VMIN, vmax=VMAX)
    cb = fig.colorbar(im, ax=axf, pad=0.02)
    cb.set_label("phase field c")
    ttxt = axf.text(0.02, 0.97, "", transform=axf.transAxes, ha="left",
                    va="top", fontsize=11, family="monospace",
                    bbox=dict(fc="white", ec="none", alpha=0.75))
    axt.plot(tsY, ycg, lw=1.4, color="0.25")
    if ystop:
        axt.axhline(ystop, ls="--", lw=0.9, color="0.5")
        axt.text(float(tsY[0]), ystop, " ycg_stop", va="bottom",
                 fontsize=8, color="0.5")
    if tpin is not None:
        axt.axvline(tpin, ls=":", lw=1.0, color="C3")
        axt.text(tpin, float(axt.get_ylim()[0]), " pinch", fontsize=8,
                 color="C3")
    (dot,) = axt.plot([float(tsel[0])], [float(np.interp(tsel[0], tsY, ycg))],
                      "o", ms=5, color="C0")
    cur = axt.axvline(float(tsel[0]), color="C0", lw=0.8, alpha=0.6)
    axt.set_xlabel("t")
    axt.set_ylabel("<y>_cg")
    axt.set_xlim(float(tsY[0]), float(tsY[-1]))
    axt.set_title(name, fontsize=10)

    cont = [None]

    def draw(k):
        im.set_array(C[k])
        # remove ONLY the previous contour set; the pcolormesh QuadMesh
        # (im) also lives in axf.collections and must survive every frame
        if cont[0] is not None:
            try:
                cont[0].remove()
            except AttributeError:      # matplotlib < 3.8: no ContourSet.remove
                for coll in cont[0].collections:
                    coll.remove()
        cont[0] = axf.contour(X, Y, C[k], levels=[0.0], colors="k",
                              linewidths=1.1)
        t = float(tsel[k])
        ttxt.set_text(f" t = {t:6.2f}")
        dot.set_data([t], [float(np.interp(t, tsY, ycg))])
        cur.set_xdata([t])
        return []

    if a.frames_dir is None and shutil.which("ffmpeg"):
        print("encoding with ffmpeg (libx264) ...")
        anim = FuncAnimation(fig, draw, frames=len(sel), blit=False)
        w = FFMpegWriter(fps=a.fps, codec="libx264",
                         extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
        anim.save(out, writer=w)
        print("wrote " + out)
    else:
        fd = a.frames_dir or (os.path.splitext(out)[0] + "_frames")
        os.makedirs(fd, exist_ok=True)
        for k in range(len(sel)):
            draw(k)
            fig.savefig(os.path.join(fd, f"frame_{k:04d}.png"))
            if k % 50 == 0:
                print(f"frame {k}/{len(sel)}")
        print("PNG frames in " + fd)
        print(f"then: ffmpeg -framerate {a.fps:g} -i {fd}/frame_%04d.png "
              f"-c:v libx264 -pix_fmt yuv420p -crf 18 {out}")


if __name__ == "__main__":
    main()
