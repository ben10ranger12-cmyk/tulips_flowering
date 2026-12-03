"""
3D Tulips flowering  -  black background, no text, camera orbit.

  Stage 1  a glowing wire NET grows: floor grid ripples, stems rise,
           leaves unfurl, closed buds appear (only net lines, no colour)
  Stage 2  colours are poured into the net tulip by tulip while the petals
           open in 3D
  Stage 3  everything keeps swaying, sparkles float up, camera keeps orbiting

Needs:  pip install numpy matplotlib
Run  :  python tulips_flowering_3d.py
Save :  python tulips_flowering_3d.py --save tulips.gif --seconds 30 --fps 20
        (a .mp4 also works if ffmpeg is installed)
"""
import argparse
import itertools
import time

import numpy as np
import matplotlib

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

# ------------------------------------------------------------------ helpers
NET = np.array([0.30, 0.85, 1.00])           # colour of the glowing net
LIGHT = np.array([0.40, -0.50, 0.80])
LIGHT /= np.linalg.norm(LIGHT)

T_GROW = 2.8        # first stem starts growing
T_COLOUR = 10.5     # colours start to be added


def sstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def norm(v):
    return v / (np.linalg.norm(v) + 1e-9)


def quads(P):
    """(nu+1, nv+1, 3) grid of points -> (nu*nv, 4, 3) quads."""
    q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], axis=2)
    return q.reshape(-1, 4, 3)


def uq(u, nv):
    """per-quad u value for a grid whose u runs along the first axis."""
    mid = 0.5 * (u[:-1] + u[1:])                     # (nu, 1)
    return np.broadcast_to(mid, (mid.shape[0], nv)).reshape(-1)


# ------------------------------------------------------------------ tulip
class Tulip:
    NU_P, NV_P = 8, 5      # petal resolution
    NU_L, NV_L = 8, 4       # leaf resolution
    N_STEM, SIDES = 12, 6

    def __init__(self, cx, cy, height, scale, color, index, rng):
        self.cx, self.cy = cx, cy
        self.H, self.s = height, scale
        self.color = np.array(color, float)
        self.i = index
        self.lean = rng.uniform(-0.18, 0.18, 2)
        self.phase = rng.uniform(0, 6.28)
        self.psi = rng.uniform(0, 6.28) + np.array([0.0, 2.5])   # leaf azimuths
        self.w_leaf = np.array([0.10, 0.28])
        self.rot = rng.uniform(0, 6.28)
        self.t_grow = T_GROW + 0.9 * index
        self.t_col = T_COLOUR + 1.15 * index
        q, u, kind = self.build(0.0, static=True)
        self.n = len(q)
        self.base_rgb = self.paint(u, kind)

    # --- colours that belong to every quad (fixed in time)
    def paint(self, u, kind):
        rgb = np.zeros((len(u), 3))
        c = self.color
        light = c * 0.45 + np.array([1.0, 0.97, 0.80]) * 0.55
        for k in np.unique(kind):
            m = kind == k
            uu = u[m][:, None]
            if k == 0:                                   # stem
                rgb[m] = (1 - uu) * [0.16, 0.50, 0.22] + uu * [0.32, 0.72, 0.30]
            elif k == 1:                                 # leaves
                rgb[m] = (1 - uu) * [0.10, 0.40, 0.22] + uu * [0.35, 0.75, 0.38]
            elif k == 2:                                 # outer petals
                w = uu ** 0.8
                rgb[m] = (1 - w) * light + w * c
            else:                                        # inner petals
                w = uu ** 0.9
                rgb[m] = (1 - w) * (light * 0.5 + 0.5) + w * np.clip(c * 1.12, 0, 1)
        return np.clip(rgb, 0, 1)

    # --- time dependent state
    def state(self, t):
        g = sstep((t - self.t_grow) / 5.0)                       # stem growth
        lg = sstep((t - self.t_grow - 1.6) / 3.2)                # leaves
        fs = sstep((g - 0.72) / 0.28)                            # bud size
        c = sstep((t - self.t_col) / 2.4)                        # colour
        b = sstep((t - self.t_col - 0.5) / 3.8) * 0.9            # bloom
        if t > self.t_col + 5:
            b *= 0.95 + 0.05 * np.sin(1.2 * t + self.phase)
        return g, lg, fs, c, b

    # --- geometry
    def build(self, t, static=False):
        if static:
            g, lg, fs, c, b = 1.0, 1.0, 1.0, 1.0, 0.5
            t = 0.0
        else:
            g, lg, fs, c, b = self.state(t)
        s, H = self.s, self.H
        lx, ly = self.lean
        sx = 0.07 * H * np.sin(1.1 * t + self.phase)
        sy = 0.07 * H * np.cos(0.9 * t + self.phase)

        def centre(w):
            w = np.asarray(w)[..., None]
            return np.concatenate([
                self.cx + (lx + sx) * w ** 2,
                self.cy + (ly + sy) * w ** 2,
                H * g * w], axis=-1)

        out_q, out_u, out_k, vis = [], [], [], []

        # stem ------------------------------------------------------------
        w = np.linspace(0, 1, self.N_STEM + 1)
        C = centre(w)                                            # (N+1, 3)
        th = np.linspace(0, 2 * np.pi, self.SIDES + 1)
        rad = 0.05 * s * (1 - 0.35 * w)
        ring = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], -1)
        P = C[:, None, :] + rad[:, None, None] * ring[None]
        qq = quads(P)
        out_q.append(qq)
        out_u.append(uq(w[:, None], self.SIDES))
        out_k.append(np.zeros(len(qq), int))
        vis.append(np.full(len(qq), float(g > 0.01)))

        # leaves ----------------------------------------------------------
        u = np.linspace(0, 1, self.NU_L + 1)[:, None]
        v = np.linspace(-1, 1, self.NV_L + 1)[None, :]
        for psi, w0 in zip(self.psi, self.w_leaf):
            base = centre(np.array([w0]))[0]
            o = np.array([np.cos(psi), np.sin(psi), 0])
            h = np.array([-np.sin(psi), np.cos(psi), 0])
            L = 1.25 * s * lg
            dist = 0.95 * L * u
            hgt = L * (1.05 * u - 0.95 * u ** 2)
            wl = 0.16 * s * np.sin(np.pi * u ** 0.7) ** 0.9 * (lg > 0)
            lat = wl * v
            hgt = hgt + 0.45 * np.abs(lat)
            P = (base + o * dist[..., None] + h * lat[..., None]
                 + np.array([0, 0, 1.0]) * hgt[..., None])
            qq = quads(P)
            out_q.append(qq)
            out_u.append(uq(u, self.NV_L))
            out_k.append(np.ones(len(qq), int))
            vis.append(np.full(len(qq), float(lg > 0.01)))

        # flower ----------------------------------------------------------
        top = C[-1]
        a = norm(np.array([2 * (lx + sx), 2 * (ly + sy), max(H * g, 1e-3)]))
        e1 = norm(np.cross(a, [0, 1, 0]))
        e2 = np.cross(a, e1)
        size = s * fs * 1.4
        u = np.linspace(0, 1, self.NU_P + 1)[:, None]
        v = np.linspace(-1, 1, self.NV_P + 1)[None, :]
        for ring_id in (0, 1):                      # 0 = outer, 1 = inner
            bb = b * (1.0 if ring_id == 0 else 0.88)
            rscale = 1.0 if ring_id == 0 else 0.90
            Hp = 0.98 if ring_id == 0 else 0.92
            for k in range(3):
                phi = self.rot + k * 2 * np.pi / 3 + ring_id * np.pi / 3
                rc = 0.34 * np.sin(np.pi * u ** 0.9)
                ro = 0.12 * np.sin(np.pi * u) + 0.62 * u ** 1.7
                r = ((1 - bb) * rc + bb * ro) * rscale * size
                z = Hp * size * ((1 - bb) * u + bb * u * (1 - 0.35 * u))
                wc = 0.92 * rc
                wo = 0.36 * np.sin(np.pi * u ** 0.6) ** 0.8
                wd = ((1 - bb) * wc + bb * wo) * size
                lat = wd * v
                kk = 1.8 * (1 - bb) + 1.0 * bb
                radial = r - kk * lat ** 2 / max(size, 1e-3) * (size > 1e-3)
                d = np.cos(phi) * e1 + np.sin(phi) * e2
                tg = -np.sin(phi) * e1 + np.cos(phi) * e2
                P = (top + a * z[..., None] + d * radial[..., None]
                     + tg * lat[..., None])
                qq = quads(P)
                out_q.append(qq)
                out_u.append(uq(u, self.NV_P))
                out_k.append(np.full(len(qq), 2 + ring_id))
                vis.append(np.full(len(qq), float(fs > 0.01)))

        self.head = top + a * 0.5 * size
        self.fs, self.c = fs, c
        return (np.concatenate(out_q), np.concatenate(out_u),
                np.concatenate(out_k)) if static else (
            np.concatenate(out_q), np.concatenate(vis), c)


# ------------------------------------------------------------------ scene
rng = np.random.default_rng(7)
spec = [  # x, y, stem height, scale, colour
    (0.00, 0.00, 2.30, 1.15, (0.93, 0.13, 0.25)),    # red
    (1.70, 0.55, 1.80, 1.00, (1.00, 0.78, 0.12)),    # yellow
    (-1.60, 0.70, 1.95, 1.05, (0.96, 0.35, 0.68)),   # pink
    (-0.70, -1.60, 1.65, 0.95, (0.60, 0.28, 0.85)),  # purple
    (1.05, -1.55, 1.95, 1.00, (1.00, 0.52, 0.12)),   # orange
]
tulips = [Tulip(x, y, h, s, c, i, rng) for i, (x, y, h, s, c) in enumerate(spec)]
counts = [t.n for t in tulips]
base_rgb = np.concatenate([t.base_rgb for t in tulips])

# floor net
G = 17
gx = np.linspace(-3.4, 3.4, G)
FX, FY = np.meshgrid(gx, gx)
FR = np.hypot(FX, FY)

# sparkles
NS = 130
sp_x = rng.uniform(-3, 3, NS)
sp_y = rng.uniform(-3, 3, NS)
sp_z = rng.uniform(0, 3.6, NS)
sp_v = rng.uniform(0.12, 0.40, NS)
sp_ph = rng.uniform(0, 6.28, NS)
sp_sz = rng.uniform(4, 16, NS)
sp_col = np.array([[0.7, 0.9, 1.0]] * NS)
pick = rng.integers(0, len(tulips), NS)
sp_col = np.where((rng.random(NS) < 0.6)[:, None],
                  np.array([t.color for t in tulips])[pick] * 0.6 + 0.4, sp_col)

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(9, 7), facecolor="black")
ax = fig.add_axes([0, 0, 1, 1], projection="3d", facecolor="black")
ax.set_axis_off()
ax.set_xlim(-2.6, 2.6)
ax.set_ylim(-2.6, 2.6)
ax.set_zlim(0, 3.7)
ax.set_box_aspect((5.2, 5.2, 3.7), zoom=1.5)

floor = Line3DCollection([np.zeros((2, 3))], linewidths=0.6)
ax.add_collection3d(floor)
halo = ax.scatter(np.zeros(len(tulips)), np.zeros(len(tulips)), np.zeros(len(tulips)),
                  s=np.ones(len(tulips)), depthshade=False, linewidths=0)
flowers = Poly3DCollection([np.zeros((4, 3))], linewidths=0.55)
ax.add_collection3d(flowers)
spark = ax.scatter(sp_x, sp_y, sp_z, s=sp_sz, depthshade=False, linewidths=0)


def draw_scene(t):
    # ---- floor net (ripples)
    z = -0.03 + 0.05 * np.sin(2.4 * FR - 2.2 * t) * np.exp(-0.28 * FR)
    Pf = np.stack([FX, FY, z], -1)
    segs = np.concatenate([
        np.stack([Pf[:, :-1], Pf[:, 1:]], 2).reshape(-1, 2, 3),
        np.stack([Pf[:-1, :], Pf[1:, :]], 2).reshape(-1, 2, 3)])
    mid = segs.mean(1)
    rr = np.hypot(mid[:, 0], mid[:, 1])
    appear = sstep((t - 0.2 - rr * 0.35) / 1.2)         # spreads from centre
    fa = appear * np.clip(1 - rr / 4.4, 0, 1) ** 1.4 * 0.75
    fc = np.zeros((len(segs), 4))
    fc[:, :3] = NET * 0.85
    fc[:, 3] = fa
    floor.set_segments(segs)
    floor.set_color(fc)

    # ---- tulips
    qs, vs, cs = [], [], []
    heads, hc, hs = [], [], []
    for tp, n in zip(tulips, counts):
        q, vis, c = tp.build(t)
        qs.append(q)
        vs.append(vis)
        cs.append(np.full(n, c))
        heads.append(tp.head)
        hc.append(tp.color)
        hs.append((tp.fs, c, tp.s))
    Q = np.concatenate(qs)
    vis = np.concatenate(vs)
    cf = np.concatenate(cs)

    nrm = np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    lit = 0.40 + 0.60 * np.abs(nrm @ LIGHT)
    face = np.empty((len(Q), 4))
    face[:, :3] = np.clip(base_rgb * lit[:, None], 0, 1)
    face[:, 3] = vis * cf * 0.97
    edge = np.empty((len(Q), 4))
    m = cf[:, None]
    edge[:, :3] = (1 - m) * NET + m * np.clip(base_rgb * 0.55, 0, 1)
    edge[:, 3] = vis * (0.95 - 0.62 * cf)
    flowers.set_verts(Q)
    flowers.set_facecolor(face)
    flowers.set_edgecolor(edge)

    # ---- soft halos behind the heads
    H = np.array(heads)
    hcol = np.zeros((len(H), 4))
    hcol[:, :3] = np.array(hc)
    hcol[:, 3] = [0.10 * f * c for f, c, _ in hs]
    halo._offsets3d = (H[:, 0], H[:, 1], H[:, 2])
    halo.set_sizes(np.array([2600 * s * f for f, _, s in hs]))
    halo.set_facecolor(hcol)

    # ---- sparkles
    zz = (sp_z + sp_v * t) % 3.7
    xx = sp_x + 0.15 * np.sin(0.7 * t + sp_ph)
    yy = sp_y + 0.15 * np.cos(0.6 * t + sp_ph)
    tw = 0.15 + 0.85 * np.sin(2.0 * t + sp_ph) ** 2
    sc = np.zeros((NS, 4))
    sc[:, :3] = sp_col
    sc[:, 3] = tw * 0.8 * sstep((t - 1.0) / 2.0)
    spark._offsets3d = (xx, yy, zz)
    spark.set_facecolor(sc)

    # ---- camera
    ax.view_init(elev=19 + 8 * np.sin(0.22 * t), azim=-58 + 7.5 * t)


# ------------------------------------------------------------------ run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", help="write a .gif or .mp4 instead of opening a window")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    if args.save:
        frames = int(args.seconds * args.fps)

        def upd(f):
            draw_scene(f / args.fps)
            return ()

        ani = FuncAnimation(fig, upd, frames=frames, interval=1000 / args.fps)
        ani.save(args.save, fps=args.fps, dpi=90,
                 savefig_kwargs={"facecolor": "black"})
        print("saved", args.save)
        return

    t0 = time.perf_counter()

    def upd(_):
        draw_scene(time.perf_counter() - t0)    # real-time clock: speed stays natural
        return ()

    global ani_live
    ani_live = FuncAnimation(fig, upd, frames=itertools.count(), interval=20,
                             cache_frame_data=False, blit=False)
    plt.show()


if __name__ == "__main__":
    main()