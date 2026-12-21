"""Shop-drawing PDF: exploded overview with parts list, then one dimensioned page per body."""

import datetime
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import build123d
import numpy as np
from build123d import GeomType, Location, Plane, Vector
from fpdf import FPDF
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepLib import BRepLib
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Line
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.TopAbs import TopAbs_EDGE, TopAbs_Orientation
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

EPS = 0.05
SCALES = (10, 5, 2, 1, 0.5, 0.4, 0.2, 0.1, 0.05, 0.04, 0.02, 0.01, 0.005, 0.002)
# view (axis, sign) -> (horizontal axis, horizontal flip, vertical axis); viewer sits at sign * axis
VIEWS = {
    (2, 1): (0, 1, 1),
    (2, -1): (0, -1, 1),
    (1, -1): (0, 1, 2),
    (1, 1): (0, -1, 2),
    (0, -1): (1, -1, 2),
    (0, 1): (1, 1, 2),
}
NAMES = {
    (2, 1): "Face view",
    (2, -1): "Back face view",
    (1, -1): "Bottom edge view",
    (1, 1): "Top edge view",
    (0, -1): "Left edge view",
    (0, 1): "Right edge view",
}
FONT = "helvetica"


def n(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def txt(s: str) -> str:
    return s.encode("latin-1", "replace").decode("latin-1")


def is_hw(label: str) -> bool:
    return label.rsplit("/", 1)[-1].startswith("hw_")


@dataclass
class Feat:
    view: tuple[int, int]
    text: str  # empty: ordinates only, no tag
    pts: list[tuple[float, float, float]]  # points that get ordinate dims
    at: tuple[float, float, float]  # tag position
    r: float = 0.0  # hole radius
    box: tuple[tuple[float, ...], tuple[float, ...]] | None = None  # cutout bbox
    depth: float = 0.0  # 0: through


@dataclass
class Body:
    num: int
    label: str
    shape: build123d.Shape
    local: Any
    size: tuple[float, float, float]
    hw: bool
    feats: list[Feat] = field(default_factory=list)
    angled: int = 0
    tri: Any = None  # cached tessellation

    @property
    def dims(self) -> list[float]:
        return sorted(self.size, reverse=True)

    @property
    def holes(self) -> int:
        return sum(f.r > 0 for f in self.feats)


def localise(s: build123d.Shape, x: Vector, z: Vector) -> tuple[build123d.Shape, tuple]:
    m = s.moved(Location(Plane(origin=(0, 0, 0), x_dir=x, z_dir=z)).inverse())
    bb = m.bounding_box()
    return m.moved(Location(-bb.min)), (bb.size.X, bb.size.Y, bb.size.Z)


def frame(s: build123d.Shape, hw: bool) -> tuple[build123d.Shape, tuple]:
    """Move the body into its own frame: z is the normal of its largest planar face, x its longest straight edge."""
    planes: list[list] = []
    for f in s.faces():
        if f.geom_type == GeomType.PLANE:
            nv = f.normal_at()
            g = next((g for g in planes if abs(g[0].dot(nv)) > 0.9999), None)
            if g:
                g[1] += f.area
            else:
                planes.append([nv, f.area])
    nv = max(planes, key=lambda g: g[1])[0] if planes else Vector(0, 0, 1)
    lines = [
        e
        for e in s.edges()
        if e.geom_type == GeomType.LINE and abs(e.tangent_at(0).dot(nv)) < 1e-3
    ]
    u = (
        max(lines, key=lambda e: e.length).tangent_at(0)
        if lines
        else Plane(origin=(0, 0, 0), z_dir=nv).x_dir
    )
    u = (u - nv * u.dot(nv)).normalized()
    m, size = localise(s, u, nv)
    if hw:  # longest side along x, shortest along z: a side view of a dowel or bolt
        axes = [u, nv.cross(u), nv]
        a, b, _ = (axes[i] for i in sorted(range(3), key=lambda i: -size[i]))
        m, size = localise(s, a, a.cross(b))
    return m, size


def features(b: Body) -> None:
    """Find holes (cylindrical cuts along a body axis) and cutouts or pockets facing the thickness axis."""
    m, size = b.local, b.size
    cyl: dict[tuple, list] = {}
    for f in m.faces():
        sf = BRepAdaptor_Surface(f.wrapped)
        if sf.GetType() == GeomAbs_Cylinder:
            if f.wrapped.Orientation() != TopAbs_Orientation.TopAbs_REVERSED:
                continue  # convex: rounded corner or boss
            cy = sf.Cylinder()
            d, o = cy.Axis().Direction(), cy.Axis().Location()
            dv = (d.X(), d.Y(), d.Z())
            i = next((i for i in range(3) if abs(dv[i]) > 0.9999), None)
            if i is None:
                b.angled += 1
                continue
            c = [o.X(), o.Y(), o.Z()]
            c[i] = 0.0
            bb = f.bounding_box()
            lo, hi = tuple(bb.min)[i], tuple(bb.max)[i]
            span = sf.LastUParameter() - sf.FirstUParameter()
            g = cyl.setdefault(
                (i, *(round(v, 2) for v in c), round(cy.Radius(), 3), round(lo, 1)),
                [c, cy.Radius(), lo, hi, 0.0],
            )
            g[2], g[3], g[4] = min(g[2], lo), max(g[3], hi), g[4] + span
        elif f.geom_type == GeomType.PLANE and not b.hw:
            plane_feats(b, f, m, size)
    chains: dict[tuple, list] = {}
    for key, (c, r, lo, hi, span) in cyl.items():
        if span >= 2 * math.pi - 0.02:
            chains.setdefault(key[:4], []).append((c, r, lo, hi, key[0]))
    for segs in chains.values():
        i = segs[0][4]
        top, cover = 0.0, True  # do the coaxial pieces together run through the body?
        for _, _, lo, hi, _ in sorted(segs, key=lambda s: s[2]):
            cover &= lo <= top + EPS
            top = max(top, hi)
        cover &= top >= size[i] - EPS
        thin = min(s[1] for s in segs)
        for c, r, lo, hi, _ in segs:
            pt = tuple(c)
            dp = hi - lo
            if cover and r == thin:
                view, text, dp = (i, 1), f"Ø{n(2 * r)} through", 0.0
            elif hi >= size[i] - EPS:
                view, text = (i, 1), f"Ø{n(2 * r)} × {n(dp)} deep"
            elif lo <= EPS:
                view, text = (i, -1), f"Ø{n(2 * r)} × {n(dp)} deep"
            else:
                continue
            b.feats.append(Feat(view, text, [pt], pt, r, depth=dp))
    holes = [f for f in b.feats if f.r]
    b.feats = [f for f in b.feats if not (f.box and any(near(f, h) for h in holes))]


def near(pocket: Feat, hole: Feat) -> bool:
    (x0, y0, _), (x1, y1, _) = pocket.box  # ty: ignore[not-iterable]
    return (
        pocket.view == hole.view
        and abs((x0 + x1) / 2 - hole.at[0]) < hole.r
        and abs((y0 + y1) / 2 - hole.at[1]) < hole.r
    )


def plane_feats(b: Body, f: build123d.Face, m: Any, size: tuple) -> None:
    nv = tuple(f.normal_at())
    if abs(nv[2]) < 0.9999:
        return
    s, bb = (1 if nv[2] > 0 else -1), f.bounding_box()
    z = bb.min.Z
    lo, hi = (bb.min.X, bb.min.Y, z), (bb.max.X, bb.max.Y, z)
    outer = f.outer_wire().edges()
    if all(e.geom_type == GeomType.CIRCLE for e in outer):
        return  # hole bottom or counterbore ring
    if (s > 0 and abs(z - size[2]) < EPS) or (s < 0 and abs(z) < EPS):
        if s < 0:
            return
        if len(outer) != 4 or any(e.geom_type != GeomType.LINE for e in outer):
            pts = [tuple(v) for v in f.outer_wire().vertices()]
            b.feats.append(Feat((2, 1), "", pts, lo))
        for w in f.inner_wires():
            if all(e.geom_type == GeomType.CIRCLE for e in w.edges()):
                continue
            c = build123d.Face(w).center()
            if m.is_inside(Vector(c.X, c.Y, 0.1)):
                continue  # blind pocket: its floor is reported instead
            wb = w.bounding_box()
            lo, hi = (wb.min.X, wb.min.Y, z), (wb.max.X, wb.max.Y, z)
            text = f"Cutout {n(hi[0] - lo[0])} × {n(hi[1] - lo[1])} through"
            b.feats.append(Feat((2, 1), text, [lo, hi], lo, box=(lo, hi)))
    elif EPS < z < size[2] - EPS:
        depth = size[2] - z if s > 0 else z
        text = f"Pocket {n(hi[0] - lo[0])} × {n(hi[1] - lo[1])}, {n(depth)} deep"
        b.feats.append(Feat((2, s), text, [lo, hi], lo, box=(lo, hi), depth=depth))


def to2d(view: tuple[int, int], size: tuple, p: tuple) -> tuple[float, float]:
    ha, hs, va = VIEWS[view]
    return (p[ha] if hs > 0 else size[ha] - p[ha]), p[va]


def poly(e: build123d.Edge, tol: float) -> list[tuple[float, float]]:
    c = BRepAdaptor_Curve(e.wrapped)
    if c.GetType() == GeomAbs_Line:
        pts = [c.Value(c.FirstParameter()), c.Value(c.LastParameter())]
    else:
        q = GCPnts_QuasiUniformDeflection(c, tol)
        pts = [q.Value(i) for i in range(1, q.NbPoints() + 1)]
    return [(p.X(), p.Y()) for p in pts]


def silhouette(shape: build123d.Shape, vv: Vector, c: Vector, tol: float) -> list:
    """Polylines of the visible edges seen along -vv, with hidden lines removed (no slow edge merge)."""
    algo = HLRBRep_Algo()
    algo.Add(shape.wrapped)
    ax = gp_Ax2()
    ax.SetAxis(gp_Ax1(gp_Pnt(*tuple(c + vv * 1e4)), gp_Dir(*tuple(vv))))
    ax.SetYDirection(gp_Dir(0, 0, 1))
    algo.Projector(HLRAlgo_Projector(ax))
    algo.Update()
    algo.Hide()
    h = HLRBRep_HLRToShape(algo)
    out = []
    for sh in (h.VCompound(), h.Rg1LineVCompound(), h.OutLineVCompound()):
        ex = None if sh.IsNull() else TopExp_Explorer(sh, TopAbs_EDGE)
        while ex and ex.More():
            e = TopoDS.Edge(ex.Current())
            BRepLib.BuildCurves3d_s(e, 1e-6)
            out.append(poly(build123d.Edge(e), tol))
            ex.Next()
    return out


def tag_name(i: int) -> str:
    return chr(65 + i % 26) * (i // 26 + 1)


def scale_name(s: float) -> str:
    return f"{n(s)}:1" if s >= 1 else f"1:{n(1 / s)}"


class PDF(FPDF):
    project = ""

    def footer(self) -> None:
        self.set_draw_color(150)
        self.set_line_width(0.2)
        self.line(10, 199, 287, 199)
        self.set_font(FONT, "", 8)
        self.set_text_color(90)
        self.text(10, 204, txt(fit(self, self.project, 180)))
        self.text(215, 204, datetime.date.today().isoformat())
        self.set_xy(255, 201)
        self.cell(20, 4, f"Page {self.page_no()}/{{nb}}")
        self.set_text_color(0)


def fit(pdf: FPDF, s: str, w: float) -> str:
    while pdf.get_string_width(s) > w and len(s) > 2:
        s = s[:-2] + "."
    return s


def arrow(pdf: FPDF, x: float, y: float, dx: float, dy: float) -> None:
    """Filled arrow head with its tip at (x, y), pointing along the unit vector (dx, dy)."""
    px, py = -dy * 0.7, dx * 0.7
    bx, by = x - dx * 2.4, y - dy * 2.4
    pdf.polygon([(x, y), (bx + px, by + py), (bx - px, by - py)], style="F")


def dim_h(pdf: FPDF, x0: float, x1: float, y: float, top: float, text: str) -> None:
    pdf.set_line_width(0.15)
    for x in (x0, x1):
        pdf.line(x, top - 1, x, y - 1.5)
    pdf.line(x0, y, x1, y)
    pdf.set_fill_color(0)
    arrow(pdf, x0, y, -1, 0)
    arrow(pdf, x1, y, 1, 0)
    pdf.set_font(FONT, "", 8)
    pdf.text((x0 + x1) / 2 - pdf.get_string_width(text) / 2, y - 1, text)


def dim_v(pdf: FPDF, y0: float, y1: float, x: float, left: float, text: str) -> None:
    pdf.set_line_width(0.15)
    for y in (y0, y1):
        pdf.line(left + 1, y, x + 1.5, y)
    pdf.line(x, y0, x, y1)
    pdf.set_fill_color(0)
    arrow(pdf, x, y0, 0, -1)
    arrow(pdf, x, y1, 0, 1)
    pdf.set_font(FONT, "", 8)
    cy = (y0 + y1) / 2
    with pdf.rotation(90, x + 2.6, cy):
        pdf.text(x + 2.6 - pdf.get_string_width(text) / 2, cy, text)


def levels(ts: list[float]) -> list[int]:
    """Stagger ordinate labels: text sits beside its line, so a line may not cross a label to its left."""
    placed: list[tuple[float, int]] = []
    out = {}
    for t in sorted(ts, reverse=True):
        k = 0
        while any(0 <= tp - t < 2.9 and kp >= k for tp, kp in placed):
            k += 1
        placed.append((t, k))
        out[t] = k
    return [out[t] for t in ts]


@dataclass
class View:
    key: tuple[int, int]
    W: float
    H: float
    vis: list
    hid: list
    feats: list[Feat]

    def ords(self, size: tuple) -> tuple[list[float], list[float]]:
        xs, ys = set(), set()
        for f in self.feats:
            for p in f.pts:
                h, v = to2d(self.key, size, p)
                xs.add(round(h, 1))
                ys.add(round(v, 1))
        return (
            sorted(x for x in xs if EPS < x < self.W - EPS),
            sorted(y for y in ys if EPS < y < self.H - EPS),
        )


def make_views(b: Body) -> list[View]:
    keys = sorted({(2, 1)} | {f.view for f in b.feats}, key=list(VIEWS).index)
    out = []
    ctr = Vector(*(s / 2 for s in b.size))
    for k in keys:
        ha, _, va = VIEWS[k]
        d = Vector(*(k[1] if i == k[0] else 0 for i in range(3)))
        up = Vector(*(1 if i == va else 0 for i in range(3)))
        o = b.local.drawing_view(ctr + d * (max(b.size) * 3 + 10), up, ctr)
        W, H = b.size[ha], b.size[va]
        out.append(
            View(
                k,
                W,
                H,
                list(o.visible),
                list(o.hidden),
                [f for f in b.feats if f.view == k],
            )
        )
    return out


@dataclass
class Plan:
    v: View
    s: float
    lx: int
    ly: int
    ml: float
    mb: float
    bw: float
    bh: float


def plan(pdf: FPDF, v: View, s: float, size: tuple) -> Plan:
    xs, ys = v.ords(size)
    pdf.set_font(FONT, "", 7)
    tw = max((pdf.get_string_width(n(x)) for x in xs + ys), default=0) + 1.5
    lx = max(levels([x * s for x in xs]), default=-1) + 1
    ly = max(levels([-y * s for y in ys]), default=-1) + 1
    ml, mb = 3 + ly * (tw + 1.5), 3 + lx * (tw + 1.5)
    return Plan(v, s, lx, ly, ml, mb, ml + v.W * s + 10, 14 + v.H * s + mb)


def pack(blocks: list[tuple[float, float]], w: float, h: float) -> list | None:
    x = y = rowh = 0.0
    pos = []
    for bw, bh in blocks:
        if x and x + bw > w:
            x, y, rowh = 0.0, y + rowh + 5, 0.0
        if bw > w:
            return None
        pos.append((x, y))
        x, rowh = x + bw + 5, max(rowh, bh)
    return pos if y + rowh <= h else None


def draw_view(
    pdf: PDF, pl: Plan, ox: float, oy: float, size: tuple, tags: dict
) -> None:
    """oy is the top of the block; the part is drawn at (ox + ml, oy + 14)."""
    v, s = pl.v, pl.s
    px, py = ox + pl.ml, oy + 14

    def P(h: float, vv: float) -> tuple[float, float]:
        return px + h * s, py + (v.H - vv) * s

    def lines(edges: list, width: float, dash: bool) -> None:
        pdf.set_line_width(width)
        pdf.set_draw_color(0 if not dash else 120)
        pdf.set_dash_pattern(1.2, 0.8) if dash else pdf.set_dash_pattern()
        for e in edges:
            pts = [P(x + v.W / 2, y + v.H / 2) for x, y in poly(e, 0.05 / s)]
            if len(pts) > 1:
                pdf.polyline(pts)
        pdf.set_dash_pattern()
        pdf.set_draw_color(0)

    lines(v.hid, 0.12, True)
    lines(v.vis, 0.4, False)
    pdf.set_font(FONT, "B", 8)
    pdf.text(ox, oy + 4, NAMES[v.key])
    dim_h(pdf, px, px + v.W * s, py - 4, py, n(v.W))
    dim_v(pdf, py, py + v.H * s, px + v.W * s + 4, px + v.W * s, n(v.H))
    # datum mark at the bottom-left corner
    pdf.set_line_width(0.2)
    pdf.set_fill_color(0)
    pdf.circle(px, py + v.H * s, 0.7, style="F")
    xs, ys = v.ords(size)
    pdf.set_font(FONT, "", 7)
    pdf.set_draw_color(150)
    pdf.set_text_color(0)
    tw = max((pdf.get_string_width(n(x)) for x in xs + ys), default=0) + 1.5
    base = py + v.H * s + 1.5
    for x, k in zip(xs, levels([x * s for x in xs]), strict=True):
        end = base + k * (tw + 1.5) + tw
        pdf.set_line_width(0.1)
        pdf.line(px + x * s, py, px + x * s, end)
        with pdf.rotation(90, px + x * s + 2.3, end):
            pdf.text(px + x * s + 2.3, end, n(x))
    for y, k in zip(ys, levels([-y * s for y in ys]), strict=True):
        end = px - 1.5 - k * (tw + 1.5) - tw
        yy = py + (v.H - y) * s
        pdf.set_line_width(0.1)
        pdf.line(px + v.W * s, yy, end, yy)
        pdf.text(end + 0.2, yy - 0.4, n(y))
    pdf.set_draw_color(0)
    for f in v.feats:
        h, vv = to2d(v.key, size, f.at)
        x, y = P(h, vv)
        if f.r:
            pdf.set_line_width(0.1)
            pdf.line(x - 1.2, y, x + 1.2, y)
            pdf.line(x, y - 1.2, x, y + 1.2)
        if f.text:
            pdf.set_font(FONT, "B", 8)
            dx = f.r * s + 0.6 if f.r else 1
            pdf.text(x + dx, y - dx if f.r else y + 3, tags[(v.key, f.text)])


def legend(b: Body, views: list[View], tags: dict) -> list[tuple[str, str]]:
    """Lines (style, text): a tag per feature group, then distances from the datum corner and to the far edges."""
    out: list[tuple[str, str]] = []
    for v in views:
        if not v.feats or not any(f.text for f in v.feats):
            continue
        out.append(("B", f"{NAMES[v.key]} (datum: bottom-left)"))
        groups: dict[str, list[Feat]] = {}
        for f in v.feats:
            if f.text:
                groups.setdefault(f.text, []).append(f)
        for text, fs in groups.items():
            t = tags[(v.key, text)]
            out.append(
                ("B", f"{t}  {len(fs)}× {text}" if len(fs) > 1 else f"{t}  {text}")
            )
            pos = []
            for f in fs:
                if f.box:
                    (h0, v0), (h1, v1) = (to2d(v.key, b.size, p) for p in f.box)
                    h0, h1, v0, v1 = min(h0, h1), max(h0, h1), min(v0, v1), max(v0, v1)
                    out.append(
                        (
                            "",
                            f"   X {n(h0)}-{n(h1)}  Y {n(v0)}-{n(v1)}  edges: L {n(h0)} R {n(v.W - h1)} B {n(v0)} T {n(v.H - v1)}",
                        )
                    )
                else:
                    h, vv = to2d(v.key, b.size, f.at)
                    pos.append((h, vv))
                    out.append(
                        (
                            "",
                            f"   X {n(h)}  Y {n(vv)}  edges: L {n(h)} R {n(v.W - h)} B {n(vv)} T {n(v.H - vv)}",
                        )
                    )
            for ax, name in ((0, "X"), (1, "Y")):
                u = sorted({round(p[ax], 1) for p in pos})
                if len(u) > 1:
                    gaps = ", ".join(n(b - a) for a, b in itertools.pairwise(u))
                    out.append(("", f"   spacing {name}: {gaps}"))
    return out


def free_box(blocks: list[tuple[float, float, float, float]]) -> tuple | None:
    """Largest-first search for a free rectangle in the drawing area, nearest the bottom right."""
    for w, h in ((100, 70), (85, 60), (75, 52)):
        for y in range(195 - h, 25, -4):
            for x in range(200 - w, 9, -4):
                if all(
                    x + w <= bx or bx + bw <= x or y + h <= by or by + bh <= y
                    for bx, by, bw, bh in blocks
                ):
                    return x, y, w, h
    return None


def body_page(pdf: PDF, b: Body, loc: "Locator", view: int | None) -> None:
    pdf.add_page()
    pdf.set_font(FONT, "B", 14)
    d = b.dims
    pdf.text(
        10,
        17,
        txt(fit(pdf, f"{b.num}: {b.label}, {n(d[0])} × {n(d[1])} × {n(d[2])} mm", 200)),
    )
    views = make_views(b)
    # one sequential tag per distinct (view, text)
    tags: dict = {}
    for v in views:
        for f in v.feats:
            if f.text:
                tags.setdefault((v.key, f.text), tag_name(len(tags)))
    lg = legend(b, views, tags)
    aw, ah = 190.0, 166.0
    pls = None
    for s in SCALES:
        pls = [plan(pdf, v, s, b.size) for v in views]
        pos = pack([(p.bw, p.bh) for p in pls], aw, ah)
        if pos:
            break
    assert pls
    if not pos:
        pos = [(0, 0)] * len(pls)
    s = pls[0].s
    pdf.set_font(FONT, "", 9)
    pdf.text(
        10,
        23,
        f"Scale {scale_name(s)}   Dimensions in mm   Datum: bottom-left corner of each view",
    )
    for pl, (x, y) in zip(pls, pos, strict=True):
        pdf.set_text_color(0)
        draw_view(pdf, pl, 10 + x, 27 + y, b.size, tags)
    pdf.set_text_color(0)
    x0, y, step = 204.0, 30.0, 3.7
    pdf.set_font(FONT, "B", 9)
    pdf.text(x0, 27, "Holes and cutouts" if not b.hw else "Hardware")
    blocks = [
        (10 + x, 27 + y, pl.bw, pl.bh) for pl, (x, y) in zip(pls, pos, strict=True)
    ]
    box = free_box(blocks)
    ymax = 194
    if not box:
        box, ymax = (x0, 137, 83, 57), 133
    loc.draw(pdf, b, view, box)
    if b.hw:
        pdf.set_font(FONT, "", 8)
        pdf.text(x0, y, "Overall size only.")
    if b.angled:
        lg.append(("", f"{b.angled} angled hole face(s) not dimensioned"))
    if not lg and not b.hw:
        pdf.set_font(FONT, "", 8)
        pdf.text(x0, y, "None")
    for st, line in lg:
        if y > ymax:
            ymax = 194
            pdf.add_page()
            pdf.set_font(FONT, "B", 10)
            pdf.text(10, 17, txt(f"{b.num}: {b.label}  (feature list, continued)"))
            y = 30
        pdf.set_font(FONT, st, 7)
        pdf.text(x0, y, txt(fit(pdf, line, 287 - x0)))
        y += step


def explode(bodies: list[Body], factor: float = 0.4) -> list[Vector]:
    boxes = [b.shape.bounding_box() for b in bodies]
    span = max(
        max(tuple(bb.max)[a] for bb in boxes) - min(tuple(bb.min)[a] for bb in boxes)
        for a in range(3)
    )
    offs = [[0.0] * 3 for _ in bodies]
    for a in range(3):
        cs = [(tuple(bb.min)[a] + tuple(bb.max)[a]) / 2 for bb in boxes]
        rank: dict[float, int] = {}
        for i, c in enumerate(u := sorted(set(cs))):  # values within 1 mm share a rank
            rank[c] = (rank[u[i - 1]] + (c - u[i - 1] >= 1)) if i else 0
        top = max(rank.values())
        for o, c in zip(offs, cs, strict=True):
            o[a] = (rank[c] / top - 0.5) * span * factor if top else 0.0
    return [Vector(*o) for o in offs]


def tp(p: tuple, sz: tuple, sw: bool, f: tuple) -> tuple:
    p = (p[1], p[0], p[2]) if sw else p
    return tuple(sz[a] - p[a] if f[a] else p[a] for a in range(3))


def descs(b: Body, sw: bool, f: tuple) -> list[tuple[tuple, tuple]]:
    """Features of b with its frame swapped in x/y (sw) and flipped along the axes in f."""
    sz = (b.size[1], b.size[0], b.size[2]) if sw else b.size
    out = []
    for ft in b.feats:
        ax, side = ft.view
        if ft.r:
            ax = (1, 0, 2)[ax] if sw else ax
            p = tp(ft.at, sz, sw, f)
            pos = tuple(c for a, c in enumerate(p) if a != ax)
            side = 0 if not ft.depth else -side if f[ax] else side
            out.append((("h", ax, side), (*pos, ft.r, ft.depth)))
        elif ft.box:
            (x0, y0, _), (x1, y1, _) = (tp(p, sz, sw, f) for p in ft.box)
            side = 0 if not ft.depth else -ft.view[1] if f[2] else ft.view[1]
            out.append(
                (
                    ("b", side),
                    (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), ft.depth),
                )
            )
        else:
            out += [(("o",), tp(p, sz, sw, f)[:2]) for p in ft.pts]
    return out


def same(x: list, y: list) -> bool:
    y = list(y)
    for d, v in x:
        j = next(
            (
                j
                for j, (e, w) in enumerate(y)
                if e == d and all(abs(p - q) <= 0.1 for p, q in zip(v, w, strict=True))
            ),
            None,
        )
        if j is None:
            return False
        y.pop(j)
    return not y


def match(a: Body, b: Body) -> int:
    """1: b is a copy of a (turned or flipped over). 2: b is only a mirror image of a. 0: different."""
    va, vb = a.local.volume, b.local.volume
    if (
        a.angled != b.angled
        or len(a.feats) != len(b.feats)
        or abs(va - vb) > 1e-3 * max(va, vb)
    ):
        return 0
    found = 0
    for sw in (False, True):
        sz = (a.size[1], a.size[0], a.size[2]) if sw else a.size
        if any(abs(p - q) > 0.1 for p, q in zip(sz, b.size, strict=True)):
            continue
        for f in itertools.product((False, True), repeat=3):
            if same(descs(a, sw, f), descs(b, False, (False,) * 3)):
                if (sw + sum(f)) % 2 == 0:
                    return 1
                found = 2
    return found


def groups(bodies: list[Body]) -> list[tuple[list[Body], str]]:
    """Identical bodies: same size and the same holes and cutouts in a turned frame. Mirror images get their own row."""
    out: list[tuple[list[Body], str]] = []
    for b in bodies:
        for g, _ in out:
            if match(g[0], b) == 1:
                g.append(b)
                break
        else:
            m = next((g[0].num for g, _ in out if match(g[0], b) == 2), 0)
            out.append(([b], f"mirror of {m}" if m else ""))
    return out


def nums(g: list[Body]) -> str:
    ns, out, i = [b.num for b in g], [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
            j += 1
        out += (
            [str(ns[i])]
            if j == i
            else [f"{ns[i]}-{ns[j]}"]
            if j > i + 1
            else [str(ns[i]), str(ns[j])]
        )
        i = j + 1
    return ", ".join(out)


COLS = (("No.", 45), ("Name", 75), ("L × W × T mm", 45), ("Qty", 15), ("Note", 97))


def table(
    pdf: PDF, x: float, y: float, rows: list[tuple[list[Body], str]], ymax: float
) -> list[tuple[list[Body], str]]:
    def head(y: float) -> float:
        pdf.set_font(FONT, "B", 8)
        pdf.set_fill_color(225)
        cx = x
        for name, w in COLS:
            pdf.rect(cx, y, w, 5.5, style="DF")
            pdf.text(cx + 1, y + 3.9, name)
            cx += w
        return y + 5.5

    y = head(y)
    pdf.set_font(FONT, "", 8)
    for i, (g, note) in enumerate(rows):
        if y + 5.5 > ymax:
            return rows[i:]
        d = g[0].dims
        more = f" +{len(g) - 1}" if len(g) > 1 else ""
        name = fit(pdf, g[0].label, COLS[1][1] - 2 - pdf.get_string_width(more)) + more
        cells = (nums(g), name, f"{n(d[0])} × {n(d[1])} × {n(d[2])}", str(len(g)), note)
        cx = x
        for (_, w), c in zip(COLS, cells, strict=True):
            pdf.rect(cx, y, w, 5.5)
            pdf.text(cx + 1, y + 3.9, txt(fit(pdf, c, w - 2)))
            cx += w
        y += 5.5
    return []


VIEWERS = (
    (1, -1, 0.9),
    (-1, 1, 0.9),
    (-1, -1, 0.9),
    (1, 1, 0.9),
    (1, -1, -0.9),
    (-1, 1, -0.9),
)
GOOD, MINPX, G = (
    0.5,
    25,
    400,
)  # good view: this share and count of a body's pixels visible; grid size


def look(v: tuple) -> tuple[Vector, Vector, Vector]:
    vv = Vector(*v).normalized()
    right = (-vv).cross(Vector(0, 0, 1)).normalized()
    return vv, right, right.cross(-vv)


def mesh(b: Body, o: Vector, tol: float) -> tuple[np.ndarray, np.ndarray]:
    if b.tri is None:
        v, t = b.shape.tessellate(tol)
        b.tri = (
            np.array([tuple(p) for p in v]).reshape(-1, 3),
            np.array(t, int).reshape(-1, 3),
        )
    return b.tri[0] + np.array(tuple(o)), b.tri[1]


def raster(
    ms: list, c: np.ndarray, L: tuple, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Id buffer (nearest body per pixel, -1 empty) and the covered pixels per body, seen along L."""
    R = np.array([tuple(L[1]), tuple(L[2]), tuple(L[0])])
    zb = np.full((G, G), -np.inf)
    ib = np.full((G, G), -1)
    cov = np.zeros((len(ms), G, G), bool)
    for k, (v, t) in enumerate(ms):
        q = (v - c) @ R.T
        q[:, :2] = q[:, :2] * scale + G / 2
        for (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) in q[t]:
            d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(d) < 1e-9:
                continue
            xa, xb = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, G)
            ya, yb = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, G)
            X, Y = np.meshgrid(np.arange(xa, xb) + 0.5, np.arange(ya, yb) + 0.5)
            l0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / d
            l1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / d
            m = (l0 >= -1e-9) & (l1 >= -1e-9) & (1 - l0 - l1 >= -1e-9)
            sl = (slice(ya, yb), slice(xa, xb))
            cov[k][sl] |= m
            w = m & (l0 * z0 + l1 * z1 + (1 - l0 - l1) * z2 > zb[sl])
            zb[sl][w] = (l0 * z0 + l1 * z1 + (1 - l0 - l1) * z2)[w]
            ib[sl][w] = k
    return ib, cov


def render(ms: list, c: Vector) -> tuple[list, float, list, np.ndarray, np.ndarray]:
    cn = np.array(tuple(c))
    Ls = [look(v) for v in VIEWERS]
    r = max(
        np.abs((v - cn) @ np.array([tuple(L[1]), tuple(L[2])]).T).max(initial=0)
        for L in Ls
        for v, _ in ms
    )
    scale = (G / 2 - 2) / r
    ibs, vis, area = [], [], []
    for L in Ls:
        ib, cov = raster(ms, cn, L, scale)
        ibs.append(ib)
        vis.append(np.bincount(ib[ib >= 0], minlength=len(ms)))
        area.append(cov.sum((1, 2)))
    return Ls, scale, ibs, np.array(vis), np.array(area).clip(1)


def anchor(mask: np.ndarray) -> tuple[float, float]:
    """Pixel inside the mask, deep from its edge and near its centre of mass."""
    ys, xs = np.nonzero(mask)
    y0, x0 = ys.min(), xs.min()
    e = np.pad(mask[y0 : ys.max() + 1, x0 : xs.max() + 1], 1)
    d = np.zeros(e.shape, int)
    while e.any():
        d += e
        k = e.copy()
        k[1:] &= e[:-1]
        k[:-1] &= e[1:]
        k[:, 1:] &= e[:, :-1]
        k[:, :-1] &= e[:, 1:]
        e = k
    py, px = np.nonzero(d >= max(1, d.max() * 0.5))
    i = np.argmin((py - (ys.mean() - y0 + 1)) ** 2 + (px - (xs.mean() - x0 + 1)) ** 2)
    return px[i] + x0 - 0.5, py[i] + y0 - 0.5


def choose(ms: list, c: Vector) -> list[tuple[int, list]]:
    """Pick views so each body is well seen in one; return per view [(body index, (u, v), hidden)]."""
    Ls, scale, ibs, vis, area = render(ms, c)
    good = (vis / area >= GOOD) & (vis >= MINPX)
    S = [0, 1]
    while len(S) < 4:
        gain = (good & ~good[S].any(0)).sum(1)
        v = int(gain.argmax())
        if not gain[v]:
            break
        S.append(v)
    best = (vis * vis / area)[S].argmax(0)
    shown: dict[int, list] = {v: [] for v in S}
    for k, (verts, _) in enumerate(ms):
        v = S[best[k]]
        if vis[v, k] >= max(MINPX // 5, 0.02 * area[v, k]):
            x, y = anchor(ibs[v] == k)
            shown[v].append((k, ((x - G / 2) / scale, (y - G / 2) / scale), False))
        else:
            _, r, u = Ls[v]
            ctr = verts.mean(0) - np.array(tuple(c))
            shown[v].append(
                (
                    k,
                    (float(ctr @ np.array(tuple(r))), float(ctr @ np.array(tuple(u)))),
                    True,
                )
            )
    return sorted((v, its) for v, its in shown.items() if its)


def crosses(a: tuple, b: tuple, c: tuple, d: tuple) -> bool:
    def o(p: tuple, q: tuple, r: tuple) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


def triad(pdf: FPDF, gx: float, gy: float, right: Vector, up: Vector) -> None:
    for a, name in enumerate("XYZ"):
        v = Vector(*(1 if i == a else 0 for i in range(3)))
        dx, dy = v.dot(right) * 12, -v.dot(up) * 12
        pdf.set_line_width(0.3)
        pdf.line(gx, gy, gx + dx, gy + dy)
        pdf.set_fill_color(0)
        k = math.hypot(dx, dy) or 1
        arrow(pdf, gx + dx, gy + dy, dx / k, dy / k)
        pdf.set_font(FONT, "", 8)
        pdf.text(gx + dx * 1.25 - 1, gy + dy * 1.25 + 1, name)


def vname(viewer: tuple) -> str:
    return "View from " + " ".join(
        f"{'+' if d > 0 else '-'}{a}" for d, a in zip(viewer, "XYZ", strict=True)
    )


def panel(
    pdf: PDF,
    comp: build123d.Compound,
    c: Vector,
    diag: float,
    viewer: tuple,
    items: list,
    bs: list[Body],
    box: tuple,
) -> None:
    x0, y0, w, h = box
    vv, right, up = look(viewer)
    segs = silhouette(comp, vv, c, diag * 1e-3)
    xs = [x for sg in segs for x, _ in sg]
    ys = [y for sg in segs for _, y in sg]
    s = min((w - 32) / (max(xs) - min(xs)), (h - 32) / (max(ys) - min(ys)))
    mx, my = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    ox, oy = x0 + w / 2, y0 + h / 2

    def P(u: float, v: float) -> tuple[float, float]:
        return ox + (u - mx) * s, oy - (v - my) * s

    pdf.set_line_width(0.3)
    pdf.set_draw_color(0)
    for sg in segs:
        if len(sg) > 1:
            pdf.polyline([P(x, y) for x, y in sg])
    pdf.set_font(FONT, "B", 8)
    pdf.text(x0, y0 + 3, vname(viewer))
    triad(pdf, x0 + 10, y0 + 22, right, up)
    lo, hi = y0 + 8, y0 + h - 4
    anchors = [(k, P(*uv), hid) for k, uv, hid in items]
    for rside, X in ((False, P(min(xs), 0)[0] - 8), (True, P(max(xs), 0)[0] + 8)):
        col = sorted(
            (a for a in anchors if (a[1][0] >= ox) == rside), key=lambda a: a[1][1]
        )
        if not col:
            continue
        gap = min(8.5, (hi - lo) / max(len(col) - 1, 1))
        yy = [a[1][1] for a in col]
        yy[0] = max(yy[0], lo)
        for i in range(1, len(yy)):
            yy[i] = max(yy[i], yy[i - 1] + gap)
        yy[-1] = min(yy[-1], hi)
        for i in range(len(yy) - 2, -1, -1):
            yy[i] = min(yy[i], yy[i + 1] - gap)
        for _ in range(100):  # swap balloon slots until no leaders cross
            sw = False
            for i, j in itertools.combinations(range(len(col)), 2):
                if crosses((X, yy[i]), col[i][1], (X, yy[j]), col[j][1]):
                    yy[i], yy[j] = yy[j], yy[i]
                    sw = True
            if not sw:
                break
        for (k, (tx, ty), hid), by in zip(col, yy, strict=True):
            d = math.hypot(tx - X, ty - by) or 1
            pdf.set_line_width(0.15)
            if hid:
                pdf.set_dash_pattern(1, 1)
            pdf.line(X + (tx - X) / d * 3.5, by + (ty - by) / d * 3.5, tx, ty)
            pdf.set_dash_pattern()
            pdf.set_fill_color(255 if hid else 0)
            pdf.circle(tx, ty, 0.6, style="DF" if hid else "F")
            pdf.set_fill_color(255)
            pdf.circle(X, by, 3.5, style="DF")
            t = str(bs[k].num)
            pdf.set_font(FONT, "B", 8)
            pdf.text(X - pdf.get_string_width(t) / 2, by + 1.1, t)


def assembly(pdf: PDF, title: str, bs: list[Body], balloons: bool) -> dict[int, int]:
    """Exploded views of bs, two per page. Returns body number -> index in VIEWERS of its balloon."""
    offs = explode(bs)
    comp = build123d.Compound(
        [b.shape.moved(Location(o)) for b, o in zip(bs, offs, strict=True)]
    )
    bb = comp.bounding_box()
    c = bb.center()
    shown: list[tuple[int, list]] = [(0, []), (1, [])]
    if balloons:
        ms = [mesh(b, o, bb.diagonal * 2e-3) for b, o in zip(bs, offs, strict=True)]
        shown = choose(ms, c)
    boxes = [b.shape.bounding_box() for b in bs]
    size = [
        max(tuple(x.max)[a] for x in boxes) - min(tuple(x.min)[a] for x in boxes)
        for a in range(3)
    ]
    hidden = [bs[k].num for _, its in shown for k, _, hid in its if hid]
    pages = [shown[i : i + 2] for i in range(0, len(shown), 2)]
    for pi, pg in enumerate(pages):
        pdf.add_page()
        pdf.set_font(FONT, "B", 14)
        part = f" ({pi + 1}/{len(pages)})" if len(pages) > 1 else ""
        pdf.text(10, 17, txt(f"{title}: {len(bs)} bodies, exploded view{part}"))
        pdf.set_font(FONT, "", 8)
        pdf.text(
            10,
            23,
            f"Assembly size (not exploded): X {n(size[0])}  Y {n(size[1])}  Z {n(size[2])} mm",
        )
        w = 277 / len(pg)
        for j, (v, its) in enumerate(pg):
            panel(
                pdf, comp, c, bb.diagonal, VIEWERS[v], its, bs, (10 + j * w, 26, w, 160)
            )
        pdf.set_font(FONT, "", 8)
        pdf.text(
            10,
            195,
            "Exploded isometric views, not to scale. "
            + (
                "Each number stands in the view where its body is most visible."
                if balloons
                else "Numbers are on the group pages."
            ),
        )
        if hidden and pi == 0:
            pdf.text(
                10,
                191,
                f"Hidden in every view (dashed leader to the projected centre): {', '.join(map(str, hidden))}",
            )
    return {bs[k].num: v for v, its in shown for k, _, _ in its}


def overview(pdf: PDF, bodies: list[Body]) -> dict[int, int]:
    sets = [("Overview", bodies, True)]
    if len(bodies) > 25:
        by: dict[str, list[Body]] = {}
        for b in bodies:
            by.setdefault(
                b.label.partition("/")[0] if "/" in b.label else "(no group)", []
            ).append(b)
        sets = [("Overview", bodies, False)] + [(k, g, True) for k, g in by.items()]
    out: dict[int, int] = {}
    for t, g, bal in sets:
        out.update(assembly(pdf, t, g, bal))
    return out


def parts_list(pdf: PDF, bodies: list[Body]) -> None:
    rest = groups(bodies)
    for i in range(1000):
        pdf.add_page()
        pdf.set_font(FONT, "B", 14)
        pdf.text(10, 17, "Parts list" + (" (continued)" if i else ""))
        rest = table(pdf, 10, 26, rest, 196)
        if not rest:
            return
    raise RuntimeError("parts list does not end")


class Locator:
    """Small unexploded view of the whole assembly that marks one body; the projection is computed once."""

    def __init__(self, bodies: list[Body]) -> None:
        self.comp = build123d.Compound([b.shape for b in bodies])
        bb = self.comp.bounding_box()
        self.c, self.diag = bb.center(), bb.diagonal
        ms = [mesh(b, Vector(0, 0, 0), self.diag * 2e-3) for b in bodies]
        self.L, self.scale, self.ib, self.vis, _ = render(ms, self.c)
        self.segs: dict[int, list] = {}

    def draw(self, pdf: PDF, b: Body, hint: int | None, box: tuple) -> None:
        k = b.num - 1
        v = (
            hint
            if hint is not None and self.vis[hint, k] >= MINPX
            else int(self.vis[:, k].argmax())
        )
        vv, _, _ = self.L[v]
        if v not in self.segs:
            self.segs[v] = silhouette(self.comp, vv, self.c, self.diag * 1e-3)
        segs = self.segs[v]
        x0, y0, w, h = box
        xs = [x for sg in segs for x, _ in sg]
        ys = [y for sg in segs for _, y in sg]
        s = min((w - 6) / (max(xs) - min(xs)), (h - 12) / (max(ys) - min(ys)))
        mx, my = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        ox, oy = x0 + w / 2, y0 + 6 + (h - 6) / 2

        def P(u: float, v: float) -> tuple[float, float]:
            return ox + (u - mx) * s, oy - (v - my) * s

        pdf.set_font(FONT, "B", 8)
        pdf.text(x0, y0 + 3, "Where this part is")
        pdf.set_font(FONT, "", 7)
        pdf.text(x0, y0 + h - 0.5, txt(f"{vname(VIEWERS[v])}, not exploded"))
        m = self.ib[v] == k
        pdf.set_fill_color(255, 200, 110)
        px = s / self.scale
        for y in np.nonzero(m.any(1))[0]:
            d = np.diff(np.pad(m[y], 1).astype(int))
            for a, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0], strict=True):
                rx, ry = P((a - G / 2) / self.scale, (y + 1 - G / 2) / self.scale)
                pdf.rect(rx, ry, (e - a) * px + 0.05, px + 0.05, style="F")
        pdf.set_draw_color(150)
        pdf.set_line_width(0.15)
        for sg in segs:
            if len(sg) > 1:
                pdf.polyline([P(x, y) for x, y in sg])
        pdf.set_draw_color(0)
        if m.any():
            ax, ay = anchor(m)
            tx, ty = P((ax - G / 2) / self.scale, (ay - G / 2) / self.scale)
            pdf.set_fill_color(255)
            pdf.circle(tx, ty, 3, style="DF")
            t = str(b.num)
            pdf.set_font(FONT, "B", 8)
            pdf.text(tx - pdf.get_string_width(t) / 2, ty + 1.1, t)


def make_report(
    part: build123d.Shape,
    labels: list[str],
    path: str,
    note: Callable[[str], None],
    project: str = "",
) -> None:
    kids = {c.label: c for c in part.children}
    order = sorted(labels, key=lambda lb: (lb.rpartition("/")[0], lb))
    note("Report: overview")
    bodies = []
    for i, lb in enumerate(order, 1):
        hw = is_hw(lb)
        local, size = frame(kids[lb], hw)
        b = Body(i, lb, kids[lb], local, size, hw)
        features(b)
        bodies.append(b)
    pdf = PDF(orientation="L", unit="mm", format="A4")
    pdf.project = project
    pdf.set_auto_page_break(False)
    pdf.alias_nb_pages()
    views = overview(pdf, bodies)
    parts_list(pdf, bodies)
    loc = Locator(bodies)
    for b in bodies:
        note(f"Report: drawing {b.num}/{len(bodies)} {b.label}")
        body_page(pdf, b, loc, views.get(b.num))
    pdf.output(path)
