import hashlib
import json
import pickle
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import build123d
import mujoco
import numpy as np
from build123d import export_brep, export_stl
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
from OCP.TopAbs import TopAbs_Orientation
from OCP.TopLoc import TopLoc_Location


def dump(p: build123d.Shape) -> bytes:
    if not p.solids():
        return b""
    BRepTools.Clean_s(p.wrapped)
    with tempfile.TemporaryDirectory() as d:
        export_brep(p, str(Path(d) / "p.brep"))
        return (Path(d) / "p.brep").read_bytes()


JOINTS = {"hinge", "slide", "ball", "free", "fixed"}
CONSTRAINTS = {"joint", "connect", "weld"}
KV = 1


def is_hw(label: str) -> bool:
    return label.rsplit("/", 1)[-1].startswith("hw_")


def labels(p: build123d.Shape) -> list[str]:
    ls = [c.label for c in p.children]
    return ls if all(ls) and len(set(ls)) == len(ls) else []


def check(names: list[str], mech: dict) -> list[str]:
    """Validate the mechanism and return the body names in MJCF (depth-first) order."""
    joints, cons = mech["joints"], mech["constraints"]
    if not isinstance(joints, dict) or not isinstance(cons, list):
        raise TypeError("joints must be a dict and constraints a list")
    hint = f"bodies: {names or 'none, give every child of a Compound a unique label'}"
    if "world" in names:
        raise ValueError("'world' is not a valid body label")
    for n, j in joints.items():
        if n not in names:
            raise ValueError(f"joint {n!r} is not a body label ({hint})")
        t = j.get("type")
        if t not in JOINTS:
            raise ValueError(f"joint {n!r}: type must be one of {sorted(JOINTS)}")
        need = {"hinge": ("axis", "pos"), "slide": ("axis",), "ball": ("pos",)}
        for k in need.get(t, ()):
            if len(j.get(k, ())) != 3:
                raise ValueError(f"joint {n!r}: {k} must be [x, y, z]")
        if t in ("hinge", "slide") and not any(j["axis"]):
            raise ValueError(f"joint {n!r}: axis must not be zero")
        if "motor" in j and (
            t not in ("hinge", "slide") or not isinstance(j["motor"], int | float)
        ):
            raise ValueError(f"joint {n!r}: motor is a speed for a hinge or slide")
        if "range" in j and len(j["range"]) != 2:
            raise ValueError(f"joint {n!r}: range must be [lo, hi]")
        p = j.get("parent")
        if p is not None and (p not in names or p == n):
            raise ValueError(f"joint {n!r}: parent {p!r} is not another body label")
        if t == "free" and p is not None:
            raise ValueError(f"joint {n!r}: a free body cannot have a parent")
    for c in cons:
        t, a, b = c.get("type"), c.get("a"), c.get("b")
        if t not in CONSTRAINTS:
            raise ValueError(f"constraint type must be one of {sorted(CONSTRAINTS)}")
        if a not in names or (b is not None and b not in names):
            raise ValueError(f"constraint {c}: a and b must be body labels ({hint})")
        if t == "joint":
            if any(
                joints.get(x, {}).get("type") not in ("hinge", "slide") for x in (a, b)
            ):
                raise ValueError(f"constraint {c}: a and b need hinge or slide joints")
            if not isinstance(c.get("ratio"), int | float):
                raise ValueError(f"constraint {c}: ratio must be a number")
        if t == "connect" and len(c.get("point", ())) != 3:
            raise ValueError(f"constraint {c}: point must be [x, y, z] in mm")
    out: list[str] = []

    def walk(parent: str | None) -> None:
        for n in names:
            if joints.get(n, {}).get("parent") == parent:
                out.append(n)
                walk(n)

    walk(None)
    if len(out) != len(names):
        raise ValueError("joint parents form a cycle")
    return out


COACD = """
import pickle, sys, coacd
coacd.set_log_level("error")
u, tri = pickle.load(sys.stdin.buffer)
r = coacd.run_coacd(coacd.Mesh(u, tri), threshold=0.02, preprocess_mode="auto", seed=0)
pickle.dump([h[0] for h in r], sys.stdout.buffer)
"""
hull_cache: dict[str, list[np.ndarray]] = {}


def decompose(u: np.ndarray, tri: np.ndarray) -> list[np.ndarray]:
    """CoACD in a child process: a native crash or hang on a broken mesh becomes an error."""
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-c", COACD],
            input=pickle.dumps((u, tri)),
            capture_output=True,
            check=False,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("convex decomposition timed out (broken mesh?)") from None
    if r.returncode:
        raise ValueError(
            f"convex decomposition crashed (code {r.returncode}): broken mesh?"
        )
    return [np.asarray(h) for h in pickle.loads(r.stdout)]


def mesh_tol(s: build123d.Shape, coarse: bool) -> tuple[float, float]:
    """(tolerance mm, angle rad) for tessellation; coarse is for simple-collision hardware."""
    d = s.bounding_box().diagonal
    return (d * 1e-3, 0.5) if coarse else (d * 4e-4, 0.2)


def hulls(s: build123d.Shape, simple: bool = False) -> list[np.ndarray]:
    """Convex pieces (mm) of a shape. CoACD threshold 0.02 gives about two hulls per gear tooth
    and no overlap between meshing teeth (0.05 overlapped by 0.35 mm; 0.01 doubles the time);
    a 24-tooth gear takes ~4 s. Preprocess "auto" only repairs non-manifold meshes (same cost
    on good ones). Cached by the BREP bytes, so unchanged parts are not decomposed again.
    simple: one hull of the whole shape (MuJoCo hulls the points) instead of CoACD pieces."""
    key = hashlib.sha1(dump(s)).hexdigest() + "s" * simple
    if key not in hull_cache:
        v, t = s.tessellate(*mesh_tol(s, simple))
        pts = np.array([(p.X, p.Y, p.Z) for p in v])
        u, inv = np.unique(pts.round(6), axis=0, return_inverse=True)
        tri = inv[np.array(t)]
        tri = tri[
            (tri[:, 0] != tri[:, 1])
            & (tri[:, 1] != tri[:, 2])
            & (tri[:, 0] != tri[:, 2])
        ]
        hull_cache[key] = [u] if simple else decompose(u, tri) or [u]
    return hull_cache[key]


def mjcf(
    names: list[str],
    order: list[str],
    mech: dict,
    hs: list[list[np.ndarray]],
    skip: Sequence[tuple[str, str]] = (),
) -> str:
    joints = mech["joints"]
    q = quoteattr

    def m(v: Iterable[float]) -> str:
        return " ".join(f"{x * 0.001:g}" for x in v)

    def body(n: str) -> str:
        j = joints.get(n, {})
        t = j.get("type", "fixed")
        s = f"<body name={q(n)}>"
        if t != "fixed":
            s += f"<joint name={q(n)} type={q(t)}"
            if t in ("hinge", "slide"):
                s += f' axis="{" ".join(map(str, j["axis"]))}"'
            if "pos" in j and t != "free":
                s += f' pos="{m(j["pos"])}"'
            if "stiffness" in j:
                s += f' stiffness="{j["stiffness"]}"'
            if "range" in j:
                s += f' range="{m(j["range"]) if t == "slide" else " ".join(map(str, j["range"]))}"'
            s += "/>"
        i = names.index(n)
        s += f'<geom type="mesh" mesh="m{i}" contype="0" conaffinity="0"/>'
        s += "".join(
            f'<geom type="mesh" mesh="h{i}_{k}" group="3" density="0" rgba="0 0 0 0"/>'
            for k in range(len(hs[i]))
        )
        s += "".join(body(c) for c in order if joints.get(c, {}).get("parent") == n)
        return s + "</body>"

    eq = ""
    for c in mech["constraints"]:
        a, b = q(c["a"]), c.get("b")
        b = f" body2={q(b)}" if b else ""
        if c["type"] == "joint":
            eq += f'<joint joint1={q(c["b"])} joint2={a} polycoef="0 {c["ratio"]} 0 0 0"/>'
        elif c["type"] == "connect":
            eq += f'<connect body1={a}{b} anchor="{m(c["point"])}"/>'
        else:
            eq += f"<weld body1={a}{b}/>"
    assets = "".join(
        f'<mesh name="m{i}" file="m{i}.stl" scale="0.001 0.001 0.001"/>'
        for i in range(len(names))
    )
    assets += "".join(
        f'<mesh name="h{i}_{k}" vertex="{m(h.ravel())}"/>'
        for i, hl in enumerate(hs)
        for k, h in enumerate(hl)
    )
    motors = "".join(
        f'<velocity name={q(n)} joint={q(n)} kv="{KV}" user="{j["motor"] * (0.001 if j["type"] == "slide" else 1):g}"/>'
        for n, j in joints.items()
        if "motor" in j
    )
    roots = "".join(body(n) for n in order if joints.get(n, {}).get("parent") is None)
    excl = "".join(f"<exclude body1={q(a)} body2={q(b)}/>" for a, b in skip)
    return (
        '<mujoco><compiler angle="radian"/><option gravity="0 0 0" timestep="0.001"/>'
        '<size nuser_actuator="1"/>'
        '<default><joint damping="0.002" armature="0.001"/>'
        '<geom friction="0.3 0.005 0.0001" solref="0.002 1" solimp="0.99 0.999 0.0005"/>'
        '<equality solref="0.004 1" solimp="0.999 0.9999 0.0001"/></default>'
        f"<asset>{assets}</asset><worldbody>{roots}</worldbody>"
        f"<contact>{excl}</contact><equality>{eq}</equality><actuator>{motors}</actuator></mujoco>"
    )


def pack(m: mujoco.MjModel) -> bytes:
    buf = np.empty(mujoco.mj_sizeModel(m), np.uint8)
    mujoco.mj_saveModel(m, None, buf)
    return buf.tobytes()


def topo(p: build123d.Shape, mech: dict) -> bytes:
    names = labels(p)
    shapes = list(p.children) if names else [p]
    order = check(names, mech)
    if not p.solids():
        return b'{"faces": [], "edges": [], "verts": []}'
    ids = [(order or ["part"]).index(n) + 1 for n in names or ["part"]]
    return topology(p, shapes, ids)


def build(
    p: build123d.Shape,
    mech: dict,
    detailed_hw: bool,
    note: Callable[[str], None] = lambda _: None,
) -> tuple[bytes, bytes]:
    names = labels(p)
    shapes = list(p.children) if names else [p]
    order = check(names, mech)
    if not p.solids():
        m = mujoco.MjModel.from_xml_string(mjcf([], [], mech, []))
        return pack(m), topo(p, mech)
    nm, od = names or ["part"], order or ["part"]
    movable = any(j.get("type", "fixed") != "fixed" for j in mech["joints"].values())
    coarse = [not detailed_hw and is_hw(n) for n in nm]
    hs = []
    for i, (x, c) in enumerate(zip(shapes, coarse, strict=True), 1):
        if movable:
            note(f"Collision shapes {i}/{len(nm)}: {nm[i - 1]}")
        hs.append(hulls(x, c) if movable else [])

    # contacts are off between bodies linked by a constraint, between bodies that already overlap by more than 0.1 mm, and between hardware that already touches (a bearing on its rod)
    def rigid(n: str) -> list[str]:
        kids = [
            c
            for c, j in mech["joints"].items()
            if j.get("parent") == n and j["type"] == "fixed"
        ]
        return [n, *(x for c in kids for x in rigid(c))]

    skip = [
        (min(x, y), max(x, y))
        for c in mech["constraints"]
        if c.get("b")
        for x in rigid(c["a"])
        for y in rigid(c["b"])
    ]
    xml = mjcf(nm, od, mech, hs, skip)
    with tempfile.TemporaryDirectory() as d:
        files = {}
        for i, (s, c) in enumerate(zip(shapes, coarse, strict=True)):
            note(f"Meshing {i + 1}/{len(nm)}: {nm[i]}")
            export_stl(s, str(Path(d) / "s.stl"), *mesh_tol(s, c))
            files[f"m{i}.stl"] = (Path(d) / "s.stl").read_bytes()
        note("Compiling physics")
        m = mujoco.MjModel.from_xml_string(xml, files)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        for g, dist in zip(
            d.contact.geom.tolist(), d.contact.dist.tolist(), strict=True
        ):
            a, b = sorted(m.body(m.geom_bodyid[i]).name for i in g)
            if (pair := (a, b)) not in skip and (dist < -1e-4 or is_hw(a) and is_hw(b)):
                skip.append(pair)
        m = mujoco.MjModel.from_xml_string(mjcf(nm, od, mech, hs, skip), files)
    note("Preparing selection")
    return pack(m), topo(p, mech)


def topology(
    p: build123d.Shape, shapes: list[build123d.Shape], ids: list[int]
) -> bytes:
    tol = p.bounding_box().diagonal * 1e-3
    BRepMesh_IncrementalMesh(p.wrapped, tol, False, 0.3, True)
    faces = []
    for body, s in zip(ids, shapes, strict=True):
        faces += [face(f, body) for f in s.faces()]
    edges = []
    for body, s in zip(ids, shapes, strict=True):
        for e in s.edges():
            c = BRepAdaptor_Curve(e.wrapped)
            if c.GetType() == GeomAbs_Line:
                pts = [c.Value(c.FirstParameter()), c.Value(c.LastParameter())]
            else:
                q = GCPnts_QuasiUniformDeflection(c, tol)
                pts = [q.Value(i) for i in range(1, q.NbPoints() + 1)]
            edge = {
                "body": body,
                "points": [
                    round(v * 0.001, 6) for q in pts for v in (q.X(), q.Y(), q.Z())
                ],
            }
            if c.GetType() == GeomAbs_Circle:
                k = c.Circle()
                edge["circle"] = circle(
                    k.Location().Coord(), k.Axis().Direction(), k.Radius()
                )
            edge["length"] = round(e.length * 0.001, 6)
            edges.append(edge)
    verts = [
        {"body": body, "point": [round(c * 0.001, 6) for c in (v.X, v.Y, v.Z)]}
        for body, s in zip(ids, shapes, strict=True)
        for v in s.vertices()
    ]
    return json.dumps({"faces": faces, "edges": edges, "verts": verts}).encode()


def m6(*v: float) -> list[float]:
    return [round(c * 0.001, 6) for c in v]


def circle(o: Sequence[float], d: Any, r: float) -> dict:
    return {
        "center": m6(*o),
        "axis": [round(c, 6) for c in (d.X(), d.Y(), d.Z())],
        "r": m6(r)[0],
    }


def face(f: build123d.Face, body: int) -> dict:
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(f.wrapped, loc)
    if tri is None:
        return {"body": body, "vertices": [], "triangles": []}
    t = loc.Transformation()
    pts = [tri.Node(i).Transformed(t) for i in range(1, tri.NbNodes() + 1)]
    flip = f.wrapped.Orientation() == TopAbs_Orientation.TopAbs_REVERSED
    out = {
        "body": body,
        "vertices": [round(c * 0.001, 6) for q in pts for c in (q.X(), q.Y(), q.Z())],
        "triangles": [
            tri.Triangle(i).Value(k) - 1
            for i in range(1, tri.NbTriangles() + 1)
            for k in ((1, 3, 2) if flip else (1, 2, 3))
        ],
    }
    sf = BRepAdaptor_Surface(f.wrapped)
    if sf.GetType() == GeomAbs_Cylinder:
        a = sf.Cylinder().Axis()
        o, d, c = a.Location(), a.Direction(), f.bounding_box().center()
        t = (c.X - o.X()) * d.X() + (c.Y - o.Y()) * d.Y() + (c.Z - o.Z()) * d.Z()
        o = (o.X() + t * d.X(), o.Y() + t * d.Y(), o.Z() + t * d.Z())
        out["circle"] = circle(o, d, sf.Cylinder().Radius())
    elif sf.GetType() == GeomAbs_Plane:
        n, c = sf.Plane().Axis().Direction(), f.center()
        k = -1 if flip else 1
        out["plane"] = {
            "point": m6(c.X, c.Y, c.Z),
            "normal": [round(k * c, 6) for c in (n.X(), n.Y(), n.Z())],
        }
        out["loops"] = [loop(w) for w in f.inner_wires()]
    return out


def loop(w: build123d.Wire) -> dict:
    cs = [BRepAdaptor_Curve(e.wrapped) for e in w.edges()]
    if all(c.GetType() == GeomAbs_Circle for c in cs):
        k = cs[0].Circle()
        c0, r0 = k.Location().Coord(), k.Radius()
        if all(
            c.Circle().Radius() == r0 and c.Circle().Location().Coord() == c0
            for c in cs
        ):
            return {"circle": circle(c0, k.Axis().Direction(), r0)}
    pts = []
    for c in cs:
        t0, t1 = c.FirstParameter(), c.LastParameter()
        pts.append(c.Value(t0))
        if c.GetType() != GeomAbs_Line:
            pts.append(c.Value((t0 + t1) / 2))
    return {"pts": [round(v * 0.001, 6) for q in pts for v in (q.X(), q.Y(), q.Z())]}
