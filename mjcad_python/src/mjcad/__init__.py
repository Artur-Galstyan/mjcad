import asyncio
import contextlib
import copy
import hashlib
import inspect
import io
import itertools
import json
import logging
import pickle
import re
import secrets
import sqlite3
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import build123d
import mujoco
import numpy as np
import py_gearworks
import uvicorn
from bd_warehouse import (
    bearing,
    fastener,
    flange,
    o_rings,
    pipe,
    retaining_ring,
    shaft_key,
    sprocket,
    thread,
)
from build123d import Box, Mesher, export_brep, export_step, export_stl, import_brep
from mcp.server.mcpserver import Context, Image, MCPServer
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
from OCP.TopAbs import TopAbs_Orientation
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Iterator
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from mjcad import parts, report
from mjcad.chat import DIR, ChatError, chat, name_project
from mjcad.printers import CATALOG

logging.getLogger("build123d").setLevel(logging.WARNING)
logging.getLogger().setLevel(logging.WARNING)

server = MCPServer("mjcad")
TOPO_V = 3
DIR.mkdir(exist_ok=True)
db = sqlite3.connect(DIR / "mjcad.db", check_same_thread=False)
db.executescript(
    "CREATE TABLE IF NOT EXISTS nodes(id INTEGER PRIMARY KEY, parent INTEGER, prompt TEXT, reply TEXT, session TEXT, brep BLOB);"
    "CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT);"
)
for col, typ in (
    ("mjb", "BLOB"),
    ("topo", "BLOB"),
    ("mech", "BLOB"),
    ("images", "TEXT"),
    ("name", "TEXT"),
):
    if col not in [r[1] for r in db.execute("PRAGMA table_info(nodes)")]:
        db.execute(f"ALTER TABLE nodes ADD COLUMN {col} {typ}")
db.execute("UPDATE nodes SET mech='{}', mjb=NULL, topo=NULL WHERE mech IS NULL")
row = db.execute("SELECT value FROM state WHERE key='topo_v'").fetchone()
if not row or row[0] != str(TOPO_V):
    db.execute("UPDATE nodes SET topo=NULL")
    db.execute("INSERT OR REPLACE INTO state VALUES('topo_v', ?)", (str(TOPO_V),))
db.commit()


def dump(p: build123d.Shape) -> bytes:
    if not p.solids():
        return b""
    BRepTools.Clean_s(p.wrapped)
    with tempfile.TemporaryDirectory() as d:
        export_brep(p, str(Path(d) / "p.brep"))
        return (Path(d) / "p.brep").read_bytes()


def load(i: int) -> tuple[Any, dict]:
    brep, mech = db.execute("SELECT brep, mech FROM nodes WHERE id=?", (i,)).fetchone()
    if not brep:
        return build123d.Compound([]), {"joints": {}, "constraints": []}
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "p.brep").write_bytes(brep)
        p = import_brep(str(Path(d) / "p.brep"))
    mech = json.loads(mech) if mech else {}
    if mech.get("labels"):
        it, kids = TopoDS_Iterator(p.wrapped), []
        while it.More():
            kids.append(build123d.Shape.cast(it.Value()))
            it.Next()
        for k, label in zip(kids, mech["labels"], strict=True):
            k.label = label
        p = build123d.Compound(children=kids)
    return p, {
        "joints": mech.get("joints", {}),
        "constraints": mech.get("constraints", []),
    }


def mech_json(p: build123d.Shape, m: dict) -> str:
    return json.dumps({"labels": labels(p), **m})


def root_of(i: int) -> int:
    while (
        p := db.execute("SELECT parent FROM nodes WHERE id=?", (i,)).fetchone()[0]
    ) is not None:
        i = p
    return i


def set_current(i: int) -> None:
    db.execute("INSERT OR REPLACE INTO state VALUES('current', ?)", (str(i),))
    db.commit()


if not db.execute("SELECT 1 FROM nodes").fetchone():
    db.execute(
        "INSERT INTO nodes(id, parent, prompt, reply, brep) VALUES(0, NULL, 'Start', '', ?)",
        (dump(Box(10, 10, 10)),),
    )
    set_current(0)
current = int(db.execute("SELECT value FROM state WHERE key='current'").fetchone()[0])
part, mech = load(current)
row = db.execute("SELECT value FROM state WHERE key='hw_collision'").fetchone()
hw_collision = row[0] if row else "simple"
row = db.execute("SELECT value FROM state WHERE key='printers'").fetchone()
printers: list[str] = json.loads(row[0]) if row else []
row = db.execute("SELECT value FROM state WHERE key='send_printers'").fetchone()
send_printers = row[0] == "1" if row else False
selection: list[dict] = []
hidden: list[str] = []
seen = ""


@dataclass
class Run:
    id: str
    base: int
    root: int
    prompt: str
    part: Any
    mech: dict
    status: str = ""
    built: tuple[bytes, bytes] | None = None
    task: asyncio.Task | None = None


runs: dict[str, Run] = {}
built: tuple[bytes, bytes] | None = None
dirty = False
version = 0
snapshot_request = 0
snapshots: list[bytes] = []
CORS = {"Access-Control-Allow-Origin": "*"}
ORIGINS = {"http://localhost:5173", "tauri://localhost", "http://tauri.localhost"}


WAREHOUSE = {
    m.__name__.rsplit(".", 1)[-1]: m
    for m in (
        fastener,
        bearing,
        thread,
        pipe,
        flange,
        sprocket,
        o_rings,
        retaining_ring,
        shaft_key,
    )
}
GEARS = {
    n: getattr(py_gearworks, n)
    for n in ("SpurGear", "SpurRingGear", "HelicalGear", "HelicalRingGear", "BevelGear")
}
IMAGE = re.compile(r"data:(image/(?:png|jpeg|gif|webp));base64,([A-Za-z0-9+/]+=*)")


def forbidden(request: Request) -> Response | None:
    o = request.headers.get("origin")
    return Response(status_code=403) if o is not None and o not in ORIGINS else None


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
    p: build123d.Shape, mech: dict, note: Callable[[str], None] = lambda _: None
) -> tuple[bytes, bytes]:
    names = labels(p)
    shapes = list(p.children) if names else [p]
    order = check(names, mech)
    if not p.solids():
        m = mujoco.MjModel.from_xml_string(mjcf([], [], mech, []))
        return pack(m), topo(p, mech)
    nm, od = names or ["part"], order or ["part"]
    movable = any(j.get("type", "fixed") != "fixed" for j in mech["joints"].values())
    coarse = [hw_collision == "simple" and is_hw(n) for n in nm]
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


build_lock = asyncio.Lock()
progress = (-1, "")


def reporter(base: int, run: Run | None = None) -> Callable[[str], None]:
    def note(s: str) -> None:
        global progress
        progress = (base, s)
        if run and s:
            run.status = f"Building model \N{EM DASH} {s[:1].lower()}{s[1:]}"

    return note


async def artifacts() -> tuple[bytes, bytes]:
    global built
    async with build_lock:
        if live := next(
            (r.built for r in runs.values() if r.base == current and r.built), None
        ):
            return live
        if built is not None:
            return built
        cur, ver, p, m, was_dirty = current, version, part, mech, dirty
        row = None
        if not was_dirty:
            row = db.execute(
                "SELECT mjb, topo FROM nodes WHERE id=?", (cur,)
            ).fetchone()
        if row and row[0] is not None and row[1] is None:
            try:
                reporter(cur)("Preparing selection")
                row = (row[0], await asyncio.to_thread(topo, p, m))
            finally:
                reporter(cur)("")
            if version == ver:
                db.execute("UPDATE nodes SET topo=? WHERE id=?", (row[1], cur))
                db.commit()
        elif not row or row[0] is None:
            try:
                row = await asyncio.to_thread(build, p, m, reporter(cur))
            finally:
                reporter(cur)("")
            if not was_dirty and version == ver:
                db.execute("UPDATE nodes SET mjb=?, topo=? WHERE id=?", (*row, cur))
                db.commit()
        if version == ver and part is p:
            built = row
        return row


def switch(i: int) -> None:
    global part, mech, current, selection, hidden, seen, version, built, dirty
    current = i
    (part, mech), selection, hidden, seen, built, dirty = (
        load(i),
        [],
        [],
        "",
        None,
        False,
    )
    set_current(i)
    version += 1


@server.custom_route("/model.mjb", methods=["GET"])
async def model(_request: object) -> Response:
    return Response(
        (await artifacts())[0], media_type="application/octet-stream", headers=CORS
    )


@server.custom_route("/topology.json", methods=["GET"])
async def topology_route(_request: object) -> Response:
    return Response((await artifacts())[1], media_type="application/json", headers=CORS)


@server.custom_route("/settings", methods=["GET"])
async def get_settings(_request: object) -> Response:
    return JSONResponse(
        {
            "hw_collision": hw_collision,
            "printers": printers,
            "send_printers": send_printers,
        },
        headers=CORS,
    )


@server.custom_route("/settings", methods=["POST"])
async def set_settings(request: Request) -> Response:
    global hw_collision, built, version, printers, send_printers
    if bad := forbidden(request):
        return bad
    try:
        body = json.loads(await request.body())
        v, ps, sp = (body.get(k) for k in ("hw_collision", "printers", "send_printers"))
        ok = (
            (v is None or v in ("simple", "detailed"))
            and (ps is None or all(i in CATALOG for i in ps))
            and (sp is None or isinstance(sp, bool))
        )
    except ValueError, AttributeError, TypeError:
        ok = False
    if not ok:
        return Response(status_code=400, headers=CORS)
    if ps is not None:
        printers = list(dict.fromkeys(ps))
        db.execute(
            "INSERT OR REPLACE INTO state VALUES('printers', ?)",
            (json.dumps(printers),),
        )
    if sp is not None:
        send_printers = sp
        db.execute(
            "INSERT OR REPLACE INTO state VALUES('send_printers', ?)", (str(int(sp)),)
        )
    if v is not None and v != hw_collision:
        hw_collision, built = v, None
        db.execute("INSERT OR REPLACE INTO state VALUES('hw_collision', ?)", (v,))
        db.execute("UPDATE nodes SET mjb=NULL, topo=NULL")
        version += 1
    db.commit()
    return Response(headers=CORS)


@server.custom_route("/printers", methods=["GET"])
async def get_printers(_request: object) -> Response:
    keys = ("id", "brand", "model", "tech", "volume")
    return JSONResponse(
        [p.model_dump(include=set(keys)) for p in CATALOG.values()], headers=CORS
    )


@server.custom_route("/rename", methods=["POST"])
async def rename(request: Request) -> Response:
    global version
    if bad := forbidden(request):
        return bad
    try:
        body = json.loads(await request.body())
        i, name = body["id"], body["name"]
        root = db.execute("SELECT parent FROM nodes WHERE id=?", (i,)).fetchone()
        if not isinstance(name, str) or root is None or root[0] is not None:
            raise ValueError
    except ValueError, KeyError, TypeError:
        return Response(status_code=400, headers=CORS)
    db.execute("UPDATE nodes SET name=? WHERE id=?", (name.strip() or None, i))
    db.commit()
    version += 1
    return Response(headers=CORS)


async def autoname(root: int) -> str | None:
    global version
    row = db.execute(
        "SELECT name, (SELECT prompt FROM nodes WHERE parent=?1 ORDER BY id LIMIT 1) FROM nodes WHERE id=?1 AND parent IS NULL",
        (root,),
    ).fetchone()
    if row is None or row[0] is not None or not row[1]:
        return row[0] if row else None
    name = await name_project(row[1])
    cur = db.execute(
        "UPDATE nodes SET name=? WHERE id=? AND name IS NULL", (name, root)
    )
    db.commit()
    if cur.rowcount:
        version += 1
    return db.execute("SELECT name FROM nodes WHERE id=?", (root,)).fetchone()[0]


async def autoname_quietly(root: int) -> None:
    try:
        await autoname(root)
    except Exception:
        logging.getLogger(__name__).exception("autoname failed")


bg_tasks: set[asyncio.Task] = set()


@server.custom_route("/name", methods=["POST"])
async def name_route(request: Request) -> Response:
    if bad := forbidden(request):
        return bad
    try:
        name = await autoname(int(json.loads(await request.body())["id"]))
    except ValueError, KeyError, TypeError, ChatError:
        name = None
    if not name:
        return Response(status_code=400, headers=CORS)
    return JSONResponse({"name": name}, headers=CORS)


@server.custom_route("/selection", methods=["POST"])
async def set_selection(request: Request) -> Response:
    global selection
    if bad := forbidden(request):
        return bad
    selection = json.loads(await request.body())
    return Response(headers=CORS)


@server.custom_route("/view", methods=["POST"])
async def set_view(request: Request) -> Response:
    global hidden
    if bad := forbidden(request):
        return bad
    hidden = json.loads(await request.body())
    return Response(headers=CORS)


@server.custom_route("/seen", methods=["POST"])
async def set_seen(request: Request) -> Response:
    global seen
    if bad := forbidden(request):
        return bad
    body = (await request.body()).decode()
    if len(body) > 4000:
        return Response(status_code=400)
    seen = body
    return Response(headers=CORS)


def view_context() -> str:
    names = labels(part)
    parts = []
    if len(names) > 1:
        shown = [n for n in names if n not in hidden]
        gone = [n for n in names if n in hidden]
        parts.append(f"visible bodies: {', '.join(shown) or 'none'}")
        if gone:
            parts[0] += f"; hidden bodies: {', '.join(gone)}"
        parts[0] += "."
    if selection:
        what = []
        for t, n in Counter(s["type"] for s in selection).items():
            w = f"{n} {t}{'s' * (n > 1)}"
            if t == "body":
                w += f" ({', '.join(s['label'] for s in selection if s['type'] == t)})"
            what.append(w)
        parts.append(
            f"Selection: {', '.join(what)} \N{EM DASH} call get_selection for details."
        )
    if seen:
        parts.append(f"On screen: {seen}")
    return f"[View: {' '.join(parts)}]" if parts else ""


def chosen() -> list:
    return [CATALOG[i] for i in printers if i in CATALOG] if send_printers else []


def system_prompt() -> str:
    if not (ps := chosen()):
        return ""
    lines = "; ".join(
        f"{p.brand} {p.model} ({p.tech}, build volume {' x '.join(f'{d:g}' for d in p.volume)} mm"
        f"{f', nozzle {p.nozzle:g} mm' if p.nozzle else ''}, min wall {p.min_wall:g} mm)"
        for p in ps
    )
    return (
        f"\n\nThe user's 3D printers: {lines}. Every printed part (not hw_) must fit at least one of "
        "them in some orientation; split larger parts or use hardware (e.g. aluminium extrusions) instead, "
        "and pick the printer whose process suits the part (resin for small detailed parts). Keep walls at "
        "or above that printer's min wall. If the user says the design is not for printing, or names "
        "another process, ignore this."
    )


@server.custom_route("/chat", methods=["POST"])
async def chat_route(request: Request) -> Response:
    global part, mech, current, version, built, dirty
    if bad := forbidden(request):
        return bad
    try:
        body = json.loads(await request.body())
        prompt, images = str(body["prompt"]), body["images"]
        parsed = [IMAGE.fullmatch(i) for i in images]
        if len(images) > 5 or not all(parsed):
            raise ValueError
        parsed = [(m[1], m[2]) for m in parsed if m]
        if any(len(d) * 3 // 4 > 5_000_000 for _, d in parsed):
            raise ValueError
    except ValueError, KeyError, TypeError:
        return JSONResponse({"reply": "Bad prompt or images"}, 400, CORS)
    root = root_of(current)
    if any(r.root == root for r in runs.values()):
        return JSONResponse({"reply": "A prompt is running"}, 409, CORS)
    session = db.execute("SELECT session FROM nodes WHERE id=?", (current,)).fetchone()[
        0
    ]
    run = Run(secrets.token_urlsafe(16), current, root, prompt, *load(current))
    runs[run.id] = run

    def set_status(s: str) -> None:
        run.status = s

    try:
        ctx = view_context()
        message = f"{ctx}\n\n{prompt}" if ctx else prompt
        run.task = asyncio.create_task(
            chat(message, parsed, session, set_status, run.id, system_prompt())
        )
        reply, session = await run.task
        if not run.built:
            try:
                run.built = await asyncio.to_thread(
                    build, run.part, run.mech, reporter(run.base, run)
                )
            finally:
                reporter(run.base)("")
        cur = db.execute(
            "INSERT INTO nodes(parent, prompt, reply, session, brep, mjb, topo, mech, images) VALUES(?,?,?,?,?,?,?,?,?)",
            (
                run.base,
                prompt,
                reply,
                session,
                dump(run.part),
                *run.built,
                mech_json(run.part, run.mech),
                json.dumps(images),
            ),
        )
        assert cur.lastrowid
        if current == run.base:
            part, mech, built, dirty = run.part, run.mech, run.built, False
            current = cur.lastrowid
            set_current(current)
        t = asyncio.create_task(autoname_quietly(root))
        bg_tasks.add(t)
        t.add_done_callback(bg_tasks.discard)
        return JSONResponse({"reply": reply}, headers=CORS)
    except (ChatError, asyncio.CancelledError) as e:
        if isinstance(e, asyncio.CancelledError):
            return JSONResponse({"reply": "Stopped."}, headers=CORS)
        return JSONResponse({"reply": f"Error: {e}"}, status_code=500, headers=CORS)
    finally:
        if run.task:
            run.task.cancel()
        del runs[run.id]
        version += 1


@server.custom_route("/stop", methods=["POST"])
async def stop(request: Request) -> Response:
    if bad := forbidden(request):
        return bad
    root = int(await request.body())
    for r in runs.values():
        if r.root == root and r.task:
            r.task.cancel()
    return Response(headers=CORS)


@server.custom_route("/snapshot", methods=["POST"])
async def snapshot_route(request: Request) -> Response:
    if bad := forbidden(request):
        return bad
    snapshots[:] = [await request.body()]
    return Response(headers=CORS)


@server.custom_route("/checkout", methods=["POST"])
async def checkout(request: Request) -> Response:
    if bad := forbidden(request):
        return bad
    switch(int(await request.body()))
    return Response(headers=CORS)


@server.custom_route("/new", methods=["POST"])
async def new(request: Request) -> Response:
    if bad := forbidden(request):
        return bad
    row = db.execute(
        "SELECT id FROM nodes r WHERE parent IS NULL AND (brep IS NULL OR brep=x'')"
        " AND NOT EXISTS(SELECT 1 FROM nodes c WHERE c.parent=r.id)"
    ).fetchone()
    if row:
        switch(row[0])
    else:
        cur = db.execute(
            "INSERT INTO nodes(parent, prompt, reply, brep, mech) VALUES(NULL, 'Start', '', ?, '{}')",
            (b"",),
        )
        assert cur.lastrowid
        switch(cur.lastrowid)
    return Response(str(current), headers=CORS)


@server.custom_route("/export", methods=["POST"])
async def export(request: Request) -> Response:
    if bad := forbidden(request):
        return bad
    path = Path((await request.body()).decode())
    ext = path.suffix.lower()
    if ext not in (".stl", ".step", ".stp", ".3mf"):
        return Response("Use a .3mf, .step or .stl file name", 400, CORS)
    if not part.solids():
        return Response("Nothing to export", 400, CORS)
    kids = [
        b for b in (part.children if labels(part) else [part]) if not is_hw(b.label)
    ]
    if not kids and ext in (".3mf", ".stl"):
        return Response("Only hardware (hw_), nothing to print", 400, CORS)

    def write() -> None:
        if ext == ".3mf":
            mesher = Mesher()
            for b in kids:
                mesher.add_shape(b)
            mesher.write(str(path))
        elif ext == ".stl":
            export_stl(build123d.Compound(kids), str(path))
        else:
            export_step(part, str(path))

    try:
        await asyncio.to_thread(write)
    except (OSError, RuntimeError) as e:
        return Response(str(e), 400, CORS)
    return Response(headers=CORS)


@server.custom_route("/report", methods=["POST"])
async def report_route(request: Request) -> Response:
    if bad := forbidden(request):
        return bad
    try:
        body = json.loads(await request.body())
        path, names = body["path"], body["bodies"]
    except ValueError, KeyError, TypeError:
        return Response('Send {"path": "x.pdf", "bodies": [label, ...]}', 400, CORS)
    known = labels(part)
    if not isinstance(path, str) or not path.lower().endswith(".pdf"):
        return Response("Use a .pdf file name", 400, CORS)
    if not names or not isinstance(names, list):
        return Response("Select at least one body", 400, CORS)
    if unknown := [x for x in names if x not in known]:
        return Response(f"Unknown bodies: {unknown}", 400, CORS)
    root = root_of(current)
    (name,) = db.execute("SELECT name FROM nodes WHERE id=?", (root,)).fetchone()
    if not name:
        row = db.execute(
            "SELECT prompt FROM nodes WHERE parent=? ORDER BY id", (root,)
        ).fetchone()
        name = row[0] if row else "Empty project"
    project = " ".join(name.split())[:80]
    note = reporter(current)
    try:
        await asyncio.to_thread(
            report.make_report, part, list(dict.fromkeys(names)), path, note, project
        )
    except Exception as e:  # noqa: BLE001 - any failure goes back to the user
        return Response(str(e) or type(e).__name__, 400, CORS)
    finally:
        note("")
    return Response(headers=CORS)


@server.custom_route("/lineage", methods=["GET"])
async def lineage(_request: object) -> JSONResponse:
    rows = db.execute(
        "SELECT id, parent, prompt, reply, images, name FROM nodes ORDER BY id"
    )
    keys = ("id", "parent", "prompt", "reply")
    nodes = [
        dict(zip(keys, r), images=json.loads(r[4] or "[]"), name=r[5]) for r in rows
    ]
    return JSONResponse(
        {
            "current": current,
            "nodes": nodes,
            "runs": [
                {"root": r.root, "base": r.base, "prompt": r.prompt, "status": r.status}
                for r in runs.values()
            ],
        },
        headers=CORS,
    )


@server.custom_route("/events", methods=["GET"])
async def events(request: Request) -> StreamingResponse:
    async def stream():
        sent = sent_status = sent_snap = sent_prog = None
        while not await request.is_disconnected():
            if version != sent:
                sent = version
                yield f"event: version\ndata: {sent}\n\n"
            if (st := [(r.id, r.status) for r in runs.values()]) != sent_status:
                sent_status = st
                yield "event: status\ndata: \n\n"
            base, text = progress
            if (text := text if base == current else "") != (sent_prog or ""):
                sent_prog = text
                yield f"event: progress\ndata: {text}\n\n"
            if sent_snap is None:
                sent_snap = snapshot_request
            elif snapshot_request != sent_snap:
                sent_snap = snapshot_request
                yield f"event: snapshot\ndata: {sent_snap}\n\n"
            await asyncio.sleep(0.2)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={**CORS, "Cache-Control": "no-cache"},
    )


def target(ctx: Context) -> tuple[Run | None, Any, dict]:
    r = runs.get((ctx.headers or {}).get("x-mjcad-run", ""))
    return (r, r.part, r.mech) if r else (None, part, mech)


def info(part: Any, mech: dict) -> str:
    if not part.solids():
        return "empty part"
    b = part.bounding_box()
    return (
        f"bbox min=({b.min.X:.2f}, {b.min.Y:.2f}, {b.min.Z:.2f}) "
        f"max=({b.max.X:.2f}, {b.max.Y:.2f}, {b.max.Z:.2f}) mm; "
        f"volume={part.volume:.2f} mm^3; faces={len(part.faces())} "
        f"edges={len(part.edges())} solids={len(part.solids())}; "
        f"bodies={labels(part) or 1} joints={list(mech['joints'])} "
        f"constraints={len(mech['constraints'])}"
    )[:20000]


@server.tool()
def get_part_info(ctx: Context) -> str:
    """Summarise the current part: bounding box (mm), volume (mm^3) and counts.

    Units are mm, Z is up. Faces, edges and vertices are indexed as part.faces()[i],
    part.edges()[i] and part.vertices()[i]; indices become invalid whenever the part changes.
    """
    _, p, m = target(ctx)
    return info(p, m)


@server.tool()
def get_selection(ctx: Context) -> str:
    """Describe what the user selected in the viewer, as JSON.

    Each item has type ("face", "edge" or "vertex"), index (part.faces()[index],
    part.edges()[index] or part.vertices()[index]), geom_type and centre (mm, Z up;
    for a vertex the point). Faces also have
    normal (at the centre) and area (mm^2); edges also have length (mm).
    Body items (the user picked a whole labelled body) have type "body", label,
    index (position in the labelled children), bbox min and max (mm), volume
    (mm^3) and joint (its joints entry, if any).
    Indices are invalid after the part changes (run_build123d clears the selection).
    The output is {"selection": [...], "visible": [...], "hidden": [...]}: the body
    labels the user currently shows and hides in the viewer (hidden bodies are not
    what "it" or "this part" refers to).
    """
    r, part, mech = target(ctx)
    if r and r.base != current:
        return json.dumps({"selection": [], "visible": [], "hidden": []})
    out = []
    for s in selection:
        i = s["index"]
        if s["type"] == "body":
            n = labels(part).index(s["label"])
            b = part.children[n]
            bb = b.bounding_box()
            out.append(
                {
                    "type": "body",
                    "label": s["label"],
                    "index": n,
                    "min": [bb.min.X, bb.min.Y, bb.min.Z],
                    "max": [bb.max.X, bb.max.Y, bb.max.Z],
                    "volume": b.volume,
                    "joint": mech["joints"].get(s["label"]),
                }
            )
            continue
        if s["type"] == "face":
            f = part.faces()[i]
            n = f.normal_at(f.center())
            extra = {"normal": [n.X, n.Y, n.Z], "area": f.area}
            o = f
        elif s["type"] == "vertex":
            o = part.vertices()[i]
            extra = {}
        else:
            o = part.edges()[i]
            extra = {"length": o.length}
        c = o.center()
        out.append(
            {
                "type": s["type"],
                "index": i,
                "geom_type": str(o.geom_type),
                "centre": [c.X, c.Y, c.Z],
                **extra,
            }
        )
    names = labels(part)
    return json.dumps(
        {
            "selection": out,
            "visible": [n for n in names if n not in hidden],
            "hidden": [n for n in names if n in hidden],
        }
    )


@server.tool()
def check_print(ctx: Context) -> str:
    """Check that the current part can be 3D printed on the user's printers (if shared), else a 250 x 220 x 270 mm FDM bed.

    Lists every body (labelled child, or the whole part): bbox size in mm, volume,
    solid count (should be 1), validity and whether it fits the printers (or bed). Bodies labelled
    hw_ (after an optional group/ prefix) are purchased hardware: listed as "hardware (not printed)" with no bed check. Then flags
    every pair of bodies that overlaps ("OVERLAP", interference volume in mm^3) or
    is closer than 0.2 mm ("too tight (x mm)"); printed parts that overlap fuse and
    parts that nearly touch bind (hardware is only checked for overlap). Ends with "OK" if nothing is flagged; otherwise
    fix each flagged item and call it again. Pairwise checks can be slow for gears.
    """
    _, part, _ = target(ctx)
    if not part.solids():
        return "empty part"
    names = labels(part)
    bodies = part.children if names else [part]
    names = names or ["part"]
    beds = {p.model: sorted(p.volume) for p in chosen()} or {"": [220, 250, 270]}
    out, bad = [], 0
    hw = [is_hw(n) for n in names]
    for n, b in zip(names, bodies, strict=True):
        if is_hw(n):
            out.append(f"{n}: hardware (not printed)")
            continue
        s = b.bounding_box().size
        dims = sorted((s.X, s.Y, s.Z))
        ok = [
            m
            for m, bed in beds.items()
            if all(d <= x for d, x in zip(dims, bed, strict=True))
        ]
        fits = bool(ok)
        fit = (
            ("fits bed" if fits else "DOES NOT FIT BED")
            if "" in beds
            else f"fits: {', '.join(ok)}"
            if fits
            else "FITS NO PRINTER"
        )
        solids, valid = len(b.solids()), b.is_valid
        bad += not (fits and valid and solids == 1)
        out.append(
            f"{n}: bbox {s.X:.1f}x{s.Y:.1f}x{s.Z:.1f} mm, volume {b.volume:.1f} mm^3, "
            f"solids {solids}{'' if solids == 1 else ' WARNING'}, "
            f"{'valid' if valid else 'INVALID'}, {fit}"
        )
    for (i, a), (j, b) in itertools.combinations(enumerate(bodies), 2):
        v = (a & b).volume
        if v > 0.01:
            out.append(f"{names[i]} / {names[j]}: OVERLAP {v:.2f} mm^3")
            bad += 1
        elif not (hw[i] or hw[j]) and (d := a.distance_to(b)) < 0.2:
            out.append(f"{names[i]} / {names[j]}: too tight ({d:.2f} mm)")
            bad += 1
    return "\n".join([*out, "OK" if not bad else f"{bad} problem(s)"])[:20000]


@server.tool()
def standard_parts(query: str = "") -> str:
    """List standard parts from bd_warehouse, gears from py_gearworks motors (`parts.motor`) and hardware (`parts.hardware()`) (use them via run_build123d).

    With no query: the available part classes by module. With a class name (e.g.
    "SocketHeadCapScrew"): its types and sizes, or its signature if it has none.
    """
    classes: dict[str, dict[str, Any]] = {
        m: {
            n: c
            for n, c in vars(mod).items()
            if inspect.isclass(c)
            and c.__module__ == mod.__name__
            and not n.startswith("_")
            and not inspect.isabstract(c)
        }
        for m, mod in WAREHOUSE.items()
    }
    if not query:
        classes["gearworks"] = GEARS
        classes["motors"] = parts.MOTORS
        classes["parts"] = parts.HARDWARE
        return "\n".join(f"{m}: {', '.join(cs)}" for m, cs in classes.items() if cs)[
            :3000
        ]
    classes["gearworks"] = GEARS
    classes["motors"] = parts.MOTORS
    classes["parts"] = parts.HARDWARE
    for cs in classes.values():
        if query in cs:
            c = cs[query]
            if hasattr(c, "types") and hasattr(c, "sizes"):
                out = [f"{t}: {', '.join(c.sizes(t))}" for t in sorted(c.types())]
                return "\n".join(out)[:3000]
            if inspect.isfunction(c):
                return f"parts.{query}{inspect.signature(c)}: {c.__doc__}"
            if isinstance(c, dict):
                return f"parts.motor({query!r}, length=None): {json.dumps(c)}"
            return f"{query}{inspect.signature(c.__init__)}"[:1500]
    return f"Unknown class {query!r}; call standard_parts() with no query for the list."


@server.tool()
async def get_view(ctx: Context) -> Image | str:
    """Return a PNG screenshot of the user's current 3D view.

    It shows the part as the user sees it, including their selection highlights
    in orange. Use it to check a change visually or to understand what the user
    is looking at.
    """
    global snapshot_request
    r, _, _ = target(ctx)
    if r and r.base != current:
        return "The user is viewing another project; no view available."
    snapshots.clear()
    snapshot_request += 1
    for _ in range(25):
        await asyncio.sleep(0.2)
        if snapshots:
            return Image(data=snapshots[0], format="png")
    return "No screenshot received: no viewer is connected."


def printed(out: io.StringIO) -> str:
    s = out.getvalue()
    if not s.strip():
        return ""
    return "\n\nOutput:\n" + (f"[truncated]\n{s[-4000:]}" if len(s) > 4000 else s)


@server.tool()
def run_build123d(code: str, ctx: Context) -> str:
    """Run build123d Python code that replaces the current part and its mechanism.

    Units are mm, Z is up. The namespace has everything from build123d
    (`from build123d import *`), the bd_warehouse modules for standard hardware
    (`fastener`, `bearing`, `thread`, `pipe`, `flange`, `sprocket`, `o_rings`,
    `retaining_ring`, `shaft_key`; e.g. `fastener.SocketHeadCapScrew("M3-0.5", 10)`,
    `fastener.ClearanceHole(screw)`; list them with standard_parts), `gearworks` (py_gearworks, for gears, see below), `parts` (standard motors, see Motors), `part` (the current part), `joints` (dict) and
    `constraints` (list); the code may reassign all three. The code must leave a
    build123d Shape in `part`. On an error (or an invalid mechanism) the message
    is returned and the old state is kept. On success the selection is cleared and
    the part summary is returned. Face/edge indices (part.faces()[i],
    part.edges()[i]) are invalid after any change. Whatever the code print()s (and
    writes to stderr) is returned too, under "Output:" (last 4000 characters), also
    when the code raises: print values you want to check.

    Group related bodies by putting a group prefix in the label: `frame/hw_post_1`,
    `x_axis/carriage` (one level); `hw_` goes on the last segment. Joints, constraints and
    parents use the full label.

    Moving parts: make `part` a Compound whose direct children each have a unique
    `label`: `a.label = "gear_a"; part = Compound(children=[a, b])`. Every labelled
    child is one rigid body in the physics simulation (the user can drag it in the
    viewer). A part without labelled children is one fixed body, except that several
    separate solids are split automatically into bodies part_1, part_2, ... (still
    label them yourself). Every physically separate part is its own labelled child;
    never fuse separate parts unless the user asks for one part. Parts that move in
    reality get their natural joint without being asked: gears, pulleys, wheels, shafts
    hinge about their axis; sliders, pistons, drawers slide; levers, doors, linkage bars
    hinge at the pivot. Base plates, housings and frames stay fixed.

    `joints` maps a body label to one joint (all coordinates in world mm, at the
    initial pose, axes are directions):
      {"type": "hinge", "axis": [x,y,z], "pos": [x,y,z]}   turns about the axis through pos (rad)
      {"type": "slide", "axis": [x,y,z]}                   moves along the axis (mm)
      {"type": "ball", "pos": [x,y,z]}  or  {"type": "free"}
      {"type": "fixed", "parent": "base"}                  glued to its parent
    Optional keys: "range": [lo, hi] (rad for hinge/ball, mm for slide), "stiffness" (a spring back to
    the initial position, hinge/slide) and
    "parent": label of the body this body is attached to (a kinematic tree, e.g. an
    arm on a rotating base; the joint then moves with the parent). A body with no
    entry in `joints` and no parent is fixed to the world.

    `constraints` is a list that couples bodies:
      {"type": "joint", "a": A, "b": B, "ratio": r}   q_b = r * q_a (both need hinge/slide joints)
      {"type": "connect", "a": A, "b": B, "point": [x,y,z]}  pins A and B together at that
          world point (B omitted = pin to the world); use it to close loops
      {"type": "weld", "a": A, "b": B}                 locks A and B in their current relative pose

    Gears: use `gearworks` (py_gearworks), never hand-made teeth. `gearworks.SpurGear(
    number_of_teeth, height=, module=, backlash=, z_anchor=, profile_shift=, helix_angle
    (HelicalGear, rad), center=, angle=)`; `SpurRingGear` is an internal gear.
    `b.mesh_to(a)` moves b to the correct centre distance from a (default direction +X;
    `target_dir=gearworks.UP` is +Y) and turns it into mesh;
    `.build_part()` returns the build123d Part at that place; `.center` is the centre
    (mm, a numpy array). z_anchor=0.5 centres the gear on z=0 (default: sits on z=0 and
    goes up). Gears are solid discs: cut the shaft hole yourself. backlash is a factor of
    the module added per gear; 0.15 gives a free-running FDM mesh (0.22 mm gap at m=1.5).
    Example, two meshing spur gears with 20 and 12 teeth, module 1.5 (centre distance 24):
      ga = gearworks.SpurGear(20, height=8, module=1.5, backlash=0.15, z_anchor=0.5)
      gb = gearworks.SpurGear(12, height=8, module=1.5, backlash=0.15, z_anchor=0.5)
      gb.mesh_to(ga)
      a, b = ga.build_part(), gb.build_part()
      a.label, b.label = "a", "b"; part = Compound(children=[a, b])
      joints = {"a": {"type": "hinge", "axis": [0,0,1], "pos": [0,0,0]},
                "b": {"type": "hinge", "axis": [0,0,1], "pos": [*gb.center[:2], 0]}}
      constraints = [{"type": "joint", "a": "a", "b": "b", "ratio": -20/12}]
    The ratio is -(teeth_a / teeth_b) for external gears (they turn in opposite
    directions) and +(teeth_a / teeth_b) for an internal gear (same direction).
    Example, a 12-tooth planet inside a 36-tooth ring gear (centre distance 18):
      gr = gearworks.SpurRingGear(36, height=8, module=1.5, backlash=0.15, z_anchor=0.5)
      gp = gearworks.SpurGear(12, height=8, module=1.5, backlash=0.15, z_anchor=0.5)
      gp.mesh_to(gr)
      ring, planet = gr.build_part(), gp.build_part()
      ring.label, planet.label = "ring", "planet"; part = Compound(children=[ring, planet])
      joints = {"ring": {"type": "hinge", "axis": [0,0,1], "pos": [0,0,0]},
                "planet": {"type": "hinge", "axis": [0,0,1], "pos": [*gp.center[:2], 0]}}
      constraints = [{"type": "joint", "a": "planet", "b": "ring", "ratio": 12/36}]

    Example, planetary set (sun 12, 3 planets 12, ring 36). Mesh each planet to the ring
    first, then the sun to the first planet (meshing the planets to the sun overlaps the ring):
      kw = dict(height=8, module=1.5, backlash=0.15, z_anchor=0.5)
      ring, sun = gearworks.SpurRingGear(36, **kw), gearworks.SpurGear(12, **kw)
      ds = gearworks.PlanetaryGearset(12, 36, 12, 3).get_planet_directions_distributed()
      ps = [gearworks.SpurGear(12, **kw) for _ in ds]
      for p, d in zip(ps, ds): p.mesh_to(ring, target_dir=d)
      sun.mesh_to(ps[0], target_dir=-ds[0])
      bodies = [sun, ring, *ps]
      for b, n in zip(bodies, ["sun", "ring", "p0", "p1", "p2"]): b.part = b.build_part(); b.part.label = n
      part = Compound(children=[b.part for b in bodies])

    Example, four-bar linkage (ground fixed, crank pivots on the ground, coupler hangs on
    the crank tip, rocker pivots on the ground, coupler and rocker meet at point P):
      joints = {"crank": {"type": "hinge", "axis": [0,1,0], "pos": [0,0,0]},
                "coupler": {"type": "hinge", "axis": [0,1,0], "pos": [30,0,0], "parent": "crank"},
                "rocker": {"type": "hinge", "axis": [0,1,0], "pos": [100,0,0]}}
      constraints = [{"type": "connect", "a": "coupler", "b": "rocker", "point": P}]

    Purchased hardware (screws, nuts, bearings, inserts) gets a label starting with
    `hw_` (after an optional group prefix): it is not printed, so it is skipped in .3mf/.stl export and the bed check.

    Motors: standard motors (steppers, servos, DC, BLDC) are hardware: `stator, rotor =
    parts.motor("NEMA17", 40)`; `parts.motors()` lists them with mount holes, boss, shaft
    diameter and typical rpm (mounting face on z=0, shaft along +Z; move both with `Pos`/`Rot`).
    Label them `hw_motor...` and `hw_motor..._shaft`. The stator is fixed; the rotor hinges
    about the shaft axis, and `"motor": speed` in its joint (rad/s for a hinge, mm/s for a
    slide; e.g. 2, slower than the real rpm so the motion is visible) makes it turn when the
    user presses Play in the viewer. Parts on the shaft (pinion, coupler) get a `fixed` joint
    with `parent` = the rotor. The printed mount needs a recess for the boss (+0.4 mm) and
    clearance holes (M3: 3.2 mm) on the motor's hole pattern.

    Hardware: aluminium extrusions, T-nuts, brackets, rods, linear bearings, lead screws and
    nuts, couplers, GT2 pulleys and idlers are in `parts` (`parts.hardware()` lists them with
    orientation and sizes). Label them `hw_...` (skipped in print export). Extrusions, T-nuts and
    brackets get `fixed` joints; a linear bearing or carriage slides on a rod with a `slide`
    joint whose `parent` is the rod's body (so contact is skipped). A lead screw nut is driven
    by a constraint from the screw's hinge: ratio = lead/(2*pi)*0.001 (the slide is in m inside
    the constraint, lead in mm: 8 mm lead gives 0.00127); a belt-driven carriage likewise with
    ratio = PD/2*0.001 (PD = teeth*2/pi mm). Printed parts need clearance: rod holes d+0.3,
    bearing pockets OD+0.2; they join an extrusion only via T-nuts and screws. Every slide joint needs "range": [lo, hi]
    in mm, its real travel from the initial position (a lead screw nut stops before the screw's
    end supports), or the motor drives it off the end.

    Furniture hardware: `parts.cup_hinge("110")` -> (door part, cabinet part), `parts.butt_hinge("75x50")`
    -> (leaf, leaf) and `parts.drawer_slide(450)` -> (cabinet member, drawer member); each docstring in
    `parts.hardware()` gives its origin, bore/clearance rules and joint axis. A door gets 2 cup hinges
    (3 above about 900 mm), a drawer a pair of slides; label them in the group, e.g. `door_1/hw_hinge_top`.

    Contacts are on between all bodies (each part is decomposed into convex pieces, so
    gear teeth and cam profiles collide accurately; building takes a few seconds per
    complex part). A mechanism can be driven by contact or by constraints:
      - contact: gear teeth, a cam pushing a follower, a part stopping against a block.
        Give meshing gears backlash=0.15 in gearworks (check_print wants a 0.2 mm gap; for other teeth make each tooth
        thinner) and hinge every moving part; for a follower held on a cam give its
        joint a "stiffness" (spring towards the initial position, SI: N/m or N*m/rad,
        e.g. 5), because gravity is off.
      - constraints: exact kinematics (gear ratio, linkage loops), no tooth shape needed.
    Do not use both for the same pair: bodies linked by a constraint (a and b) never
    collide with each other. Parent and child never collide. Bodies must not overlap
    (they are printed as separate parts); run check_print after changes.
    """
    global part, mech, version, selection, seen, built, dirty
    r, old, old_mech = target(ctx)
    ns = {k: v for k, v in vars(build123d).items() if not k.startswith("_")}
    ns |= WAREHOUSE | {"parts": parts}
    ns |= {"gearworks": py_gearworks} | copy.deepcopy(old_mech) | {"part": old}
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            exec(code, ns)  # noqa: S102 - running agent-written code is the feature
        new = ns["part"]
        if not isinstance(new, build123d.Shape):
            raise TypeError(f"part must be a build123d Shape, got {type(new).__name__}")
        new.bounding_box()
        if not labels(new) and len(solids := new.solids()) > 1:
            for i, s in enumerate(solids, 1):
                s.label = f"part_{i}"
            new = build123d.Compound(children=solids)
        new_mech = json.loads(
            json.dumps({"joints": ns["joints"], "constraints": ns["constraints"]})
        )
        old_status = r.status if r else ""
        try:
            new_built = build(new, new_mech, reporter(r.base if r else current, r))
        finally:
            reporter(r.base if r else current)("")
            if r:
                r.status = old_status
    except Exception:  # noqa: BLE001 - any error in agent code goes back to the agent
        return traceback.format_exc() + printed(out)
    if r:
        r.part, r.mech, r.built = new, new_mech, new_built
    else:
        part, mech, built, dirty = new, new_mech, new_built, True
    if not r or r.base == current:
        selection, seen, version = [], "", version + 1
    return info(new, new_mech) + printed(out)


def guard(app: Any) -> Any:
    async def wrapped(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            hs = [h for h in scope["headers"] if h[0] != b"x-mjcad-run"]
            if scope["path"].startswith("/mcp/"):
                rid = scope["path"].removeprefix("/mcp/").rstrip("/")
                if rid not in runs:
                    return await Response(status_code=404)(scope, receive, send)
                hs.append((b"x-mjcad-run", rid.encode()))
                scope = {**scope, "path": "/mcp", "raw_path": b"/mcp"}
            scope = {**scope, "headers": hs}
        await app(scope, receive, send)

    return wrapped


def main() -> None:
    uvicorn.run(
        guard(server.streamable_http_app(streamable_http_path="/mcp")),
        host="127.0.0.1",
        port=8765,
        timeout_graceful_shutdown=1,
    )
