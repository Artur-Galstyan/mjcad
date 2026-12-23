import asyncio
import contextlib
import copy
import inspect
import io
import itertools
import json
import logging
import os
import re
import secrets
import sqlite3
import tempfile
import traceback
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import build123d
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
from build123d import Box, import_brep
from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.shared.exceptions import MCPError
from OCP.TopoDS import TopoDS_Iterator
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from mjcad import export, parts
from mjcad.cad import build, dump, is_hw, labels, topo
from mjcad.chat import (
    DEFAULT_GOOGLE_MODELS,
    DIR,
    ChatError,
    ProviderConfig,
    chat,
    list_google_models,
    name_project,
)
from mjcad.printers import CATALOG
from mjcad.settings import Settings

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
    ("code", "TEXT"),
):
    if col not in [r[1] for r in db.execute("PRAGMA table_info(nodes)")]:
        db.execute(f"ALTER TABLE nodes ADD COLUMN {col} {typ}")
db.execute("UPDATE nodes SET mech='{}', mjb=NULL, topo=NULL WHERE mech IS NULL")
row = db.execute("SELECT value FROM state WHERE key='topo_v'").fetchone()
if not row or row[0] != str(TOPO_V):
    db.execute("UPDATE nodes SET topo=NULL")
    db.execute("INSERT OR REPLACE INTO state VALUES('topo_v', ?)", (str(TOPO_V),))
db.commit()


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
prefs = Settings.load(db)
selection: list[dict] = []
hidden: list[str] = []
seen = ""


def effective_google_key() -> tuple[str, str]:
    if prefs.google_api_key:
        return prefs.google_api_key, "settings"
    if env := (
        os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    ).strip():
        return env, "env"
    return "", "none"


def provider_config() -> ProviderConfig:
    key, _ = effective_google_key()
    return ProviderConfig(
        provider=prefs.provider, google_api_key=key, google_model=prefs.google_model
    )


def ancestor_history(node_id: int) -> list[tuple[str, str, str | None]]:
    out: list[tuple[str, str, str | None]] = []
    i: int | None = node_id
    while i is not None:
        row = db.execute(
            "SELECT parent, prompt, reply, code FROM nodes WHERE id=?", (i,)
        ).fetchone()
        if row is None or row[0] is None:
            break
        out.append((row[1] or "", row[2] or "", row[3]))
        i = row[0]
    out.reverse()
    return out


async def call_mcp_tool(
    run_id: str, name: str, args: dict[str, Any]
) -> tuple[str, list[tuple[str, str]], bool]:
    ctx: Context[Any, Any] = Context(
        request_context=cast(
            Any,
            SimpleNamespace(request=SimpleNamespace(headers={"x-mjcad-run": run_id})),
        ),
        mcp_server=server,
    )
    try:
        res = await server.call_tool(name, args, context=ctx)
    except (ToolError, UnexpectedToolError, MCPError) as e:
        return str(e), [], True
    texts, imgs = [], []
    for c in getattr(res, "content", ()):
        if c.type == "text":
            texts.append(c.text)
        elif c.type == "image":
            imgs.append((c.mime_type, c.data))
    return "\n".join(texts), imgs, bool(getattr(res, "is_error", False))


async def mcp_tool_defs() -> list[dict[str, Any]]:
    return [
        {
            "name": t.name,
            "description": t.description or "",
            "input_schema": t.input_schema,
        }
        for t in await server.list_tools()
    ]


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
    codes: list[str] = field(default_factory=list)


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
                row = await asyncio.to_thread(
                    build, p, m, prefs.hw_collision == "detailed", reporter(cur)
                )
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
    _, key_source = effective_google_key()
    return JSONResponse(
        prefs.model_dump(exclude={"google_api_key"})
        | {
            "has_google_api_key": key_source != "none",
            "google_api_key_source": key_source,
        },
        headers=CORS,
    )


@server.custom_route("/settings", methods=["POST"])
async def set_settings(request: Request) -> Response:
    global prefs, built, version
    if bad := forbidden(request):
        return bad
    try:
        new, keys = prefs.patched(json.loads(await request.body()))
    except ValueError, TypeError:
        return Response(status_code=400, headers=CORS)
    old, prefs = prefs, new
    prefs.save(db, keys)
    if prefs.hw_collision != old.hw_collision:
        built = None
        db.execute("UPDATE nodes SET mjb=NULL, topo=NULL")
        version += 1
    db.commit()
    if "google_api_key" in keys and prefs.google_api_key:
        with contextlib.suppress(OSError):
            os.chmod(DIR / "mjcad.db", 0o600)
    return Response(headers=CORS)


@server.custom_route("/google/models", methods=["GET"])
async def get_google_models(request: Request) -> Response:
    if bad := forbidden(request):
        return bad
    key, _ = effective_google_key()
    if not key:
        return JSONResponse(
            {
                "models": DEFAULT_GOOGLE_MODELS,
                "live": False,
                "error": "No Google API key set",
            },
            headers=CORS,
        )
    try:
        models = await list_google_models(key)
    except ChatError as e:
        return JSONResponse(
            {"models": DEFAULT_GOOGLE_MODELS, "live": False, "error": str(e)},
            headers=CORS,
        )
    return JSONResponse(
        {
            "models": models or DEFAULT_GOOGLE_MODELS,
            "live": bool(models),
            "error": None if models else "No compatible Gemini models found",
        },
        headers=CORS,
    )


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


async def autoname(root: int) -> None:
    global version
    row = db.execute(
        "SELECT name, (SELECT prompt FROM nodes WHERE parent=?1 ORDER BY id LIMIT 1) FROM nodes WHERE id=?1 AND parent IS NULL",
        (root,),
    ).fetchone()
    if row is None or row[0] is not None or not row[1]:
        return
    name = await name_project(row[1], config=provider_config())
    cur = db.execute(
        "UPDATE nodes SET name=? WHERE id=? AND name IS NULL", (name, root)
    )
    db.commit()
    if cur.rowcount:
        version += 1


async def autoname_quietly(root: int) -> None:
    try:
        await autoname(root)
    except Exception:
        logging.getLogger(__name__).exception("autoname failed")


bg_tasks: set[asyncio.Task] = set()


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
    return [CATALOG[i] for i in prefs.printers] if prefs.send_printers else []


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
    cfg = provider_config()
    history = ancestor_history(current)
    run = Run(secrets.token_urlsafe(16), current, root, prompt, *load(current))
    runs[run.id] = run

    def set_status(s: str) -> None:
        run.status = s

    async def run_tool(
        name: str, args: dict[str, Any]
    ) -> tuple[str, list[tuple[str, str]], bool]:
        return await call_mcp_tool(run.id, name, args)

    try:
        ctx = view_context()
        message = f"{ctx}\n\n{prompt}" if ctx else prompt
        tdefs = await mcp_tool_defs() if cfg.provider == "google" else None
        run.task = asyncio.create_task(
            chat(
                message,
                parsed,
                session,
                set_status,
                run.id,
                system_prompt(),
                config=cfg,
                history=history,
                tool_defs=tdefs,
                call_tool=run_tool if cfg.provider == "google" else None,
            )
        )
        reply, session = await run.task
        if not run.built:
            try:
                run.built = await asyncio.to_thread(
                    build,
                    run.part,
                    run.mech,
                    prefs.hw_collision == "detailed",
                    reporter(run.base, run),
                )
            finally:
                reporter(run.base)("")
        code = "\n\n# ---\n\n".join(run.codes) or None
        cur = db.execute(
            "INSERT INTO nodes(parent, prompt, reply, session, brep, mjb, topo, mech, images, code) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                run.base,
                prompt,
                reply,
                session,
                dump(run.part),
                *run.built,
                mech_json(run.part, run.mech),
                json.dumps(images),
                code,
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
async def export_route(request: Request) -> Response:
    if bad := forbidden(request):
        return bad
    try:
        body = json.loads(await request.body())
        path, names = body["path"], body["bodies"]
        if not isinstance(path, str) or not isinstance(names, list):
            raise TypeError
        if not all(isinstance(n, str) for n in names):
            raise TypeError
    except ValueError, KeyError, TypeError:
        return Response('Send {"path": "x.3mf", "bodies": [label, ...]}', 400, CORS)
    suffix = Path(path).suffix.lower()
    if suffix not in export.SUFFIXES:
        return Response("Use a .3mf, .step, .stl or .pdf file name", 400, CORS)
    if not names:
        return Response("Select at least one body", 400, CORS)
    p, cur, project = part, current, ""
    if not p.solids():
        return Response("Nothing to export", 400, CORS)
    if unknown := [n for n in names if n not in export.bodies(p)]:
        return Response(f"Unknown bodies: {unknown}", 400, CORS)
    if suffix == ".pdf":
        root = root_of(cur)
        await autoname_quietly(root)
        (name,) = db.execute("SELECT name FROM nodes WHERE id=?", (root,)).fetchone()
        if not name:
            row = db.execute(
                "SELECT prompt FROM nodes WHERE parent=? ORDER BY id", (root,)
            ).fetchone()
            name = row[0] if row else "Empty project"
        project = " ".join(name.split())[:80]
    note = reporter(cur)
    try:
        await asyncio.to_thread(export.write, p, names, path, note, project)
    except Exception as e:  # noqa: BLE001 - any failure goes back to the user
        reason = str(e) or type(e).__name__
        return Response(f"Could not write {path}: {reason}", 400, CORS)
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
    `hw_` (after an optional group prefix): it is not printed, so it is left out of the export by default and skipped in the bed check.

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
    orientation and sizes). Label them `hw_...` (left out of the export by default). Extrusions, T-nuts and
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
            new_built = build(
                new,
                new_mech,
                prefs.hw_collision == "detailed",
                reporter(r.base if r else current, r),
            )
        finally:
            reporter(r.base if r else current)("")
            if r:
                r.status = old_status
    except Exception:  # noqa: BLE001 - any error in agent code goes back to the agent
        return traceback.format_exc() + printed(out)
    if r:
        r.part, r.mech, r.built = new, new_mech, new_built
        r.codes.append(code)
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
