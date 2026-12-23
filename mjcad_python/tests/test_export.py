import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

from starlette.requests import Request

_ORIG_HOME = os.environ.get("HOME")
_TMP_DIR = tempfile.TemporaryDirectory()
os.environ["HOME"] = _TMP_DIR.name

import build123d
from build123d import Box, Compound, Mesher, Pos, import_step, import_stl

import mjcad
from mjcad.settings import Settings

assert str(sys.modules["mjcad.chat"].DIR).startswith(_TMP_DIR.name)
TMP = Path(_TMP_DIR.name)
SUFFIXES = (".3mf", ".step", ".STP", ".Stl", ".pdf")


def _request(body: Any, origin: str | None = None) -> Request:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": raw, "more_body": False}

    headers = [(b"origin", origin.encode())] if origin else []
    return Request({"type": "http", "method": "POST", "headers": headers}, receive)


async def _export(path: Any, names: Any) -> tuple[int, str]:
    r = await mjcad.export_route(_request({"path": path, "bodies": names}))
    return r.status_code, bytes(r.body).decode()


def _labelled() -> Compound:
    a, b, hw = (
        Box(10, 10, 10),
        Pos(30, 0, 0) * Box(20, 10, 10),
        Pos(0, 30, 0) * Box(5, 5, 5),
    )
    a.label, b.label, hw.label = "a", "g/b", "g/hw_c"
    return Compound(children=[a, b, hw])


def _state(part: Any) -> list[tuple[str, float, tuple, bool]]:
    return [
        (c.label, round(c.volume, 3), tuple(c.center()), c.parent is part)
        for c in part.children
    ]


def _volumes(path: Path) -> list[float]:
    if path.suffix.lower() in (".step", ".stp"):
        shapes = import_step(path).solids()
    else:
        shapes = Mesher().read(path)
    return sorted(round(s.volume) for s in shapes)


async def test_formats_and_subsets() -> None:
    mjcad.part = part = _labelled()
    before, total = _state(part), part.volume
    for suffix in SUFFIXES:
        path = TMP / f"all{suffix}"
        assert await _export(str(path), ["a", "g/b", "g/hw_c"]) == (200, "")
        assert path.stat().st_size > 0

    for suffix in (".3mf", ".step", ".stl", ".pdf"):
        for names, volumes in ((["g/hw_c", "a"], [125, 1000]), (["g/b"], [2000])):
            path = TMP / f"sub{len(names)}{suffix}"
            assert (await _export(str(path), names))[0] == 200
            assert path.stat().st_size > 0
            if suffix == ".stl":  # one mesh: count its triangles
                mesh = import_stl(path)
                triangles = int.from_bytes(path.read_bytes()[80:84], "little")
                assert triangles == 12 * len(names)
                assert round(mesh.bounding_box().max.X) == (5 if "a" in names else 40)
            elif suffix != ".pdf":
                assert _volumes(path) == volumes, (suffix, names)
            if suffix == ".step":
                text = path.read_text()
                for label in ("a", "g/b", "g/hw_c"):
                    assert (f"PRODUCT('{label}'" in text) == (label in names), label

    back = import_step(TMP / "all.step")
    # import_step itself turns "/" into "_"; the file text is checked above
    assert sorted(c.label for c in back.children) == ["a", "g_b", "g_hw_c"]
    assert mjcad.part is part and part.volume == total
    assert _state(part) == before


async def test_unlabelled() -> None:
    mjcad.part = Box(10, 20, 30)
    for suffix in SUFFIXES:
        path = TMP / f"one{suffix}"
        assert await _export(str(path), ["part"]) == (200, ""), suffix
        assert path.stat().st_size > 0
    assert _volumes(TMP / "one.step") == [6000]


async def test_errors() -> None:
    mjcad.part = _labelled()
    ok = str(TMP / "x.stl")
    for body in (b"nope", [], {"path": ok}, {"path": 1, "bodies": ["a"]}):
        assert (await mjcad.export_route(_request(body))).status_code == 400, body
    for path, names, message in (
        (ok, "a", "Send"),
        (ok, [1], "Send"),
        (str(TMP / "x.obj"), ["a"], "file name"),
        (ok, [], "at least one"),
        (ok, ["a", "nope"], "Unknown bodies: ['nope']"),
        (str(TMP / "missing" / "x.stl"), ["a"], "missing"),
        (str(TMP / "missing" / "x.pdf"), ["a"], "missing"),
    ):
        status, text = await _export(path, names)
        assert status == 400 and message in text, (path, names, text)
        if message == "missing":
            assert text.startswith(f"Could not write {path}: "), text
        assert mjcad.progress[1] == ""
    mjcad.part = build123d.Compound([])
    assert await _export(ok, ["part"]) == (400, "Nothing to export")
    r = await mjcad.export_route(_request({}, origin="https://evil.test"))
    assert r.status_code == 403
    assert not Path(ok).exists()


def test_settings_load() -> None:
    mjcad.db.executemany(
        "INSERT OR REPLACE INTO state VALUES(?, ?)",
        [
            ("hw_collision", "detailed"),
            ("printers", json.dumps([next(iter(mjcad.CATALOG))])),
            ("send_printers", "1"),
            ("provider", "google"),
            ("google_api_key", " key "),
            ("google_model", "gemini-4-neon"),
        ],
    )
    old = Settings.load(mjcad.db)
    assert old.model_dump() == {
        "hw_collision": "detailed",
        "printers": [next(iter(mjcad.CATALOG))],
        "send_printers": True,
        "provider": "google",
        "google_api_key": "key",
        "google_model": "gemini-4-neon",
    }
    known = next(iter(mjcad.CATALOG))
    mjcad.db.execute(
        "UPDATE state SET value=? WHERE key='printers'", (json.dumps([known, "nope"]),)
    )
    assert Settings.load(mjcad.db) == old
    for key, bad, default in (
        ("hw_collision", "x", "simple"),
        ("printers", "not json", []),
        ("printers", '["nope"]', []),
        ("send_printers", "yes", False),
        ("provider", None, "claude"),
        ("google_model", "../x", "gemini-4-carbon"),
    ):
        good = mjcad.db.execute(
            "SELECT value FROM state WHERE key=?", (key,)
        ).fetchone()
        mjcad.db.execute("UPDATE state SET value=? WHERE key=?", (bad, key))
        assert Settings.load(mjcad.db) == old.model_copy(update={key: default}), key
        mjcad.db.execute("UPDATE state SET value=? WHERE key=?", (good[0], key))


async def test_settings_patch() -> None:
    mjcad.prefs = Settings()
    mjcad.db.execute("DELETE FROM state WHERE key != 'current'")
    rows = mjcad.db.execute("SELECT * FROM state").fetchall()
    printer = next(iter(mjcad.CATALOG))
    for bad in (
        {"send_printers": "yes"},
        {"send_printers": 1},
        {"printers": ["nope"]},
        {"printers": printer},
        {"google_model": "x\n"},
        {"google_api_key": 5},
        [],
    ):
        body = {"hw_collision": "detailed"} | bad if isinstance(bad, dict) else bad
        assert (await mjcad.set_settings(_request(body))).status_code == 400, bad
    assert mjcad.prefs == Settings()
    assert mjcad.db.execute("SELECT * FROM state").fetchall() == rows

    version = mjcad.version
    body = {"printers": [printer, printer], "send_printers": True, "provider": None}
    assert (await mjcad.set_settings(_request(body))).status_code == 200
    assert mjcad.version == version and mjcad.prefs.printers == [printer]
    assert Settings.load(mjcad.db) == mjcad.prefs
    mjcad.db.execute("UPDATE nodes SET mjb=x'00', topo=x'00'")
    await mjcad.set_settings(_request({"hw_collision": "detailed"}))
    assert mjcad.version == version + 1 and mjcad.built is None
    assert mjcad.db.execute("SELECT mjb, topo FROM nodes").fetchone() == (None, None)


async def main() -> None:
    async def no_autoname(_root: int) -> None:
        return None

    with patch.object(mjcad, "autoname", no_autoname):
        await test_formats_and_subsets()
        await test_unlabelled()
        await test_errors()
    test_settings_load()
    await test_settings_patch()
    print("All export tests passed!")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        mjcad.db.close()
        if _ORIG_HOME is not None:
            os.environ["HOME"] = _ORIG_HOME
        else:
            os.environ.pop("HOME", None)
        _TMP_DIR.cleanup()
