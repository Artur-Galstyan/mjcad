import asyncio
import base64
import json
import os
import stat
import sys
import tempfile
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import patch

import httpx2
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock
from starlette.requests import Request

_ORIG_HOME = os.environ.get("HOME")
_TMP_DIR = tempfile.TemporaryDirectory()
os.environ["HOME"] = _TMP_DIR.name

import mjcad

chat_mod: Any = sys.modules["mjcad.chat"]
assert str(chat_mod.DIR).startswith(_TMP_DIR.name)

FAKE_PNG = base64.b64encode(b"\x89PNG\r\n\x1a\nfakepng").decode()
SAMPLE_TOOLS = [
    {
        "name": "get_view",
        "description": "Return a PNG screenshot.",
        "input_schema": {"type": "object", "properties": {}, "title": "get_viewArgs"},
    },
    {
        "name": "run_build123d",
        "description": "Run build123d code.",
        "input_schema": {
            "type": "object",
            "title": "run_build123dArgs",
            "properties": {
                "code": {"type": "string", "title": "Code", "description": "Python"},
                "tags": {
                    "type": "array",
                    "default": [],
                    "items": {"type": "string", "enum": ["a", "b"]},
                },
            },
            "required": ["code"],
        },
    },
]


def _make_request(
    method: str,
    path: str,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> Request:
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [
            (k.lower().encode(), v.encode()) for k, v in (headers or {}).items()
        ],
        "query_string": b"",
    }
    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(scope, receive)


async def _run_google_tool_loop_case(model: str, expect_nested_parts: bool) -> None:
    seen_requests: list[tuple[httpx2.Request, dict[str, Any]]] = []
    turn = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal turn
        payload = json.loads(req.content)
        seen_requests.append((req, payload))
        turn += 1
        if turn == 1:
            return httpx2.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"thought": True, "text": "internal thinking"},
                                    {
                                        "functionCall": {
                                            "id": "call-1",
                                            "name": "run_build123d",
                                            "args": {"code": "part = Box(20, 20, 20)"},
                                        },
                                        "thoughtSignature": "sig-build-1",
                                    },
                                ],
                            }
                        }
                    ]
                },
            )
        if turn == 2:
            return httpx2.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"text": "Checking view now."},
                                    {
                                        "functionCall": {
                                            "name": "get_view",
                                            "args": {},
                                        },
                                        "thoughtSignature": "sig-view-2",
                                    },
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx2.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"thought": True, "text": "looks good internally"},
                                {"text": "Made a 20 mm cube."},
                            ],
                        }
                    }
                ]
            },
        )

    statuses: list[str] = []

    async def call_tool(
        name: str, args: dict[str, Any]
    ) -> tuple[str, list[tuple[str, str]], bool]:
        if name == "run_build123d":
            assert args == {"code": "part = Box(20, 20, 20)"}
            return "bbox 20x20x20", [], False
        if name == "get_view":
            return "", [("image/png", FAKE_PNG)], False
        return f"Unknown tool: {name}", [], True

    cfg = chat_mod.ProviderConfig(
        provider="google", google_api_key="AIza-test-secret", google_model=model
    )
    reply, sess = await chat_mod.chat(
        "Make a 20 mm cube",
        [],
        "ignored-claude-session",
        statuses.append,
        "run-1",
        "\n\nExtra system note.",
        config=cfg,
        tool_defs=SAMPLE_TOOLS,
        call_tool=call_tool,
        transport=httpx2.MockTransport(handler),
    )
    assert sess is None
    assert reply == "Checking view now.\nMade a 20 mm cube."
    assert "internal thinking" not in reply
    assert "looks good internally" not in reply
    assert statuses[0] == "Thinking…"
    assert "Running build123d…" in statuses
    assert "Looking at the view…" in statuses
    assert "Checking view now." in statuses
    assert len(seen_requests) == 3

    req0, p0 = seen_requests[0]
    assert req0.headers["x-goog-api-key"] == "AIza-test-secret"
    assert "AIza-test-secret" not in str(req0.url)
    assert req0.url.path.endswith(f"/models/{model}:generateContent")
    sys_text = p0["systemInstruction"]["parts"][0]["text"]
    assert "mcp__mjcad__" not in sys_text
    assert "Extra system note." in sys_text

    decls = p0["tools"][0]["functionDeclarations"]
    by_name = {d["name"]: d for d in decls}
    assert "parameters" not in by_name["get_view"]
    rb_params = by_name["run_build123d"]["parameters"]
    assert rb_params["type"] == "OBJECT"
    assert "title" not in rb_params
    assert rb_params["properties"]["code"]["type"] == "STRING"
    assert "title" not in rb_params["properties"]["code"]
    assert rb_params["properties"]["tags"]["type"] == "ARRAY"
    assert "default" not in rb_params["properties"]["tags"]
    assert rb_params["properties"]["tags"]["items"] == {
        "type": "STRING",
        "enum": ["a", "b"],
    }

    _, p1 = seen_requests[1]
    assert p1["contents"][1]["parts"][1]["thoughtSignature"] == "sig-build-1"
    assert p1["contents"][1]["parts"][0] == {
        "thought": True,
        "text": "internal thinking",
    }
    fr1 = p1["contents"][2]["parts"][0]["functionResponse"]
    assert fr1["id"] == "call-1"
    assert fr1["name"] == "run_build123d"
    assert fr1["response"] == {"result": "bbox 20x20x20"}

    _, p2 = seen_requests[2]
    assert p2["contents"][3]["parts"][1]["thoughtSignature"] == "sig-view-2"
    view_user_parts = p2["contents"][4]["parts"]
    fr2 = view_user_parts[0]["functionResponse"]
    assert fr2["name"] == "get_view"
    assert fr2["response"] == {"result": "Screenshot attached."}
    expected_img = {"inlineData": {"mimeType": "image/png", "data": FAKE_PNG}}
    if expect_nested_parts:
        assert fr2["parts"] == [expected_img]
        assert len(view_user_parts) == 1
    else:
        assert "parts" not in fr2
        assert view_user_parts[1] == expected_img


async def test_google_tool_loop() -> None:
    await _run_google_tool_loop_case("gemini-4-carbon", True)
    await _run_google_tool_loop_case("gemini-2.5-flash-lite", False)
    real_decls = chat_mod._google_declarations(await mjcad.mcp_tool_defs())
    names = {d["name"] for d in real_decls}
    assert {"run_build123d", "get_view", "get_part_info", "check_print"} <= names
    for d in real_decls:
        if d["name"] in ("get_view", "get_part_info", "check_print", "get_selection"):
            assert "parameters" not in d
        else:
            assert d["parameters"]["type"] == "OBJECT"


async def test_google_errors_and_tool_recovery() -> None:
    secret = "AIza-super-secret-999"

    async def dummy_tool(
        _n: str, _a: dict[str, Any]
    ) -> tuple[str, list[tuple[str, str]], bool]:
        return "ok", [], False

    # Missing API key
    try:
        await chat_mod.chat(
            "hi",
            [],
            None,
            lambda _: None,
            "r",
            "",
            config=chat_mod.ProviderConfig(provider="google", google_api_key=""),
            call_tool=dummy_tool,
        )
        raise AssertionError("expected ChatError for missing key")
    except chat_mod.ChatError as e:
        assert "not set" in str(e)

    # 429 and 401 never leak key even if echoed in body
    for code, msg in (
        (429, f"Quota exceeded for key {secret}"),
        (401, f"API key not valid: {secret}"),
    ):
        transport = httpx2.MockTransport(
            lambda _req, c=code, m=msg: httpx2.Response(
                c, json={"error": {"code": c, "message": m}}
            )
        )
        try:
            await chat_mod.chat(
                "hi",
                [],
                None,
                lambda _: None,
                "r",
                "",
                config=chat_mod.ProviderConfig(
                    provider="google", google_api_key=secret
                ),
                call_tool=dummy_tool,
                transport=transport,
            )
            raise AssertionError(f"expected ChatError for {code}")
        except chat_mod.ChatError as e:
            err = str(e)
            assert secret not in err
            assert str(code) in err
            assert ("Quota exceeded" in err) or ("API key not valid" in err)

    # Thought-only / empty-text response with MAX_TOKENS raises ChatError
    thought_only = httpx2.MockTransport(
        lambda _req: httpx2.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS",
                        "content": {
                            "role": "model",
                            "parts": [
                                {"thought": True, "text": "still thinking..."},
                                {"text": ""},
                            ],
                        },
                    }
                ]
            },
        )
    )
    try:
        await chat_mod.chat(
            "hi",
            [],
            None,
            lambda _: None,
            "r",
            "",
            config=chat_mod.ProviderConfig(provider="google", google_api_key=secret),
            call_tool=dummy_tool,
            transport=thought_only,
        )
        raise AssertionError("expected ChatError for thought-only MAX_TOKENS response")
    except chat_mod.ChatError as e:
        assert "MAX_TOKENS" in str(e)

    # Unknown tool error via real call_mcp_tool allows model recovery
    turn = 0
    seen_payloads: list[dict[str, Any]] = []

    def recover_handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal turn
        seen_payloads.append(json.loads(req.content))
        turn += 1
        if turn == 1:
            return httpx2.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "no_such_tool",
                                            "args": {},
                                        }
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx2.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Recovered after unknown tool."}],
                        }
                    }
                ]
            },
        )

    reply, sess = await chat_mod.chat(
        "test recovery",
        [],
        None,
        lambda _: None,
        "run-missing",
        "",
        config=chat_mod.ProviderConfig(provider="google", google_api_key=secret),
        call_tool=lambda n, a: mjcad.call_mcp_tool("run-missing", n, a),
        transport=httpx2.MockTransport(recover_handler),
    )
    assert sess is None
    assert reply == "Recovered after unknown tool."
    err_fr = seen_payloads[1]["contents"][2]["parts"][0]["functionResponse"]
    assert err_fr["name"] == "no_such_tool"
    assert "error" in err_fr["response"]
    assert "no_such_tool" in err_fr["response"]["error"]


async def test_name_project_google() -> None:
    def handler(req: httpx2.Request) -> httpx2.Response:
        assert req.headers["x-goog-api-key"] == "AIza-name-key"
        body = json.loads(req.content)
        assert body["systemInstruction"]["parts"][0]["text"] == chat_mod.NAME_PROMPT
        assert "tools" not in body
        return httpx2.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"thought": True, "text": "thinking about title"},
                                {"text": '  "Planetary Gear Box." \nExtra line'},
                            ],
                        }
                    }
                ]
            },
        )

    title = await chat_mod.name_project(
        "Make a 3:1 planetary gear box",
        config=chat_mod.ProviderConfig(
            provider="google",
            google_api_key="AIza-name-key",
            google_model="gemini-4-neon",
        ),
        transport=httpx2.MockTransport(handler),
    )
    assert title == "Planetary Gear Box"


async def test_list_google_models() -> None:
    pages = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal pages
        assert req.headers["x-goog-api-key"] == "AIza-list-key"
        pages += 1
        token = req.url.params.get("pageToken")
        if not token:
            return httpx2.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-3-flash-preview",
                            "displayName": "Gemini 3 Flash",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-2.5-pro-tts",
                            "displayName": "TTS Model",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-3-image-gen",
                            "displayName": "Image Model",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-embedding-001",
                            "displayName": "Embed",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-2.5-live",
                            "displayName": "Live",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-2.5-flash",
                            "displayName": "Gemini 2.5 Flash",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-no-gen",
                            "displayName": "No Gen",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                        {
                            "name": "models/text-bison-001",
                            "displayName": "Bison",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                    ],
                    "nextPageToken": "page-2",
                },
            )
        assert token == "page-2"
        return httpx2.Response(
            200,
            json={
                "models": [
                    {
                        "name": "models/gemini-4-carbon",
                        "displayName": "Gemini 4 Carbon",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/gemini-2.5-pro",
                        "displayName": "",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/gemini-4-carbon",
                        "displayName": "Duplicate Should Ignore",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/gemini-3-nano-banana",
                        "displayName": "Filtered",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                ]
            },
        )

    models = await chat_mod.list_google_models(
        "AIza-list-key", transport=httpx2.MockTransport(handler)
    )
    assert pages == 2
    assert [m["id"] for m in models] == [
        "gemini-4-carbon",
        "gemini-3-flash-preview",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
    ]
    assert models[0]["name"] == "Gemini 4 Carbon"
    assert models[2]["name"] == "gemini-2.5-pro"


async def test_settings_and_google_models_routes() -> None:
    saved_env = {
        k: os.environ.pop(k, None) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    }
    try:
        # Initial GET /settings
        r = await mjcad.get_settings(_make_request("GET", "/settings"))
        data = json.loads(r.body)
        assert data["provider"] == "claude"
        assert data["google_model"] == chat_mod.DEFAULT_GOOGLE_MODEL
        assert data["has_google_api_key"] is False
        assert data["google_api_key_source"] == "none"
        assert "google_api_key" not in data

        # Reject invalid provider and path-traversal model
        bad_prov = await mjcad.set_settings(
            _make_request(
                "POST", "/settings", json.dumps({"provider": "openai"}).encode()
            )
        )
        assert bad_prov.status_code == 400

        bad_model = await mjcad.set_settings(
            _make_request(
                "POST", "/settings", json.dumps({"google_model": "../foo"}).encode()
            )
        )
        assert bad_model.status_code == 400

        # Env key fallback when settings key empty
        os.environ["GEMINI_API_KEY"] = "AIza-from-env"
        r = await mjcad.get_settings(_make_request("GET", "/settings"))
        data = json.loads(r.body)
        assert data["has_google_api_key"] is True
        assert data["google_api_key_source"] == "env"
        assert "AIza-from-env" not in r.body.decode()
        del os.environ["GEMINI_API_KEY"]

        # GET /google/models with no key returns defaults
        r = await mjcad.get_google_models(_make_request("GET", "/google/models"))
        gm = json.loads(r.body)
        assert gm["live"] is False
        assert gm["models"] == chat_mod.DEFAULT_GOOGLE_MODELS
        assert gm["error"]

        # Save valid settings + API key
        secret = "AIza-persisted-secret"
        ok = await mjcad.set_settings(
            _make_request(
                "POST",
                "/settings",
                json.dumps(
                    {
                        "provider": "google",
                        "google_api_key": secret,
                        "google_model": "gemini-4-neon",
                    }
                ).encode(),
            )
        )
        assert ok.status_code == 200
        mode = stat.S_IMODE((chat_mod.DIR / "mjcad.db").stat().st_mode)
        assert mode == 0o600

        # GET /settings never leaks secret
        r = await mjcad.get_settings(_make_request("GET", "/settings"))
        raw = r.body.decode()
        assert secret not in raw
        data = json.loads(raw)
        assert data["provider"] == "google"
        assert data["google_model"] == "gemini-4-neon"
        assert data["has_google_api_key"] is True
        assert data["google_api_key_source"] == "settings"
        assert "google_api_key" not in data

        # Updating model alone preserves stored API key
        ok = await mjcad.set_settings(
            _make_request(
                "POST",
                "/settings",
                json.dumps({"google_model": "gemini-3.8-flash"}).encode(),
            )
        )
        assert ok.status_code == 200
        assert mjcad.effective_google_key() == (secret, "settings")

        # GET /google/models live + error fallback + forbidden origin
        async def fake_live(
            api_key: str, *, transport: httpx2.AsyncBaseTransport | None = None
        ) -> list[dict[str, str]]:
            assert api_key == secret
            return [{"id": "gemini-4-carbon", "name": "Gemini Carbon"}]

        with patch.object(mjcad, "list_google_models", fake_live):
            r = await mjcad.get_google_models(_make_request("GET", "/google/models"))
        gm = json.loads(r.body)
        assert gm == {
            "models": [{"id": "gemini-4-carbon", "name": "Gemini Carbon"}],
            "live": True,
            "error": None,
        }

        async def fake_fail(
            _api_key: str, *, transport: httpx2.AsyncBaseTransport | None = None
        ) -> list[dict[str, str]]:
            raise chat_mod.ChatError("bad key")

        with patch.object(mjcad, "list_google_models", fake_fail):
            r = await mjcad.get_google_models(_make_request("GET", "/google/models"))
        gm = json.loads(r.body)
        assert gm["live"] is False
        assert gm["models"] == chat_mod.DEFAULT_GOOGLE_MODELS
        assert gm["error"] == "bad key"

        forb = await mjcad.get_google_models(
            _make_request(
                "GET", "/google/models", headers={"origin": "https://evil.test"}
            )
        )
        assert forb.status_code == 403

        # Clearing key removes it from settings and DB
        ok = await mjcad.set_settings(
            _make_request(
                "POST", "/settings", json.dumps({"google_api_key": ""}).encode()
            )
        )
        assert ok.status_code == 200
        assert mjcad.effective_google_key() == ("", "none")
        assert (
            mjcad.db.execute(
                "SELECT value FROM state WHERE key='google_api_key'"
            ).fetchone()
            is None
        )
    finally:
        for k, v in saved_env.items():
            if v is not None:
                os.environ[k] = v
            else:
                os.environ.pop(k, None)


async def test_history_handoff() -> None:
    # Insert 5 nodes under root 0, 4 of which have code (last one > 12000 chars)
    long_code = "x = 1\n" + ("a" * 13000) + "\nTAIL_MARKER"
    parent = 0
    node_ids: list[int] = []
    entries = [
        ("prompt 1", "reply 1", "CODE_1"),
        ("prompt 2", "reply 2", "CODE_2"),
        ("prompt 3", "reply 3", None),
        ("", "", "CODE_4"),
        ("prompt 5", "reply 5", long_code),
    ]
    for p, r, c in entries:
        cur = mjcad.db.execute(
            "INSERT INTO nodes(parent, prompt, reply, session, brep, mech, code) VALUES(?,?,?,?,?,?,?)",
            (parent, p, r, None, b"", "{}", c),
        )
        assert cur.lastrowid
        parent = cur.lastrowid
        node_ids.append(parent)
    mjcad.db.commit()

    hist = mjcad.ancestor_history(node_ids[-1])
    assert hist == entries
    assert mjcad.ancestor_history(0) == []

    # 1. Google receives alternating turns with ONLY the last 3 non-empty codes
    captured: list[dict[str, Any]] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        captured.append(json.loads(req.content))
        return httpx2.Response(
            200,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "ok"}]}}
                ]
            },
        )

    await chat_mod.chat(
        "now add fillet",
        [],
        None,
        lambda _: None,
        "r-hist",
        "",
        config=chat_mod.ProviderConfig(provider="google", google_api_key="AIza-h"),
        history=hist,
        call_tool=lambda _n, _a: asyncio.sleep(0, result=("ok", [], False)),
        transport=httpx2.MockTransport(handler),
    )
    contents = captured[0]["contents"]
    assert len(contents) == 5 * 2 + 1
    assert [c["role"] for c in contents] == ["user", "model"] * 5 + ["user"]
    # Turn 1 (index 0) code dropped because 4 turns had code and only last 3 kept
    assert "CODE_1" not in contents[1]["parts"][0]["text"]
    assert "CODE_2" in contents[3]["parts"][0]["text"]
    assert "build123d code" not in contents[5]["parts"][0]["text"]
    # Empty prompt/reply fallbacks on turn 4 (indices 6, 7)
    assert contents[6]["parts"][0]["text"] == "(image)"
    assert contents[7]["parts"][0]["text"].startswith("(completed)")
    assert "CODE_4" in contents[7]["parts"][0]["text"]
    # Turn 5 (index 9) code truncated to last 12000 chars
    t5_text = contents[9]["parts"][0]["text"]
    assert "TAIL_MARKER" in t5_text
    assert "x = 1" not in t5_text

    # 2. Claude with session=None gets prior history prefix; with session!=None stays unchanged
    claude_calls: list[tuple[Any, Any]] = []
    orig_query = chat_mod.query

    async def fake_query(*, prompt: Any, options: Any) -> AsyncIterator[Any]:
        claude_calls.append((prompt, options))
        yield AssistantMessage(content=[TextBlock(text="claude reply")], model="claude")
        yield ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id="sess-new",
        )

    chat_mod.query = fake_query
    try:
        reply, sid = await chat_mod.chat(
            "add chamfer",
            [],
            None,
            lambda _: None,
            "r-c1",
            "",
            config=chat_mod.ProviderConfig(provider="claude"),
            history=hist,
        )
        assert reply == "claude reply"
        assert sid == "sess-new"
        prompt1, opts1 = claude_calls[0]
        assert isinstance(prompt1, str)
        assert prompt1.startswith("[Previous conversation in this project:\n")
        assert "TAIL_MARKER" in prompt1
        assert prompt1.endswith("add chamfer")
        assert "mcp__mjcad__" in opts1.system_prompt

        reply2, sid2 = await chat_mod.chat(
            "add chamfer",
            [],
            "sess-existing",
            lambda _: None,
            "r-c2",
            "",
            config=chat_mod.ProviderConfig(provider="claude"),
            history=hist,
        )
        assert reply2 == "claude reply"
        assert sid2 == "sess-new"
        prompt2, _ = claude_calls[1]
        assert prompt2 == "add chamfer"
    finally:
        chat_mod.query = orig_query


async def main() -> None:
    await test_google_tool_loop()
    await test_google_errors_and_tool_recovery()
    await test_name_project_google()
    await test_list_google_models()
    await test_settings_and_google_models_routes()
    await test_history_handoff()
    print("All provider tests passed!")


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
