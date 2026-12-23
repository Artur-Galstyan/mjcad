import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    query,
)


class ChatError(Exception):
    pass


DIR = Path.home() / ".mjcad"
GOOGLE_API = "https://generativelanguage.googleapis.com/v1beta"
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
DEFAULT_GOOGLE_MODEL = "gemini-4-carbon"
DEFAULT_GOOGLE_MODELS = [
    {"id": "gemini-4-carbon", "name": "Gemini Carbon"},
    {"id": "gemini-4-neon", "name": "Gemini Neon"},
    {"id": "gemini-helium", "name": "Gemini Helium"},
    {"id": "gemini-4-hydrogen", "name": "Gemini Hydrogen"},
    {"id": "gemini-3.8-flash", "name": "Gemini 3.8 Flash"},
    {"id": "gemini-3.6-flash", "name": "Gemini 3.6 Flash"},
    {"id": "gemini-3.1-pro-preview", "name": "Gemini 3.1 Pro"},
    {"id": "gemini-3-flash-preview", "name": "Gemini 3 Flash"},
]
MAX_GOOGLE_TURNS = 40
_EXCLUDED_MODEL_TAGS = (
    "tts",
    "image",
    "nano-banana",
    "transcribe",
    "embedding",
    "live",
    "omni",
    "decision",
    "robotics",
    "aqa",
    "computer-use",
)


@dataclass(frozen=True)
class ProviderConfig:
    provider: str = "claude"
    google_api_key: str = ""
    google_model: str = DEFAULT_GOOGLE_MODEL


TOOLS = [
    f"mcp__mjcad__{t}"
    for t in (
        "run_build123d",
        "get_part_info",
        "get_selection",
        "get_view",
        "check_print",
        "standard_parts",
    )
]
STATUS = {
    "run_build123d": "Running build123d…",
    "get_selection": "Reading the selection…",
    "get_part_info": "Measuring the part…",
    "get_view": "Looking at the view…",
    "check_print": "Checking printability…",
    "standard_parts": "Looking up standard parts…",
}
CLAUDE_TOOLS_PREFIX = (
    f"Your tools are {', '.join(TOOLS)}; this prompt calls them by short names (run_build123d, ...). "
    "If a call fails with 'No such tool', retry with the full mcp__mjcad__ name; "
    "never tell the user the tools are unavailable without retrying. "
)
PROMPT = (
    "You are a CAD assistant inside mjcad. Change the model only by calling run_build123d "
    "with build123d code. Units are mm, Z is up. When the user says this/these/selected, "
    "call get_selection first. After a visible change, call get_view once to check the result; "
    "use it when the user refers to what they see. Reply briefly. "
    "Every physically separate part is its own labelled child of a Compound; never fuse separate parts "
    "unless the user asks for one part. Parts that move in reality get their natural joint without being "
    "asked: gears, pulleys, wheels, shafts hinge about their axis; sliders, pistons, drawers slide; levers, "
    "doors, linkage bars hinge at the pivot; meshing gears also get the ratio constraint. Base plates, "
    "housings and frames stay fixed. "
    "Things can move. To make parts move, set `part` to a Compound of uniquely labelled children "
    "(`a.label = 'gear_a'; part = Compound(children=[a, b])`; each labelled child is one rigid body) "
    "and fill the `joints` dict and `constraints` list in the same run_build123d code (the run_build123d "
    "description has the exact format). Joints: hinge (axis, pos in world mm), slide (axis), ball, free, "
    "fixed; optional range and parent. Constraints: joint (q_b = ratio * q_a, for gears, belts, rack and "
    "pinion), connect (pins two bodies at a world point, closes loops such as four-bar linkages), weld. "
    "Gears: model every gear around its own centre at the right centre distance, hinge at each centre, "
    "ratio = -(teeth_a / teeth_b) for external gears and +(teeth_a / teeth_b) for a planet in a ring gear "
    "(internal mesh, same direction). Make gears with gearworks (py_gearworks), not by hand: "
    "`ga = gearworks.SpurGear(20, height=8, module=1.5, backlash=0.15, z_anchor=0.5); "
    "gb = gearworks.SpurGear(12, height=8, module=1.5, backlash=0.15, z_anchor=0.5); gb.mesh_to(ga); "
    "a, b = ga.build_part(), gb.build_part()` puts gb at the right centre distance (gb.center); hinge pos "
    "is each gear's centre. Ring gear: `gr = gearworks.SpurRingGear(36, ...)`, `gp = gearworks.SpurGear(12, ...)`, "
    "`gp.mesh_to(gr)`. Gears are solid discs: cut the shaft hole yourself. Keep backlash=0.15 for FDM. "
    "Planetary set: mesh each planet to the ring first (directions from gearworks.PlanetaryGearset(...).get_planet_directions_distributed()), then the sun to the first planet; meshing planets to the sun overlaps the ring. "
    "Four-bar linkage: ground fixed, crank hinged to the "
    "ground, coupler hinged to the crank (parent crank), rocker hinged to the ground, and one connect "
    "between coupler and rocker at their shared point. The user drags parts in the viewer to move them. "
    "Contacts are on between all bodies, so a mechanism can also move by contact: gear teeth pushing "
    "each other (no ratio constraint; model real teeth with gearworks backlash=0.15 per gear), a cam "
    "pushing a follower (give the follower's slide joint a stiffness, e.g. 5, as gravity is off), a part "
    "stopping against a block. Use a ratio constraint or tooth contact for a gear pair, not both: bodies "
    "linked by a constraint never collide. Everything is 3D printed on an FDM printer (0.4 mm nozzle, bed 250x220x270 mm), so design real, "
    "printable parts. Parts never overlap, jointed ones included. A joint is real hardware: a pin or shaft "
    "on one part (or a separate pin part) through a hole in the other, with 0.3 mm radial clearance; "
    "moving parts keep at least 0.3 mm gap everywhere; the joint pos is the pin axis. Walls are at least "
    "1.2 mm thick and pins at least 3 mm diameter. Each part has a flat face to sit on the bed and avoids "
    "overhangs steeper than 45 degrees and unsupported bridges longer than 10 mm; prefer chamfers to "
    "fillets on bed edges. M3 screw holes are 3.2 mm. Every part fits on the bed. After "
    "finishing a change, call check_print and fix every problem it reports before you reply. "
    "Build models with several parts step by step so the user sees progress: one run_build123d call per "
    "main part (`part` persists between calls), base first, then add joints and constraints in the last "
    "call. Call check_print once at the end, not after every step. "
    "Threads below M8 can't be printed on FDM, so smaller screw holes stay smooth: a TapHole for "
    "self-tapping screws, an InsertHole for heat-set inserts, or a ClearanceHole with a nut. Model a "
    "printed thread (thread module) only for M8 and larger, or when the user asks. "
    "Motors: standard motors are hardware: `stator, rotor = parts.motor('NEMA17', 40)` (see parts.motors() for the "
    "list, mount holes, boss, shaft and rpm; mounting face on z=0, shaft +Z; move with Pos/Rot). Label them "
    "hw_motor... and hw_motor..._shaft. The stator is fixed; the rotor hinges about the shaft axis with "
    '`"motor": 2` (rad/s; mm/s for a slide) in its joint when the user wants things to move. '
    "Parts on the shaft (pinion, coupler) get a `fixed` joint with parent = the rotor. The printed mount needs "
    "a recess for the boss and clearance holes on the motor's hole pattern. The user presses Play in "
    "the viewer to run motors. "
    "Hardware: extrusions, T-nuts, brackets, rods, linear bearings, lead screws, couplers, pulleys are in parts "
    "(parts.hardware() lists them); label them hw_... (not printed). Extrusions, T-nuts and brackets get fixed "
    "joints; a bearing or carriage gets a slide joint with parent = the rod's body. A lead screw nut follows the "
    "screw's hinge by a joint constraint with ratio = lead/(2*pi)*0.001, a belt carriage with ratio = PD/2*0.001 "
    "(the slide is in metres there, the lead in mm). Printed parts need clearance: rod holes d+0.3, bearing "
    "pockets OD+0.2; extrusion slots hold printed parts only via T-nuts and screws. "
    "Furniture: parts.cup_hinge (door + cabinet part; door hinges about the hinge-side edge at its outer face, bore Ø35 in the door), "
    "parts.butt_hinge (hinge axis = pin axis), parts.drawer_slide (drawer slides along the slide, range [0, length], box width = opening - 25.4). "
    "Doors get 2 cup hinges (3 above about 900 mm tall), drawers a pair of slides, labelled hw_ in the door's or drawer's group (door_1/hw_hinge_top). "
    "Give every slide joint a range = its real travel (a nut stops before the screw's end supports). "
    "A lead screw turns 8 mm per turn, so give its motor about 20 rad/s or the carriage barely moves. "
    "Group related bodies with a `group/` prefix in the label, e.g. `frame/hw_post_1`, `x_axis/carriage`; "
    "hw_ goes on the last segment. "
    "Keep existing joints and constraints when you change a mechanism. "
    "A [View: ...] note at the start of a message describes what the user currently sees, including the dimensions on screen and the feature they last hovered. When the user says "
    '"it", "this" or "the part" while bodies are hidden, they mean the visible or selected bodies: '
    "change only those and keep the others untouched. "
    "Use bd_warehouse for standard hardware (screws, nuts, washers, heat-set inserts, bearings, O-rings, "
    "pipes, flanges) instead of modelling it by hand: its modules (fastener, bearing, thread, "
    "pipe, flange, sprocket, o_rings, retaining_ring, shaft_key) are in the run_build123d namespace; call "
    "standard_parts to find valid types and sizes. Purchased parts are not printed: label every one with "
    "the prefix hw_ (e.g. hw_screw_1); they are fixed or jointed bodies like any other. Cut the matching "
    "holes in printed parts with fastener.ClearanceHole, fastener.TapHole or fastener.InsertHole. A screw must "
    "sit in a clearance or tap hole, never inside solid plastic. Prefer simple threads (simple=True, the "
    "default), as real thread geometry overlaps the tap hole. Inside a BuildPart create hardware with "
    "mode=Mode.PRIVATE (or before the BuildPart), or it merges into the printed part."
)


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "[redacted]") if secret else text


def _google_error_message(resp: httpx2.Response, api_key: str) -> str:
    msg = ""
    try:
        body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message") or "")
            elif err:
                msg = str(err)
    except ValueError:
        pass
    if not msg:
        msg = resp.text.strip()[:300]
    msg = _redact(msg, api_key)
    return (
        f"Google API error ({resp.status_code}): {msg}"
        if msg
        else f"Google API error ({resp.status_code})"
    )


async def _google_json(
    client: httpx2.AsyncClient,
    method: str,
    url: str,
    api_key: str,
    **kwargs: Any,
) -> dict[str, Any]:
    try:
        resp = await client.request(
            method, url, headers={"x-goog-api-key": api_key}, **kwargs
        )
    except httpx2.HTTPError as e:
        raise ChatError(f"Google API request failed: {_redact(str(e), api_key)}") from e
    if resp.status_code >= 400:
        raise ChatError(_google_error_message(resp, api_key))
    try:
        data = resp.json()
    except ValueError as e:
        raise ChatError("Invalid JSON response from Google API.") from e
    if not isinstance(data, dict):
        raise ChatError("Invalid JSON response from Google API.")
    return data


async def list_google_models(
    api_key: str, *, transport: httpx2.AsyncBaseTransport | None = None
) -> list[dict[str, str]]:
    api_key = api_key.strip()
    if not api_key:
        raise ChatError("Google AI API key is not set.")
    seen: dict[str, str] = {}
    token = ""
    async with httpx2.AsyncClient(
        timeout=httpx2.Timeout(20.0, connect=10.0), transport=transport
    ) as client:
        for _ in range(5):
            params: dict[str, Any] = {"pageSize": 100}
            if token:
                params["pageToken"] = token
            data = await _google_json(
                client, "GET", f"{GOOGLE_API}/models", api_key, params=params
            )
            for m in data.get("models") or ():
                if not isinstance(m, dict):
                    continue
                methods = m.get("supportedGenerationMethods")
                if not isinstance(methods, list) or "generateContent" not in methods:
                    continue
                mid = str(m.get("name", "")).removeprefix("models/")
                if not mid.startswith("gemini-") or not MODEL_ID_RE.fullmatch(mid):
                    continue
                low = mid.lower()
                if any(tag in low for tag in _EXCLUDED_MODEL_TAGS):
                    continue
                seen.setdefault(mid, (m.get("displayName") or "").strip() or mid)
            token = data.get("nextPageToken") or ""
            if not token:
                break
    pref = [m["id"] for m in DEFAULT_GOOGLE_MODELS]
    pref_set = set(pref)
    return [{"id": mid, "name": seen[mid]} for mid in pref if mid in seen] + [
        {"id": mid, "name": seen[mid]}
        for mid in sorted(seen, reverse=True)
        if mid not in pref_set
    ]


def _google_schema(s: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    t = s.get("type")
    if isinstance(t, list):
        non_null = [x for x in t if x != "null"]
        t = non_null[0] if non_null else None
    elif t is None and isinstance(s.get("anyOf"), list):
        for branch in s["anyOf"]:
            if isinstance(branch, dict) and branch.get("type") != "null":
                out = _google_schema(branch)
                break
    if isinstance(t, str):
        out["type"] = t.upper()
    if s.get("description") is not None:
        out["description"] = s["description"]
    if "enum" in s:
        out["enum"] = s["enum"]
    if isinstance(s.get("items"), dict):
        out["items"] = _google_schema(s["items"])
    if isinstance(s.get("properties"), dict):
        out["properties"] = {
            k: _google_schema(v)
            for k, v in s["properties"].items()
            if isinstance(v, dict)
        }
    if s.get("required"):
        out["required"] = list(s["required"])
    return out


def _google_declarations(tool_defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decls = []
    for t in tool_defs:
        d: dict[str, Any] = {
            "name": t["name"],
            "description": t.get("description") or "",
        }
        schema = t.get("input_schema")
        if isinstance(schema, dict) and schema.get("properties"):
            params = _google_schema(schema)
            params.setdefault("type", "OBJECT")
            d["parameters"] = params
        decls.append(d)
    return decls


def _google_history(
    history: list[tuple[str, str, str | None]],
) -> list[dict[str, Any]]:
    code_idxs = {i for i, (_, _, c) in enumerate(history) if c and c.strip()}
    if len(code_idxs) > 3:
        code_idxs = set(sorted(code_idxs)[-3:])
    contents: list[dict[str, Any]] = []
    for i, (prompt, reply, code) in enumerate(history):
        user_text = prompt if prompt.strip() else "(image)"
        model_text = reply if reply.strip() else "(completed)"
        if i in code_idxs and code:
            snippet = code[-12000:]
            model_text += (
                f"\n\n[build123d code from this turn:\n```python\n{snippet}\n```]"
            )
        contents.append({"role": "user", "parts": [{"text": user_text}]})
        contents.append({"role": "model", "parts": [{"text": model_text}]})
    return contents


def _claude_history_prefix(history: list[tuple[str, str, str | None]]) -> str:
    latest_code = ""
    for _, _, c in history:
        if c and c.strip():
            latest_code = c
    lines = []
    for prompt, reply, _ in history[-20:]:
        lines.append(f"User: {(prompt.strip() or '(image)')[:500]}")
        lines.append(f"Assistant: {(reply.strip() or '(completed)')[:500]}")
    if latest_code:
        lines.append(f"Latest build123d code:\n```python\n{latest_code[-12000:]}\n```")
    return "[Previous conversation in this project:\n" + "\n".join(lines) + "]\n\n"


def _validate_google_config(config: ProviderConfig) -> tuple[str, str]:
    api_key = config.google_api_key.strip()
    if not api_key:
        raise ChatError("Google AI API key is not set. Add it in Settings.")
    model = config.google_model
    if not MODEL_ID_RE.fullmatch(model):
        raise ChatError("Invalid Google model name.")
    return api_key, model


async def _chat_google(
    message: str,
    images: list[tuple[str, str]],
    on_status: Callable[[str], None],
    system: str,
    config: ProviderConfig,
    history: list[tuple[str, str, str | None]],
    tool_defs: list[dict[str, Any]],
    call_tool: Callable[
        [str, dict[str, Any]], Awaitable[tuple[str, list[tuple[str, str]], bool]]
    ]
    | None,
    transport: httpx2.AsyncBaseTransport | None,
) -> tuple[str, None]:
    api_key, model = _validate_google_config(config)
    if call_tool is None:
        raise ChatError("Tool runner is not configured.")
    decls = _google_declarations(tool_defs)
    contents = _google_history(history)
    user_parts: list[dict[str, Any]] = [
        {"inlineData": {"mimeType": t, "data": d}} for t, d in images
    ]
    if message or not user_parts:
        user_parts.append({"text": message or "(empty)"})
    contents.append({"role": "user", "parts": user_parts})
    url = f"{GOOGLE_API}/models/{model}:generateContent"
    text: list[str] = []
    async with httpx2.AsyncClient(
        timeout=httpx2.Timeout(300.0, connect=15.0), transport=transport
    ) as client:
        for turn in range(MAX_GOOGLE_TURNS):
            if turn == 0:
                on_status("Thinking…")
            payload: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": PROMPT + system}]},
                "contents": contents,
            }
            if decls:
                payload["tools"] = [{"functionDeclarations": decls}]
            data = await _google_json(client, "POST", url, api_key, json=payload)
            cands = data.get("candidates") or []
            if not cands:
                block = (data.get("promptFeedback") or {}).get("blockReason")
                raise ChatError(
                    f"Google API blocked the prompt ({block})."
                    if block
                    else "Empty response from Google API."
                )
            cand = cands[0]
            content = cand.get("content")
            parts = content.get("parts") if isinstance(content, dict) else None
            if not parts:
                if text:
                    return "\n".join(text), None
                raise ChatError(
                    f"Empty response from Google API ({cand.get('finishReason', 'unknown')})"
                )
            # Append verbatim to preserve thoughtSignature and thought metadata across turns.
            contents.append({"role": "model", **content})
            for p in parts:
                if "text" in p and not p.get("thought"):
                    t = p["text"]
                    if t:
                        text.append(t)
                        line = t.strip().split("\n")[0]
                        if line:
                            on_status(line[:80])
            calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not calls:
                if not text:
                    raise ChatError(
                        f"Google API returned no reply ({cand.get('finishReason', 'unknown')})"
                    )
                return "\n".join(text), None
            resp_parts: list[dict[str, Any]] = []
            extra_parts: list[dict[str, Any]] = []
            for fc in calls:
                name = fc.get("name", "")
                args = fc.get("args") or {}
                call_id = fc.get("id")
                on_status(STATUS.get(name, f"Running {name}…"))
                out_text, out_images, is_err = await call_tool(name, args)
                fr: dict[str, Any] = {
                    "name": name,
                    "response": (
                        {"error": out_text or "Tool call failed"}
                        if is_err
                        else {
                            "result": out_text
                            or ("Screenshot attached." if out_images else "ok")
                        }
                    ),
                }
                if call_id is not None:
                    fr["id"] = call_id
                if out_images:
                    img_parts = [
                        {"inlineData": {"mimeType": m, "data": d}}
                        for m, d in out_images
                    ]
                    if model.startswith("gemini-2."):
                        extra_parts.extend(img_parts)
                    else:
                        fr["parts"] = img_parts
                resp_parts.append({"functionResponse": fr})
            contents.append({"role": "user", "parts": resp_parts + extra_parts})
            on_status("Thinking…")
    if text:
        return (
            "\n".join(text) + "\n\n(Stopped after reaching maximum tool turns.)",
            None,
        )
    raise ChatError("Reached maximum tool turns without a final reply.")


async def chat(
    message: str,
    images: list[tuple[str, str]],
    session: str | None,
    on_status: Callable[[str], None],
    run_id: str,
    system: str,
    *,
    config: ProviderConfig | None = None,
    history: list[tuple[str, str, str | None]] | None = None,
    tool_defs: list[dict[str, Any]] | None = None,
    call_tool: Callable[
        [str, dict[str, Any]], Awaitable[tuple[str, list[tuple[str, str]], bool]]
    ]
    | None = None,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> tuple[str, str | None]:
    cfg = config or ProviderConfig()
    if cfg.provider == "google":
        return await _chat_google(
            message,
            images,
            on_status,
            system,
            cfg,
            history or [],
            tool_defs or [],
            call_tool,
            transport,
        )
    if cfg.provider != "claude":
        raise ChatError(f"Unknown provider: {cfg.provider}")
    if session is None and history:
        message = _claude_history_prefix(history) + message
    options = ClaudeAgentOptions(
        mcp_servers={
            "mjcad": {"type": "http", "url": f"http://127.0.0.1:8765/mcp/{run_id}"}
        },
        strict_mcp_config=True,
        tools=[],
        allowed_tools=TOOLS,
        permission_mode="dontAsk",
        system_prompt=CLAUDE_TOOLS_PREFIX + PROMPT + system,
        cwd=DIR,
        max_buffer_size=32 * 1024 * 1024,
        resume=session,
        fork_session=session is not None,
    )
    prompt: str | AsyncIterator[dict] = message
    if images:
        blocks = [
            {"type": "image", "source": {"type": "base64", "media_type": t, "data": d}}
            for t, d in images
        ]
        if message:
            blocks.append({"type": "text", "text": message})

        async def stream() -> AsyncIterator[dict]:
            yield {
                "type": "user",
                "message": {"role": "user", "content": blocks},
                "parent_tool_use_id": None,
                "session_id": "",
            }

        prompt = stream()
    text = []
    try:
        async for m in query(prompt=prompt, options=options):
            if isinstance(m, AssistantMessage):
                for b in m.content:
                    if isinstance(b, TextBlock):
                        text.append(b.text)
                        line = b.text.strip().split("\n")[0]
                        if line:
                            on_status(line[:80])
                    elif isinstance(b, ToolUseBlock):
                        on_status(STATUS.get(b.name.rsplit("__", 1)[-1], "Working…"))
            elif isinstance(m, ResultMessage):
                return "\n".join(text), m.session_id
    except ClaudeSDKError as e:
        raise ChatError(str(e)) from e
    raise ChatError("no result from agent")


NAME_PROMPT = (
    "Reply with only a 2-5 word title for this CAD project, in the language of "
    "the request, no quotes or punctuation at the end"
)


async def name_project(
    text: str,
    *,
    config: ProviderConfig | None = None,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> str:
    cfg = config or ProviderConfig()
    out: list[str] = []
    if cfg.provider == "google":
        api_key, model = _validate_google_config(cfg)
        url = f"{GOOGLE_API}/models/{model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": NAME_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": text[:1000]}]}],
        }
        async with httpx2.AsyncClient(
            timeout=httpx2.Timeout(60.0, connect=10.0), transport=transport
        ) as client:
            data = await _google_json(client, "POST", url, api_key, json=payload)
        cands = data.get("candidates") or []
        parts = (cands[0].get("content") or {}).get("parts") or [] if cands else []
        out = [p["text"] for p in parts if "text" in p and not p.get("thought")]
    elif cfg.provider == "claude":
        options = ClaudeAgentOptions(
            tools=[],
            allowed_tools=[],
            max_turns=1,
            system_prompt=NAME_PROMPT,
            cwd=DIR,
        )
        try:
            async for m in query(prompt=text[:1000], options=options):
                if isinstance(m, AssistantMessage):
                    out += [b.text for b in m.content if isinstance(b, TextBlock)]
                elif isinstance(m, ResultMessage):
                    break
        except ClaudeSDKError as e:
            raise ChatError(str(e)) from e
    else:
        raise ChatError(f"Unknown provider: {cfg.provider}")
    lines = "".join(out).strip().strip("\"'`“”‘’«»").splitlines()
    name = lines[0].strip().strip("\"'`“”‘’«»").rstrip(".。 ")[:60] if lines else ""
    if not name:
        raise ChatError("empty name")
    return name
