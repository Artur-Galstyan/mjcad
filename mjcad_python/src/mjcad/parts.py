import inspect
import json
from math import cos, pi, sin
from typing import Any

from build123d import Align as A
from build123d import Axis, Box, Cylinder, Part, Pos, Rot, chamfer


def sq(p: float) -> list[tuple[float, float]]:
    return [(x * p / 2, y * p / 2) for x in (-1, 1) for y in (-1, 1)]


def nema(face, boss, pitch, thread, drill, depth, shaft, lengths):
    return {
        "kind": "stepper",
        "face": face,
        "boss": boss,
        "holes": sq(pitch),
        "thread": thread,
        "drill": drill,
        "depth": -depth,
        "shaft": shaft,
        "flats": (1, 0.5),
        "lengths": lengths,
        "rpm": 300,
    }


def servo(body, tab, below, above, collar, holes, drill, shaft, off, rpm):
    return {
        "kind": "servo",
        "body": body,
        "tab": tab,
        "below": below,
        "above": above,
        "collar": collar,
        "holes": holes,
        "thread": "clearance",
        "drill": drill,
        "depth": tab[1],
        "shaft": shaft,
        "flats": (0, 0),
        "off": off,
        "rpm": rpm,
    }


def dc(can, boss, pitch, thread, drill, shaft, rpm):
    return {
        "kind": "dc",
        "can": can,
        "boss": boss,
        "holes": [(-pitch / 2, 0), (pitch / 2, 0)],
        "thread": thread,
        "drill": drill,
        "depth": -3,
        "shaft": shaft,
        "flats": (1, 0.3),
        "rpm": rpm,
    }


def bldc(bell, stack, base, pattern, shaft, rpm):
    return {
        "kind": "bldc",
        "bell": bell,
        "stack": stack,
        "base": base,
        "holes": pattern,
        "thread": "M3",
        "drill": 2.5,
        "depth": base[1],
        "shaft": shaft,
        "flats": (0, 0),
        "rpm": rpm,
    }


# mm; boss = (diameter, height), shaft = (diameter, length above the face), off = shaft offset.
# Hole patterns of the 28BYJ-48, SG90/MG996R, N20 and the 130/280/370 cans are from memory of
# vendor drawings: check against the part in hand.
MOTORS: dict[str, dict[str, Any]] = {
    "NEMA8": nema(20.3, (15, 1.5), 16, "M2", 1.6, 3, (4, 10), (28, 38)),
    "NEMA11": nema(28.2, (22, 2), 23, "M2.5", 2.05, 3.5, (5, 20), (31, 41, 51)),
    "NEMA14": nema(35.3, (22, 2), 26, "M3", 2.5, 4, (5, 22), (28, 34, 42)),
    "NEMA17": nema(42.3, (22, 2), 31, "M3", 2.5, 4.5, (5, 24), (34, 40, 48)),
    "NEMA23": nema(56.4, (38.1, 1.6), 47.14, "M5", 4.2, 6, (8, 21), (56, 76, 100)),
    "28BYJ-48": {
        "kind": "geared",
        "body": (28, 19),
        "ears": (35, 7, 0.8),
        "collar": (9.2, 1.5),
        "holes": [(-17.5, 0), (17.5, 0)],
        "thread": "clearance",
        "drill": 4.2,
        "depth": -0.8,
        "shaft": (5, 8),
        "flats": (2, 1.0),
        "off": (0, 8),
        "rpm": 15,
    },
    "SG90": servo(
        (22.8, 12.2),
        (32.2, 2.5),
        15.9,
        6.8,
        (11.8, 2.2),
        [(-13.75, 0), (13.75, 0)],
        2.0,
        (4.8, 16),
        (5.5, 0),
        100,
    ),
    "MG90S": servo(
        (22.8, 12.2),
        (32.2, 2.5),
        15.9,
        6.8,
        (11.8, 2.2),
        [(-13.75, 0), (13.75, 0)],
        2.0,
        (4.8, 16),
        (5.5, 0),
        100,
    ),
    "MG996R": servo(
        (40.7, 19.7),
        (55, 2.5),
        26.9,
        12,
        (14, 3.9),
        [(x, y) for x in (-24.75, 24.75) for y in (-5, 5)],
        4.5,
        (6, 20),
        (10, 0),
        60,
    ),
    "N20": dc((12, 10, 24), (4, 1), 9, "M1.6", 1.35, (3, 10), 150),
    "130": dc((20.4, 15.4, 25.1), (5.5, 0.8), 12, "M1.6", 1.35, (2, 8), 9000),
    "280": dc((24.4, 20.1, 30.5), (7, 1), 12.4, "M2.5", 2.1, (2, 9.5), 8000),
    "370": dc((27.7, 24.4, 37.5), (9.5, 1.5), 17, "M3", 2.5, (2.3, 8), 10000),
    "2204": bldc(
        27.7, 4, (20, 4), [(-8, 0), (8, 0), (0, -9.5), (0, 9.5)], (3, 8), 10000
    ),
    "2208": bldc(27.7, 8, (20, 4), [(-8, 0), (8, 0), (0, -8), (0, 8)], (4, 8), 10000),
}


def cyl(d: float, h: float, x: float = 0, y: float = 0, z: float = 0) -> Part:
    c = Cylinder(d / 2, abs(h), align=(A.CENTER, A.CENTER, A.MIN))
    return Pos(x, y, z + min(h, 0)) * c


def box(w: float, d: float, h: float, x: float = 0, y: float = 0, z: float = 0) -> Part:
    return Pos(x, y, z + min(h, 0)) * Box(
        w, d, abs(h), align=(A.CENTER, A.CENTER, A.MIN)
    )


def motors() -> str:
    """All motors, mm: mounting face on z=0, shaft along +Z. Steppers, geared and DC motors
    have their body below the face (-Z); servos have tabs on the face (body 6-14 mm above
    and the rest below); BLDC bases sit on the face with the bell above. `holes` are the
    mount hole centres (x, y), `rpm` is a typical speed, `off` the shaft offset."""
    return "\n".join(f"{n}: {json.dumps(s)}" for n, s in MOTORS.items())


def motor(name: str, length: float | None = None) -> tuple[Part, Part]:
    """(stator, rotor) of a motor from motors(); `length` is the body length of steppers and DC motors."""
    s = MOTORS.get(name.upper())
    if not s:
        raise ValueError(f"unknown motor {name!r}; one of {', '.join(MOTORS)}")
    k, (sx, sy), (d, shaft_l) = s["kind"], s.get("off", (0, 0)), s["shaft"]
    if k == "stepper":
        f = s["face"]
        st = chamfer(
            Box(f, f, length or s["lengths"][1], align=(A.CENTER, A.CENTER, A.MAX))
            .edges()
            .filter_by(Axis.Z),
            f * 0.07,
        )
        st += cyl(*s["boss"])
    elif k == "geared":
        (bd, bh), (el, ew, et) = s["body"], s["ears"]
        st = (
            cyl(bd, -bh)
            + box(el, ew, -et)
            + cyl(ew, -et, -el / 2)
            + cyl(ew, -et, el / 2)
        )
        st += cyl(*s["collar"], sx, sy)
    elif k == "servo":
        (bl, bw), (tl, t) = s["body"], s["tab"]
        st = box(bl, bw, -s["below"]) + box(bl, bw, s["above"]) + box(tl, bw, t)
        st += cyl(*s["collar"], sx, sy, s["above"])
    elif k == "dc":
        dia, w, ln = s["can"]
        ln = length or ln
        st = Cylinder(dia / 2, ln, align=(A.CENTER, A.CENTER, A.MAX)) & box(dia, w, -ln)
        st += cyl(*s["boss"])
    else:
        bell, stack, (bd, bh) = s["bell"], s["stack"], s["base"]
        st = cyl(bd, bh) + cyl(22, stack, z=bh)
        h = stack + 2.5
        shaft_l += bh + 0.5 + h
    for x, y in s["holes"]:
        st -= cyl(s["drill"], s["depth"], x, y)
    st -= cyl(d, st.bounding_box().max.Z, sx, sy)
    rotor = cyl(d, shaft_l, sx, sy)
    n, fd = s["flats"]
    for i in range(n):
        side = 1 - 2 * i
        rotor -= box(
            2, d + 2, 0.6 * shaft_l, sx + side * (d / 2 - fd + 1), sy, 0.4 * shaft_l
        )
    if k == "bldc":
        z0 = bh + 0.5
        rotor += cyl(bell, h, z=z0) - cyl(bell - 3, stack + 1, z=z0)
    return st, rotor  # ty: ignore[invalid-explicit-return]


# Nominal dims from memory, mm: check against the part in hand.
# extrusion: (width, height, slot pitch, opening, lip, cavity, depth, bore); tnut: (screw, drill)
EXT = {
    "2020": (20, 20, 20, 6.2, 1.8, 11, 6.1, 4.2),
    "2040": (20, 40, 20, 6.2, 1.8, 11, 6.1, 4.2),
    "3030": (30, 30, 30, 8.2, 2.2, 16.5, 9, 6.8),
}
TNUT = {"2020": ("M5", 4.2), "2040": ("M5", 4.2), "3030": ("M6", 5)}
BRACKET = {
    "2020": (20, 3, 5.5),
    "2040": (20, 3, 5.5),
    "3030": (30, 4, 6.5),
}  # leg, thickness, hole
BEARINGS = {
    "LM8UU": (8, 15, 24),
    "LM10UU": (10, 19, 29),
    "LM12UU": (12, 21, 30),
}  # ID, OD, L

# cup_hinge: (opening angle deg, cup depth, arm reach along Z); butt_hinge: (length, open width,
# leaf thickness, knuckle OD, holes per leaf, hole dia). Nominal dims, check against the part in hand.
CUP = {"110": (110, 12, 20), "165": (165, 13, 24)}
BUTT = {
    "50x40": (50, 40, 1.5, 6, 3, 3.5),
    "75x50": (75, 50, 2.5, 8, 3, 4.2),
    "100x75": (100, 75, 3, 11, 4, 5),
}


def pick(table: dict, name: str) -> Any:
    if name not in table:
        raise ValueError(f"unknown {name!r}; one of {', '.join(table)}")
    return table[name]


def extrusion(name: str, length: float) -> Any:
    """T-slot extrusion "2020", "2040" or "3030": centred on x=y=0, along +Z from z=0, a slot and a bore per 20 (30) mm cell."""
    w, h, p, ow, lip, cw, depth, bore = pick(EXT, name)
    e = box(w, h, length)
    for i in range(round(w / p)):
        for s in (-1, 1):
            x, y = (i + 0.5) * p - w / 2, s * (h / 2 - lip / 2)
            e -= box(ow, lip, length, x, y) + box(
                cw, depth - lip, length, x, s * (h / 2 - (depth + lip) / 2)
            )
    for i in range(round(h / p)):
        for s in (-1, 1):
            y = (i + 0.5) * p - h / 2
            e -= box(lip, ow, length, s * (w / 2 - lip / 2), y) + box(
                depth - lip, cw, length, s * (w / 2 - (depth + lip) / 2), y
            )
    cells = [
        ((i + 0.5) * p - w / 2, (j + 0.5) * p - h / 2)
        for i in range(round(w / p))
        for j in range(round(h / p))
    ]
    for x, y in cells:
        for a in (45, -45):
            e += Pos(x, y, 0) * Rot(0, 0, a) * box(p * 2**0.5, lip, length)
    e &= box(w, h, length)
    for x, y in cells:
        e -= cyl(bore, length, x, y)
    return e


def tnut(name: str) -> Any:
    """Sliding T-nut for "2020"/"2040" (M5) or "3030" (M6): 10 long along Y; the neck ends at the extrusion face z=0, the block sits below it (-Z) in the slot, the hole is along Z."""
    _, drill = pick(TNUT, name)
    _, _, _, ow, lip, cw, depth, _ = EXT[name]
    n = box(ow - 0.4, 10, lip, z=-lip) + box(cw - 0.5, 10, lip - depth + 0.4, z=-lip)
    return n - cyl(drill, depth, z=-depth)


def bracket(name: str) -> Any:
    """L corner bracket for "2020"/"2040"/"3030": corner at the origin, one leg along +X (hole along Z), one along +Z (hole along X), centred on y=0."""
    s, t, hd = pick(BRACKET, name)
    c = (s + t) / 2
    b = box(s, s, t, s / 2, 0) + box(t, s, s, t / 2, 0)
    return b - cyl(hd, t, c) - Pos(0, 0, c) * Rot(0, 90, 0) * cyl(hd, t)


def rod(d: float, length: float) -> Any:
    """Smooth rod, along +Z from z=0."""
    return cyl(d, length)


def linear_bearing(name: str) -> Any:
    """Linear bearing "LM8UU" (8/15/24), "LM10UU" (10/19/29) or "LM12UU" (12/21/30) (ID/OD/L): a tube along +Z from z=0."""
    i, o, n = pick(BEARINGS, name)
    return cyl(o, n) - cyl(i, n)


def leadscrew(length: float) -> Any:
    """T8 lead screw (lead 8 mm, 4 starts) as a plain 8 mm rod along +Z from z=0."""
    return cyl(8, length)


def leadscrew_nut() -> Any:
    """T8 brass flange nut: flange OD 22 at z=0..3.5, body OD 10.2 down to z=-11.5, bore 8, four 3.5 holes on a 16 circle."""
    n = cyl(22, 3.5) + cyl(10.2, 15, z=-11.5) - cyl(8, 15, z=-11.5)
    for k in range(4):
        n -= cyl(3.5, 3.5, 8 * cos(k * pi / 2), 8 * sin(k * pi / 2))
    return n


def coupler(d1: float, d2: float) -> Any:
    """Shaft coupler OD 19, length 25, along +Z from z=0: bore d1 in the lower half, d2 in the upper half."""
    return cyl(19, 25) - cyl(d1, 12.5) - cyl(d2, 12.5, z=12.5)


def gt2(teeth: int, bore: float, hub: float) -> Any:
    od = teeth * 2 / pi - 0.508
    z = hub + 1
    body = cyl(od, 7, z=z)
    for i in range(teeth):
        a = 2 * pi * i / teeth
        body -= cyl(1.3, 7, od / 2 * cos(a), od / 2 * sin(a), z)
    p = body + cyl(od + 3, 1, z=hub) + cyl(od + 3, 1, z=z + 7)
    if hub:
        p += cyl(max(16, od + 3), hub)
    return p - cyl(bore, hub + 9)


def pulley(teeth: int, bore: float) -> Any:
    """GT2 pulley (pitch diameter teeth*2/pi, OD = that - 0.508): 7 wide toothed section between 1 mm flanges, hub (OD 16) below, along +Z from z=0; total height 16."""
    return gt2(teeth, bore, 7)


def idler(teeth: int, bore: float) -> Any:
    """GT2 idler (bore 3 or 5): toothed section between 1 mm flanges, no hub, along +Z from z=0; total height 9."""
    return gt2(teeth, bore, 0)


def cup_hinge(name: str = "110") -> tuple[Any, Any]:
    """Concealed 35 mm cup hinge "110" or "165" (opening angle) as (door part, cabinet part), full overlay on a 18 mm side panel. Door part: cup centre at the origin, door inner face on z=0, the door body on +Z, the cup (OD 35, 12/13 deep) in a bore of Ø35 x 12.5/13.5 and the flange (52 along Y, 1.5 thick, screws at x=-9.5, y=+-22.5) on the face. Cabinet part: arm along -Z behind the flange and a plate on the side panel's inner face at x=-6.5 with screws 32 apart along Y, 37 from the panel front edge (panel front at z=-2). Door edge at x=-22.5 (bore centre 22.5 from the hinge-side edge, edge distance 5), hinges 80-100 from the door's top and bottom, the cup axis along Z. Joint: a hinge about an axis along Y through the door's hinge-side edge at its outer face corner (x=-22.5, z=door thickness), range [0, opening angle]."""
    _, depth, arm = pick(CUP, name)
    cup = cyl(35, depth + 1.5, z=-1.5) - cyl(33.4, depth + 0.5, z=-1.5)
    flange = box(36, 52, -1.5) - cyl(33.4, -1.5)
    for y in (-22.5, 22.5):
        flange -= cyl(2.5, -1.5, -9.5, y)
    plate = box(1.5, 45, 40, -5.75, 0, -59)
    for y in (-16, 16):
        plate -= Pos(-6.5, y, -39) * Rot(0, 90, 0) * cyl(4, 1.5)
    return cup + flange, plate + box(11, 14, arm, -0.5, 0, -1.5 - arm)


def butt_hinge(name: str) -> tuple[Any, Any]:
    """Butt hinge "50x40", "75x50" or "100x75" (length x opened width) as (leaf A, leaf B), opened flat: pin axis along +Z at the origin from z=0 to the length, leaf A on -X, leaf B on +X, 5 knuckles, screw holes along Y. Joint: a hinge whose axis is the pin axis (+Z through the origin)."""
    n, w, t, d, k, hd = pick(BUTT, name)
    seg = n / 5
    leaves = []
    for s in (-1, 1):
        mine = [i for i in range(5) if i % 2 == (s > 0)]
        leaf = box(w / 2, t, n, s * w / 4)
        for i in range(5):
            leaf -= cyl(d, seg, z=i * seg)
        for i in mine:
            leaf += cyl(d, seg, z=i * seg)
        for i in range(k):
            x = s * (w + d) / 4
            leaf -= Pos(x, t / 2, (i + 0.5) * n / k) * Rot(90, 0, 0) * cyl(hd, t)
        leaves.append(leaf)
    return leaves[0], leaves[1]


def drawer_slide(length: float) -> tuple[Any, Any]:
    """Ball-bearing full-extension drawer slide, length 250 to 600 in 50 mm steps, as (cabinet member, drawer member), closed: running along +Y from y=0 (back) to the length (front), 45 tall on z=0..45, 12.7 thick on x=0..12.7 (cabinet member x=0..6.35 against the cabinet side panel at x=0, drawer member x=6.35..12.7 against the drawer box side). Each side needs 12.7 clearance: drawer box width = opening - 25.4. Travel = length (full extension): the drawer gets a `slide` joint along +Y, range [0, length], parent = carcass. One slide per side, the other mirrored."""
    if length not in range(250, 601, 50):
        raise ValueError("length: 250 to 600 in steps of 50")
    ms = []
    for x in (0, 6.35):
        m = box(6.35, length, 45, x + 3.175, length / 2)
        for i in range(int((length - 32) // 32) + 1):
            m -= Pos(x, 16 + 32 * i, 22.5) * Rot(0, 90, 0) * cyl(4, 6.35)
        ms.append(m)
    return ms[0], ms[1]


HARDWARE = {
    f.__name__: f
    for f in (
        extrusion,
        tnut,
        bracket,
        rod,
        linear_bearing,
        leadscrew,
        leadscrew_nut,
        coupler,
        pulley,
        idler,
        cup_hinge,
        butt_hinge,
        drawer_slide,
    )
}


def hardware() -> str:
    """Hardware catalogue: one line per function with its signature, orientation and valid names."""
    return "\n".join(
        f"parts.{n}{inspect.signature(f)}: {f.__doc__}" for n, f in HARDWARE.items()
    )
