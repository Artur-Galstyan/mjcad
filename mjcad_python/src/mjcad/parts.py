import json
from typing import Any

from build123d import Align as A
from build123d import Axis, Box, Cylinder, Part, Pos, chamfer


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
