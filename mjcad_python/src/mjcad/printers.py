from pathlib import Path
from typing import Literal

from pydantic import BaseModel, TypeAdapter


class Printer(BaseModel):
    id: str
    brand: str
    model: str
    tech: Literal["fdm", "resin", "sls"]
    volume: tuple[float, float, float]
    nozzle: float | None
    xy: float | None
    min_wall: float
    materials: list[str]
    url: str


CATALOG = {
    p.id: p
    for p in TypeAdapter(list[Printer]).validate_json(
        (Path(__file__).parent / "printers.json").read_bytes()
    )
}
