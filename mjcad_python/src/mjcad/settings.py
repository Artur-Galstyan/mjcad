import contextlib
import json
import sqlite3
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)

from mjcad.chat import DEFAULT_GOOGLE_MODEL, MODEL_ID_RE
from mjcad.printers import CATALOG


class Settings(BaseModel):
    """User settings, one row of the `state` table per field."""

    model_config = ConfigDict(strict=True)

    hw_collision: Literal["simple", "detailed"] = "simple"
    printers: list[str] = []
    send_printers: bool = False
    provider: Literal["claude", "google"] = "claude"
    google_api_key: Annotated[str, StringConstraints(strip_whitespace=True)] = ""
    google_model: str = Field(DEFAULT_GOOGLE_MODEL, pattern=MODEL_ID_RE.pattern)

    @field_validator("printers")
    @classmethod
    def known(cls, ids: list[str]) -> list[str]:
        if any(i not in CATALOG for i in ids):
            raise ValueError("unknown printer")
        return list(dict.fromkeys(ids))

    @classmethod
    def load(cls, db: sqlite3.Connection) -> Self:
        out = cls()
        for key, value in db.execute("SELECT key, value FROM state"):
            if key not in cls.model_fields:
                continue
            # an invalid row keeps that field's default
            with contextlib.suppress(ValueError, TypeError):
                if key == "printers":
                    # a printer gone from the catalog must not lose the others
                    value = [i for i in json.loads(value) if i in CATALOG]
                elif key == "send_printers":
                    value = {"1": True, "0": False}.get(value, value)
                out = cls.model_validate(out.model_dump() | {key: value})
        return out

    def patched(self, body: Any) -> tuple[Self, set[str]]:
        """A copy with the given non-null fields, and their names."""
        if not isinstance(body, dict):
            raise TypeError("expected an object")
        patch = {
            k: v
            for k, v in body.items()
            if k in type(self).model_fields and v is not None
        }
        return self.model_validate(self.model_dump() | patch), set(patch)

    def save(self, db: sqlite3.Connection, keys: set[str]) -> None:
        for key, value in self.model_dump(include=keys).items():
            if key == "google_api_key" and not value:
                db.execute("DELETE FROM state WHERE key=?", (key,))
                continue
            if key == "printers":
                value = json.dumps(value)
            elif key == "send_printers":
                value = str(int(value))
            db.execute("INSERT OR REPLACE INTO state VALUES(?, ?)", (key, value))
