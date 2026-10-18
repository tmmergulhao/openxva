"""Host-only configuration loading using the standard library."""

import json
from os import PathLike
from typing import Any


def read_section(path: str | PathLike[str], name: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as source:
        document = json.load(source)
    if not isinstance(document, dict) or not isinstance(document.get(name), dict):
        raise TypeError(f"JSON must contain a '{name}' object")
    return document[name]


def require_keys(section: dict[str, Any], required: set[str], name: str) -> None:
    missing = required - section.keys()
    unknown = section.keys() - required
    if missing or unknown:
        raise ValueError(
            f"Invalid {name} keys: missing {sorted(missing)}, unknown {sorted(unknown)}"
        )
