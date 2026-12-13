"""Generator parameters as plain data: to and from JSON-ready dicts, and a schema of their fields.

Parameters are frozen dataclasses, possibly nested (a kernel tree, a list of mixture-AR components).
``to_dict`` tags each one with its class name so ``from_dict`` can rebuild it, and ``schema``
lists every class's fields and types, e.g. for a diagnostics page that builds input fields.
"""

from __future__ import annotations

import dataclasses
import re
import typing

import numpy as np


def to_dict(obj):
    if dataclasses.is_dataclass(obj):
        return {"type": type(obj).__name__, **{f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [to_dict(x) for x in obj]
    return obj.item() if isinstance(obj, np.generic) else obj


def from_dict(data, types: dict[str, type]):
    """Inverse of ``to_dict``; ``types`` maps class names to the dataclasses allowed."""
    if isinstance(data, dict):
        cls = types[data["type"]]
        hints = typing.get_type_hints(cls)
        return cls(**{f.name: _field(from_dict(data[f.name], types), hints[f.name])
                      for f in dataclasses.fields(cls) if f.name in data})
    if isinstance(data, list):
        return [from_dict(x, types) for x in data]
    return data


def _field(value, hint):
    """Lists back to tuples where the field is a tuple, nested ones included."""
    if isinstance(value, list) and typing.get_origin(hint) is tuple:
        inner = typing.get_args(hint)[0]
        return tuple(_field(v, inner) for v in value)
    return value


def schema(types: dict[str, type]) -> dict[str, dict[str, str]]:
    """{class name: {field: type}} for every parameter class, with the docstring under "__doc__"."""
    out = {}
    for name, cls in types.items():
        hints = typing.get_type_hints(cls)
        fields = {f.name: _type_name(hints[f.name]) for f in dataclasses.fields(cls)}
        doc = (cls.__doc__ or "").strip()
        doc = "" if doc.startswith(f"{cls.__name__}(") else " ".join(doc.split("\n\n")[0].split())  # skip dataclass's auto-doc
        out[name] = {"__doc__": doc, **fields}
    return out


def _type_name(hint) -> str:
    if typing.get_origin(hint) is None:
        return hint.__name__
    return re.sub(r"\b(?:\w+\.)+(\w+)", r"\1", str(hint))  # tuple[pkg.mod.Component, ...] -> tuple[Component, ...]
