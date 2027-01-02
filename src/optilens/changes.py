"""Named differences between two sparse OptiLens models."""
from __future__ import annotations

from .model import LinearModel


def _coefficients(data):
    a = data["A"]
    return {(data["row_names"][i], data["var_names"][j]): value
            for i, j, value in zip(a["row"], a["col"], a["data"])}


def model_changes(before: LinearModel, after: LinearModel) -> list[dict]:
    """Diff by name, keeping absent endpoints (None) distinct from zero."""
    old, new = before.to_dict(), after.to_dict()
    changes = []

    def record(kind, left, right, **target):
        if left != right:
            changes.append({"kind": kind, **target, "before": left, "after": right})

    for field in ("name", "sense", "offset"):
        record(field, old[field], new[field])

    for entity, fields in (("row", ("row_lower", "row_upper")),
                           ("var", ("var_lower", "var_upper", "domains", "c"))):
        key = entity + "_names"

        def by_name(data):
            return {name: {f: data[f][i] for f in fields}
                    for i, name in enumerate(data[key])}

        left, right = by_name(old), by_name(new)
        # An insertion/deletion alone does not reorder surviving names.
        record(entity + "_order", [n for n in left if n in right],
               [n for n in right if n in left])
        for name in sorted(left.keys() | right.keys()):
            if name not in left or name not in right:
                record(entity, left.get(name), right.get(name), name=name)
            else:
                for field in fields:
                    kind = {"c": "objective_coefficient", "domains": "domain"}.get(field, field)
                    record(kind, left[name][field], right[name][field], name=name)

    a, b = _coefficients(old), _coefficients(new)
    for key in sorted(a.keys() | b.keys()):
        record("coefficient", a.get(key, 0.0), b.get(key, 0.0), row=key[0], var=key[1])
    return changes
