from dataclasses import dataclass, field
from typing import Dict, List, Literal

# Purpose:
# This module defines a small, serializable schema for summarizing
# optimization models. It contains lightweight dataclasses used to
# represent variable metadata, constraint metadata, the model-level
# summary (objective and sense), and the solution produced by a solver.
#
# These structures are intentionally minimal and human-readable
# (fields like `expression_str` and `objective_str` are plain strings)
# so they can be used for logging, reporting, or simple JSON
# (de)serialization across processes.

# `Sense` indicates whether the model objective is to be minimized or
# maximized. Use the literal values "min" or "max".
Sense = Literal["min", "max"]


# VariableInfo: metadata about a decision variable
# - `name`: variable identifier
# - `lower_bound` / `upper_bound`: optional numeric bounds (None = unbounded)
# - `vtype`: variable type, one of "continuous", "integer", or "binary"
@dataclass
class VariableInfo:
    name: str
    lower_bound: float | None = None
    upper_bound: float | None = None
    vtype: Literal["continuous", "integer", "binary"] = "continuous"


# ConstraintInfo: metadata about a constraint
# - `name`: constraint identifier
# - `expression_str`: human-readable expression (e.g. "x + 2y <= 5")
# - `is_binding`: optional boolean indicating if constraint is binding
@dataclass
class ConstraintInfo:
    name: str
    expression_str: str        # e.g. "x + y >= 4"
    sense: str | None = None   # "<=", ">=", "=="
    rhs: float | None = None
    slack: float | None = None
    dual: float | None = None  # if available
    is_binding: bool | None = None


# ModelInfo: top-level model summary
# - `name`: model name
# - `sense`: either "min" or "max"
# - `objective_str`: human-readable objective expression
# - `variables`: mapping from variable name to `VariableInfo`
# - `constraints`: list of `ConstraintInfo`
# - `optimal_value`: numeric optimal objective value (None if unknown)
# - `solution`: mapping from variable name to its numeric value in the solution
@dataclass
class ModelInfo:
    name: str
    sense: Sense
    objective_str: str
    variables: Dict[str, VariableInfo] = field(default_factory=dict)
    constraints: List[ConstraintInfo] = field(default_factory=list)
    optimal_value: float | None = None
    solution: Dict[str, float] = field(default_factory=dict)


# Usage example (tiny):
#
# v = VariableInfo(name="x", lower_bound=0.0, vtype="continuous")
# c = ConstraintInfo(name="c1", expression_str="x <= 10")
# m = ModelInfo(
#     name="toy",
#     sense="min",
#     objective_str="x",
#     variables={"x": v},
#     constraints=[c],
#     optimal_value=0.0,
#     solution={"x": 0.0},
# )
#
# Suggested small improvements (optional):
# - Add `__post_init__` validation (for example, ensure `vtype == "binary"`
#   implies bounds 0/1) to catch inconsistent metadata early.
# - Provide JSON (de)serialization helpers if these objects are stored
#   or transmitted (e.g., `to_dict()` / `from_dict()` methods or use
#   a library like `pydantic` for stricter schemas).
# - Add docstrings if consumers prefer attribute-level documentation
#   accessible via introspection (help() / IDE tooltips).
