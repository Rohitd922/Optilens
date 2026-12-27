"""Solver-independent sparse linear and mixed-integer mathematical models."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping
import json
import math
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix


def _vector(value, size, label, *, finite=False):
    a = np.array(value, dtype=float, copy=True)
    if a.shape != (size,) or np.isnan(a).any() or (finite and not np.isfinite(a).all()):
        raise ValueError(f"{label} must be a valid vector of length {size}")
    a.setflags(write=False)
    return a


def _names(values, size, label):
    v = tuple(values)
    if len(v) != size or len(set(v)) != size or any(not isinstance(s, str) or not s for s in v):
        raise ValueError(f"{label} must contain {size} unique nonempty strings")
    return v


def _bound_list(values):
    return [float(v) if np.isfinite(v) else None for v in values]


def _read_bounds(values, lower):
    return [(-np.inf if lower else np.inf) if v is None else v for v in values]


@dataclass(frozen=True)
class LinearModel:
    """c^T x + offset; row_lower <= A x <= row_upper; variable bounds and domains.

    Rows support equality, one-sided and ranged inequalities. Infinite endpoints
    denote absent bounds. Binary variables have intrinsic domain {0, 1}.
    """
    name: str
    A: csr_matrix
    c: np.ndarray
    row_lower: np.ndarray
    row_upper: np.ndarray
    var_lower: np.ndarray
    var_upper: np.ndarray
    var_names: tuple[str, ...]
    row_names: tuple[str, ...]
    domains: tuple[str, ...]
    sense: str = "min"
    offset: float = 0.0

    def __post_init__(self):
        A = csr_matrix(self.A, dtype=float, copy=True)
        A.sum_duplicates()
        A.eliminate_zeros()
        A.sort_indices()
        m, n = A.shape
        if n == 0 or not np.isfinite(A.data).all():
            raise ValueError("A must have at least one column and finite coefficients")
        if self.sense not in ("min", "max") or not math.isfinite(self.offset):
            raise ValueError("sense must be min/max, offset finite")
        for k, size in (("c", n), ("row_lower", m), ("row_upper", m),
                        ("var_lower", n), ("var_upper", n)):
            object.__setattr__(self, k, _vector(getattr(self, k), size, k, finite=k == "c"))
        for lo, hi in ((self.row_lower, self.row_upper), (self.var_lower, self.var_upper)):
            if np.any(lo > hi) or np.isposinf(lo).any() or np.isneginf(hi).any():
                raise ValueError("bounds must be ordered and cannot exclude all finite values")
        object.__setattr__(self, "var_names", _names(self.var_names, n, "var_names"))
        object.__setattr__(self, "row_names", _names(self.row_names, m, "row_names"))
        domains = tuple(self.domains)
        if len(domains) != n or any(d not in ("C", "I", "B") for d in domains):
            raise ValueError("domains must be C (continuous), I (integer), B (binary)")
        b = np.array([d == "B" for d in domains])
        if np.any(self.var_lower[b] < 0) or np.any(self.var_upper[b] > 1):
            raise ValueError("binary bounds must lie within [0, 1]")
        object.__setattr__(self, "domains", domains)
        for part in (A.data, A.indices, A.indptr):
            part.setflags(write=False)
        object.__setattr__(self, "A", A)

    @property
    def is_mip(self):
        return any(d != "C" for d in self.domains)

    @property
    def shape(self):
        return self.A.shape

    @property
    def direction(self):
        return 1 if self.sense == "min" else -1

    def objective(self, x):
        return float(self.c @ np.asarray(x) + self.offset)

    def with_objective(self, c, *, sense=None, offset=None):
        return replace(self, c=c, sense=self.sense if sense is None else sense,
                       offset=self.offset if offset is None else offset)

    def with_row_bounds(self, name, *, lower=None, upper=None):
        i = self.row_names.index(name)
        lo, hi = self.row_lower.copy(), self.row_upper.copy()
        if lower is not None:
            lo[i] = lower
        if upper is not None:
            hi[i] = upper
        return replace(self, row_lower=lo, row_upper=hi)

    def with_var_bounds(self, name, *, lower=None, upper=None):
        j = self.var_names.index(name)
        lo, hi = self.var_lower.copy(), self.var_upper.copy()
        if lower is not None:
            lo[j] = lower
        if upper is not None:
            hi[j] = upper
        return replace(self, var_lower=lo, var_upper=hi)

    def relaxed(self):
        return replace(self, domains=("C",) * self.shape[1])

    def to_dict(self):
        coo = self.A.tocoo()
        return {"schema_version": 1, "name": self.name, "sense": self.sense,
                "offset": self.offset, "var_names": list(self.var_names),
                "row_names": list(self.row_names), "domains": list(self.domains),
                "c": self.c.tolist(), "var_lower": _bound_list(self.var_lower),
                "var_upper": _bound_list(self.var_upper),
                "row_lower": _bound_list(self.row_lower), "row_upper": _bound_list(self.row_upper),
                "A": {"shape": list(self.shape), "row": coo.row.tolist(),
                      "col": coo.col.tolist(), "data": coo.data.tolist()}}

    @classmethod
    def from_dict(cls, d):
        if d.get("schema_version") != 1:
            raise ValueError("unsupported model schema version")
        a = d["A"]
        A = coo_matrix((a["data"], (a["row"], a["col"])), shape=tuple(a["shape"]))
        return cls(d["name"], A, d["c"], _read_bounds(d["row_lower"], True),
                   _read_bounds(d["row_upper"], False), _read_bounds(d["var_lower"], True),
                   _read_bounds(d["var_upper"], False), d["var_names"], d["row_names"],
                   d["domains"], d["sense"], d["offset"])

    def to_json(self):
        return json.dumps(self.to_dict(), allow_nan=False, indent=2)

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(json.loads(text))


class ModelBuilder:
    """Build sparse models from named variables and coefficient mappings."""
    def __init__(self, name, sense="min", offset=0.0):
        self.name, self.sense, self.offset = name, sense, offset
        self.variables = {}
        self.rows = {}

    def var(self, name, cost=0.0, lower=0.0, upper=np.inf, domain="C"):
        if name in self.variables:
            raise ValueError(f"duplicate variable {name!r}")
        if domain == "B" and np.isposinf(upper):
            upper = 1.0
        self.variables[name] = (cost, lower, upper, domain)
        return name

    def row(self, name, coefficients: Mapping[str, float], lower=-np.inf, upper=np.inf):
        if name in self.rows:
            raise ValueError(f"duplicate row {name!r}")
        unknown = set(coefficients) - self.variables.keys()
        if unknown:
            raise ValueError(f"unknown variables: {sorted(unknown)}")
        self.rows[name] = (dict(coefficients), lower, upper)
        return name

    def build(self):
        cols = {v: j for j, v in enumerate(self.variables)}
        ri, ci, data = [], [], []
        for i, (coefficients, _, _) in enumerate(self.rows.values()):
            for name, coefficient in coefficients.items():
                ri.append(i)
                ci.append(cols[name])
                data.append(coefficient)
        A = coo_matrix((data, (ri, ci)), shape=(len(self.rows), len(cols)), dtype=float)
        vars_ = list(self.variables.values())
        rows_ = list(self.rows.values())
        return LinearModel(self.name, A, [v[0] for v in vars_], [r[1] for r in rows_],
                           [r[2] for r in rows_], [v[1] for v in vars_], [v[2] for v in vars_],
                           tuple(cols), tuple(self.rows), tuple(v[3] for v in vars_),
                           self.sense, self.offset)
