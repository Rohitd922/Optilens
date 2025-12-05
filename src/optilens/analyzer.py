from .schema import ModelInfo

def mark_binding_constraints(model: ModelInfo, tol: float = 1e-6) -> None:
    """
    For v0, we can't recompute constraint expressions symbolically,
    so we just leave this as a placeholder. Later, we plug in sympy or
    directly evaluate from the solver.
    """
    # Placeholder, will be improved.
    for c in model.constraints:
        c.is_binding = None


def mark_binding_constraints(model: ModelInfo, tol: float = 1e-6) -> None:
    """Mark constraints as binding/non-binding if slack info is available."""
    for c in model.constraints:
        if c.slack is not None:
            c.is_binding = abs(c.slack) <= tol
        else:
            c.is_binding = None

