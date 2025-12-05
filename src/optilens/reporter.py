from .schema import ModelInfo

def generate_console_report(model: ModelInfo) -> str:
    lines = []
    lines.append(f"Model: {model.name}")
    lines.append(f"Objective sense: {model.sense}")
    lines.append(f"Objective: {model.objective_str}")
    lines.append("")

    if model.optimal_value is not None:
        lines.append(f"Optimal objective value: {model.optimal_value:.4f}")
    else:
        lines.append("No optimal solution recorded.")

    lines.append("\nDecision variables:")
    for v in model.variables.values():
        lines.append(
            f"  {v.name}: type={v.vtype}, lb={v.lower_bound}, ub={v.upper_bound}"
        )

    lines.append("\nSolution:")
    if model.solution:
        for name, val in model.solution.items():
            lines.append(f"  {name} = {val:.4f}")
    else:
        lines.append("  (no solution stored)")

    lines.append("\nConstraints:")
    if model.constraints:
        for c in model.constraints:
            bind_str = ""
            if c.is_binding is True:
                bind_str = " [binding]"
            elif c.is_binding is False:
                bind_str = " [non-binding]"
            lines.append(f"  {c.name}: {c.expression_str}{bind_str}")
    else:
        lines.append("  (no constraints stored)")

    return "\n".join(lines)