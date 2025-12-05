from .schema import ModelInfo, VariableInfo, ConstraintInfo
import pulp

def from_pulp(problem: pulp.LpProblem) -> ModelInfo:
    sense = "min" if problem.sense == pulp.LpMinimize else "max"

    model = ModelInfo(
        name=problem.name,
        sense=sense,
        objective_str=str(problem.objective)
    )

    # Variables
    for v in problem.variables():
        vtype = "continuous"
        if v.cat == "Integer":
            vtype = "integer"
        elif v.cat == "Binary":
            vtype = "binary"

        model.variables[v.name] = VariableInfo(
            name=v.name,
            lower_bound=v.lowBound,
            upper_bound=v.upBound,
            vtype=vtype,
        )

    # Constraints – 🔧 FIX IS HERE
    for cname, c in problem.constraints.items():
        model.constraints.append(
            ConstraintInfo(
                name=cname,
                # was: expression_str=str(c.constraint)
                expression_str=str(c)   # e.g. "x + y >= 4"
            )
        )

    # Solution
    if problem.status == pulp.LpStatusOptimal:
        model.optimal_value = pulp.value(problem.objective)
        for v in problem.variables():
            model.solution[v.name] = v.varValue

    return model
