import argparse
import pulp

from .loaders import from_pulp
from .reporter import generate_console_report

def run_example():
    # Simple diet-style example
    prob = pulp.LpProblem("simple_example", pulp.LpMinimize)
    x = pulp.LpVariable("x", lowBound=0)
    y = pulp.LpVariable("y", lowBound=0)

    prob += x + 2*y, "Objective"
    prob += x + y >= 4, "c1"
    prob += x <= 3, "c2"

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    model_info = from_pulp(prob)
    report = generate_console_report(model_info)
    print(report)

def main():
    parser = argparse.ArgumentParser(description="OptiLens CLI")
    parser.add_argument("--example", action="store_true", help="Run built-in example.")
    args = parser.parse_args()

    if args.example:
        run_example()
    else:
        print("No command specified. Use --example to run the demo.")

if __name__ == "__main__":
    main()
