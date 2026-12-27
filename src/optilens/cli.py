import argparse
import pulp
import json

from .loaders import from_pulp
from .reporter import generate_console_report
from .schema import ModelInfo

def run_example():
    """Runs a simple optimization and prints a basic console report."""
    print("Running basic optimization example...")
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

def run_executive_report():
    """Runs a production mix example and generates an LLM-powered executive summary."""
    print("Running production mix example for Executive Summary...")
    
    # 1. Define the Problem (Production Mix)
    prob = pulp.LpProblem("Production_Mix_Example", pulp.LpMaximize)
    x = pulp.LpVariable("Product_A", lowBound=0)
    y = pulp.LpVariable("Product_B", lowBound=0)

    # Maximize Profit: A gives $20, B gives $30
    prob += 20*x + 30*y, "Total_Profit"

    # Constraints (Resources)
    prob += x + 2*y <= 100, "Labor_Hours"
    prob += x + y <= 80, "Material_Units"
    prob += x <= 40, "Demand_Limit_A"

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    # 2. Extract Data to Schema
    model_info = from_pulp(prob)

    report = generate_console_report(model_info)
    print(report)
    
    # 3. Serialize for LLM
    # We use a lambda to handle the dataclasses serialization
    model_json = json.dumps(model_info, default=lambda o: o.__dict__, indent=2)

    # 4. Initialize Client (import only for the legacy LLM report).
    from .llm_client import LLMClient
    try:
        llm = LLMClient()
    except ValueError as e:
        print(f"Error: {e}")
        return

    # 5. Define Prompts for an Executive Summary
    system_prompt = (
        "You are an Operations Research consultant. "
        "Your goal is to write a concise Executive Summary for a business stakeholder based on the optimization model results provided in JSON. "
        "Focus on the optimal outcome, the key decisions made, and identifying any resources that are fully utilized (binding constraints)."
    )

    user_prompt = (
        f"Here is the optimization model results:\n```json\n{model_json}\n```\n\n"
        "Please write the report with the following structure:\n"
        "1. **Strategic Outcome**: What is the best possible result?\n"
        "2. **Operational Plan**: What are the specific production levels?\n"
        "3. **Bottleneck Analysis**: Which constraints are stopping us from doing better (binding constraints)?\n"
        "4. **Recommendations**: Briefly suggest what resources to acquire based on the bottlenecks, conduct a quantitative analysis and suggest how much of this resource should be ordered."
    )

    print("Generating report with Hugging Face API...")
    report = llm.chat(system_prompt, user_prompt)
    print("\n=== EXECUTIVE SUMMARY ===\n")
    print(report)

def main():
    parser = argparse.ArgumentParser(description="OptiLens CLI")
    parser.add_argument("--example", action="store_true", help="Run built-in example with basic console report.")
    parser.add_argument("--report", action="store_true", help="Run production example with LLM Executive Summary.")
    args = parser.parse_args()

    if args.example:
        run_example()
    elif args.report:
        run_executive_report()
    else:
        parser.print_help()

if __name__ == "__main__":
    main()