import ast
import re

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel
from typing_extensions import TypedDict

verbose = 0


# --- State ---


class AgentState(TypedDict):
    request: str
    plans: list[dict]  # raw plans loaded from plans.yaml
    codes: list[dict]  # raw code blocks loaded from codes.json
    plan: list[str]
    indices: list[int]
    final_code: str


# --- Structured outputs ---


class PlanChoice(BaseModel):
    ranked_existing: list[
        int
    ]  # indices of existing plans, ranked by relevance


class CodeIndices(BaseModel):
    indices: list[int]


# --- LLM ---

llm = ChatOpenAI(model="gpt-4o", temperature=0)


# --- Nodes ---


def plan_selector(state: AgentState) -> dict:
    plans_list = [
        (
            docstring,
            [
                desc + (f" [{', '.join(meta)}]" if meta else "")
                for step in steps
                for desc, meta in step.items()
            ],
        )
        for plan in state["plans"]
        for docstring, steps in plan.items()
    ]
    plans_text = "\n".join(
        f"[{i}] {doc}\n" + "\n".join(f"  - {s}" for s in steps)
        for i, (doc, steps) in enumerate(plans_list)
    )
    prompt = f"""The user wants to: {state['request']}

Available plans:
{plans_text}

Plans describe problem-solving patterns, not exact implementations.
Unless specified, details are handled later.

Rank existing plans by index, best fit first."""
    if verbose >= 2:
        print("\n=== plan_selector input ===\n", prompt)
    result = llm.with_structured_output(PlanChoice).invoke(prompt)
    if verbose >= 1:
        print("\n=== plan_selector ranked ===\n", result.ranked_existing)

    for idx in result.ranked_existing:
        if idx < 0 or idx >= len(plans_list):
            continue
        docstring, steps = plans_list[idx]
        steps_text = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(steps))
        answer = interrupt(
            f"""Plan: {docstring}
{steps_text}

Approve? (yes/no)"""
        )
        if answer.strip().lower().startswith("y"):
            if verbose >= 1:
                print("\n=== plan_selector output ===\n", "\n".join(steps))
            return {"plan": steps}

    raise ValueError(
        f"No supported plan found for request: '{state['request']}'. Workflow aborted."
    )


def code_selector(state: AgentState) -> dict:
    codes_text = "\n".join(
        f"[{i}] {b['description']}"
        + (f" [{', '.join(b['meta'])}]" if b.get("meta") else "")
        for i, b in enumerate(state["codes"])
    )
    plan_text = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(state["plan"]))
    prompt = f"""Plan:
{plan_text}

Available code blocks:
{codes_text}

For each step in the plan (in order), return the index of the most relevant code block.
Return exactly one index per step."""
    if verbose >= 2:
        print("\n=== code_selector input ===\n", prompt)
    result = llm.with_structured_output(CodeIndices).invoke(prompt)
    if verbose >= 1:
        print("\n=== code_selector output ===\n", result.indices)
    return {"indices": result.indices}


def code_merger(state: AgentState) -> dict:
    blocks_text = "\n\n".join(
        f"# {state['plan'][i]}\n{state['codes'][idx]['code']}"
        for i, idx in enumerate(state["indices"])
        if idx < len(state["codes"])
    )
    prompt = f"""User request: {state['request']}

Code blocks to merge:
{blocks_text}

Merge and adapt these code blocks into a single coherent Python script that fulfils the request.
Return only the Python code."""
    if verbose >= 2:
        print("\n=== code_merger input ===\n", prompt)
    result = llm.invoke(prompt)
    code = re.sub(r"^```(?:python)?\n?", "", result.content.strip())
    final_code = re.sub(r"\n?```$", "", code).strip()
    if verbose >= 1:
        print("\n=== code_merger output ===\n", final_code)
    return {"final_code": final_code}


def syntax_checker(state: AgentState) -> dict:
    code = state["final_code"]
    try:
        ast.parse(code)
        return {}
    except SyntaxError as e:
        prompt = f"""This Python code has a syntax error: {e}

{code}

Fix the syntax error and return only the corrected Python code."""
        if verbose >= 2:
            print("\n=== syntax_checker input ===\n", prompt)
        result = llm.invoke(prompt)
        code = re.sub(r"^```(?:python)?\n?", "", result.content.strip())
        final_code = re.sub(r"\n?```$", "", code).strip()
        if verbose >= 1:
            print("\n=== syntax_checker output ===\n", final_code)
        return {"final_code": final_code}


def is_valid(state: AgentState) -> str:
    try:
        ast.parse(state["final_code"])
        return "ok"
    except SyntaxError:
        return "fix"


# --- Graph ---


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("plan_selector", plan_selector)
    g.add_node("code_selector", code_selector)
    g.add_node("code_merger", code_merger)
    g.add_node("syntax_checker", syntax_checker)

    g.set_entry_point("plan_selector")
    g.add_edge("plan_selector", "code_selector")
    g.add_edge("code_selector", "code_merger")
    g.add_edge("code_merger", "syntax_checker")
    g.add_conditional_edges(
        "syntax_checker",
        is_valid,
        {"ok": END, "fix": "syntax_checker"},
    )

    return g.compile(checkpointer=MemorySaver())


app = build_graph()


if __name__ == "__main__":
    import json
    from pathlib import Path

    import yaml

    plans = yaml.safe_load(Path("plans.yaml").read_text())
    codes = json.loads(Path("codes.json").read_text())

    config = {"configurable": {"thread_id": "1"}}
    state = {
        "request": "I want to do two phase refinement",
        "plans": plans,
        "codes": codes,
    }

    result = app.invoke(state, config)
    while app.get_state(config).next:
        snapshot = app.get_state(config)
        question = snapshot.tasks[0].interrupts[0].value
        print(question)
        answer = input("> ")
        result = app.invoke(Command(resume=answer), config)

    print(result["final_code"])
