"""
diffpy-cmi script generation pipeline.

Usage
-----
    python normal_workflow.py "Refine a Ni structure against PDF data."

Pipeline
--------
1. seed           — Build the initial step list as one element:
                    [Step(content=<raw user request>)].
2. plan (N stage) — If the skill contains enough detail, each pending step is
                    checked concurrently for expansion into independent substeps.
                    Atomic steps execute immediately.
3. execute        — Every atomic step/substep runs concurrently. The executor:
                      a. Picks the section that best fits the step.
                      b. Judges triviality: if the section example solves the step
                         directly (≥90% match), the code is copied as-is (no LLM
                         token generation for the code itself).
                      c. If non-trivial: reads the section body and generates code.
                      Each StepResult carries a description and clean code.
4. merge          — Pure-Python concatenation of all step results (no LLM).
5. reduce         — LLM generates a unified-diff patch to integrate and customise
                    the merged script. The patch is applied via the ``patch``
                    command. A validator checks correctness; if it fails the
                    patcher loops (without re-merging) until valid or MAX_REPAIR_ROUNDS.
"""

import ast
import asyncio
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_anthropic import ChatAnthropic
# from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from .parser import MarkdownParser

load_dotenv(Path(__file__).parents[2] / ".env", override=True)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_log_fn: Optional[Callable[[str], None]] = None


def set_log_callback(fn: Optional[Callable[[str], None]]) -> None:
    """Register a callback that receives every workflow log line.

    The callback is invoked synchronously (from within async coroutines running
    on the event loop), in addition to the normal stderr output.  Pass ``None``
    to clear a previously registered callback.
    """
    global _log_fn
    _log_fn = fn


def _log(msg: str) -> None:
    """Emit a log line to stderr and forward it to the registered callback."""
    print(msg, file=sys.stderr)
    if _log_fn is not None:
        _log_fn(msg)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SKILL_DIR = Path.home() / ".claude/skills/write-diffpy-cmi-script"
SKILL_MD = SKILL_DIR / "SKILL.md"
CODE_EXAMPLE_MDS = [
    f for f in SKILL_DIR.iterdir() if f.suffix == ".md" and f.name != "SKILL.md"
]
RESULT_CACHE_PATH = Path(__file__).with_name(".workflow_result_cache.json")
# Anthropic models (Claude):
MODEL_SMART = "claude-sonnet-4-6"
MODEL_SIMPLE = "claude-haiku-4-5-20251001"
MAX_CONCURRENT = 10
MAX_REPAIR_ROUNDS = 5
MAX_PLAN_STAGES = 3

llm = {
    "smart": ChatAnthropic(model=MODEL_SMART, temperature=0),
    "simple": ChatAnthropic(model=MODEL_SIMPLE, temperature=0),
}

# OpenAI models (commented out):
# MODEL_SMART = "gpt-4o"
# MODEL_SIMPLE = "gpt-4o-mini"
# llm_openai = {
#     "smart": ChatOpenAI(model=MODEL_SMART, temperature=0),
#     "simple": ChatOpenAI(model=MODEL_SIMPLE, temperature=0),
# }


def _load_planning_skill_content() -> str:
    """Load SKILL.md content for planning only, excluding code-example references."""
    skill_content = SKILL_MD.read_text()
    filtered_lines = [
        line
        for line in skill_content.splitlines()
        if "code-examples" not in line.lower()
    ]
    return "\n".join(filtered_lines).strip()


PLANNING_SKILL_CONTENT = _load_planning_skill_content()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class Step(BaseModel):
    content: str = Field(
        description=(
            "Step content taken from the original request with minimal adaptation only."
        )
    )


class SectionPickResult(BaseModel):
    section_name: str = Field(
        description="Name of the section that best provides context for this step."
    )
    is_trivial: bool = Field(
        description=(
            "True if the section title and description describe roughly the same task as this step "
            "(same meaning, even if phrased differently). The code will be copied as-is. "
            "False if the step asks for something meaningfully different from what the section describes."
        )
    )


class CodeFragmentWithDescription(BaseModel):
    description: str = Field(
        description=(
            "Brief description (1-2 sentences) of what this code fragment does "
            "and how it serves the step."
        )
    )
    code: str = Field(
        description="Python code that fulfils the step. No markdown fences or headers."
    )


class ScriptPatch(BaseModel):
    patch: str = Field(
        description=(
            "A unified diff patch in git diff format to apply to the script. "
            "Return an empty string if no changes are needed."
        )
    )


class ValidationResult(BaseModel):
    is_valid: bool = Field(
        description=(
            "True if the script is syntactically valid Python and fully fulfils "
            "the user's request."
        )
    )
    feedback: str = Field(
        description=(
            "If is_valid is False, describe specifically what needs to be fixed. "
            "Empty string when is_valid is True."
        )
    )


class RefinedScript(BaseModel):
    code: str = Field(description="The complete, corrected Python script.")


class CacheMatch(BaseModel):
    matched_request: str | None = Field(
        description=(
            "The exact text of the cached request that describes the same task as the new "
            "request (same workflow, only input values or phrasing differ). "
            "Return null if no cached request matches."
        )
    )


class CacheItem(BaseModel):
    request: str = Field(description="Exact text of one of the provided cached requests")
    summary: str = Field(description="One-sentence summary of what this request's script accomplishes")


class CacheRanking(BaseModel):
    ranked_items: list[CacheItem] = Field(
        description=(
            "Cached requests ranked by relevance to the new request, most relevant first. "
            "Include only requests that are meaningfully relevant. "
            "Return an empty list if nothing is relevant."
        )
    )


class RefinedRequest(BaseModel):
    request: str = Field(
        description=(
            "A refined version of the request that generalises to future similar requests "
            "without losing the essential task description."
        )
    )


class StepResult(BaseModel):
    title: str
    description: str
    code: str


# ---------------------------------------------------------------------------
# Phase 1 - N-stage expansion
# ---------------------------------------------------------------------------


class Expansion(BaseModel):
    substeps: list[Step] = Field(
        description=(
            "Independent substeps for this step. "
            "Return an empty list if the step cannot be meaningfully subdivided."
        )
    )
    reason: str = Field(
        default="",
        description=(
            "If substeps are returned, provide a brief reason (less than 10 words) "
            "explaining where expansion guidance was found, e.g. 'Found at the section ...'. "
            "Leave empty if no substeps are returned."
        )
    )


_EXPAND_STEP_SYSTEM = """\
You are a coding planner for diffpy-cmi.
Given a coding step and a skill reference with markdown headings, decide if the step
should be broken into independent substeps.

STRICT EXPANSION RULE:
The parent step can ONLY be expanded if ALL of the following are true:
1. There exists a markdown heading (# or ##) in the skill reference that matches the step content.
2. That heading is followed by a numbered or bulleted list.
3. The step content does NOT itself appear as an item in that list.
4. There are no activation condition, or if there are, they are satisfied by the user request (e.g. "Activate only when ...").

When all conditions are met, extract the list items VERBATIM and return them as substeps.
Do NOT create, interpret, or rewrite the list items. Use the exact text from the list.

If ANY condition is not met, the parent step is considered atomic and should NOT be expanded — return an empty list.

Examples:
- Step: "create a structural model"
  Heading found: "# How to create a structural model"
  List below it: 1. Read the CIF file, 2. Define sites, 3. Refine parameters
  → Return those 3 items as-is as substeps.

- Step: "Read the CIF file"
  Heading found: "# How to create a structural model"
  List below it: 1. Read the CIF file, 2. Define sites, 3. Refine parameters
  "Read the CIF file" IS in the list
  → Return empty list (it is an atomic leaf step).

- Step: "create a structural model"
  Heading found: "# How to create a structural model"
  BUT no numbered or bulleted list immediately follows the heading
  → Return empty list (no substeps to extract).

If you return substeps, provide a brief reason (less than 10 words) in the format:
\"Found at the heading <text>\" indicating which markdown heading you matched.

SKILL REFERENCE:
{skill_content}
"""


async def _try_expand(step: Step, semaphore: asyncio.Semaphore) -> list[Step]:
    """Attempt to expand one step into independent substeps.

    Parameters
    ----------
    step : Step
        The current step candidate to expand.
    semaphore : asyncio.Semaphore
        Concurrency guard for expansion LLM calls.

    Returns
    -------
    list[Step]
        Expanded substeps when expansion is possible, otherwise an empty list
        when the step is considered atomic.
    """
    async with semaphore:
        _log(f"[expander] checking if '{step.content}' can be subdivided ...")
        expand_llm = llm["simple"].with_structured_output(Expansion)
        result: Expansion = await expand_llm.ainvoke([
            SystemMessage(content=_EXPAND_STEP_SYSTEM.format(skill_content=PLANNING_SKILL_CONTENT)),
            HumanMessage(content=step.content),
        ])
        if result.substeps:
            reason_str = f" ({result.reason})" if result.reason else ""
            _log(
                f"[expander] '{step.content}' → {len(result.substeps)} substep(s){reason_str}: "
                + ", ".join(f"'{s.content}'" for s in result.substeps)
            )
        else:
            _log(f"[expander] '{step.content}' → atomic (no substeps returned)")
        return result.substeps


async def _expand_or_execute_step(
    sort_key: tuple[int, ...],
    step: Step,
    stage_idx: int,
    parser: MarkdownParser,
    expand_sem: asyncio.Semaphore,
    exec_sem: asyncio.Semaphore,
) -> tuple[list[tuple[tuple[int, ...], Step]], list[tuple[tuple[int, ...], StepResult]]]:
    """Process one step in a planning stage by expanding or executing it.

    Parameters
    ----------
    sort_key : tuple[int, ...]
        Hierarchical position of this step in the original step order.
        Substeps inherit the parent key with an appended sub-index so the
        final results can be sorted back into the original step order.
    step : Step
        Step currently being processed in the stage frontier.
    stage_idx : int
        Zero-based index of the current planning stage.
    parser : MarkdownParser
        Parser that provides reference-section summaries and bodies for execution.
    expand_sem : asyncio.Semaphore
        Concurrency guard for expansion calls.
    exec_sem : asyncio.Semaphore
        Concurrency guard for execution calls.

    Returns
    -------
    tuple[list[(sort_key, Step)], list[(sort_key, StepResult)]]
        - First element: keyed substeps to add to the next frontier (empty if atomic).
        - Second element: keyed result(s) produced if the step executed (empty if expanded).
    """
    _log(f"[stage {stage_idx + 1}] starting '{step.content}' ...")
    substeps = await _try_expand(step, expand_sem)
    if substeps:
        _log(
            f"[stage {stage_idx + 1}] '{step.content}' → {len(substeps)} substeps: "
            + ", ".join(f"'{s.content}'" for s in substeps)
        )
        keyed_substeps = [(sort_key + (i,), s) for i, s in enumerate(substeps)]
        return keyed_substeps, []

    _log(f"[stage {stage_idx + 1}] '{step.content}' → atomic, executing immediately")
    result = await _execute_step(step, parser, exec_sem)
    return [], [(sort_key, result)]


async def _execute_steps_with_staged_expansion(
    steps: list[Step],
    *,
    parser: MarkdownParser,
    expand_sem: asyncio.Semaphore,
    exec_sem: asyncio.Semaphore,
) -> list[StepResult]:
    """Execute steps with N-stage concurrent expansion and immediate execution.

    Parameters
    ----------
    steps : list[Step]
        Initial frontier of steps to process.
    parser : MarkdownParser
        Parser used by executors to resolve reference sections.
    expand_sem : asyncio.Semaphore
        Semaphore limiting concurrent expansion requests.
    exec_sem : asyncio.Semaphore
        Semaphore limiting concurrent execution requests.

    Returns
    -------
    list[StepResult]
        Collected execution results for all atomic steps, sorted by the original
        step order (including substep order within each expanded parent).

    At each planning stage, all pending steps are processed concurrently:
    - expandable steps produce next-stage substeps
    - atomic steps are executed immediately in the same coroutine wave
    """
    if MAX_PLAN_STAGES <= 0:
        _log("[planner] MAX_PLAN_STAGES <= 0; executing all steps without expansion")
        _log(
            "[planner] direct execution steps: "
            + ", ".join(f"'{step.content}'" for step in steps)
        )
        return list(await asyncio.gather(*[
            _execute_step(step, parser, exec_sem) for step in steps
        ]))

    # Each frontier entry is (sort_key, step). sort_key is a tuple of ints
    # that encodes the hierarchical position so results can be re-sorted.
    frontier: list[tuple[tuple[int, ...], Step]] = [((i,), s) for i, s in enumerate(steps)]
    keyed_results: list[tuple[tuple[int, ...], StepResult]] = []

    for stage_idx in range(MAX_PLAN_STAGES):
        if not frontier:
            break

        _log(
            f"[planner] stage {stage_idx + 1}/{MAX_PLAN_STAGES}: checking {len(frontier)} step(s)"
        )
        _log(
            "[planner] stage step names: "
            + ", ".join(f"'{step.content}'" for _, step in frontier)
        )

        stage_outputs = await asyncio.gather(*[
            _expand_or_execute_step(key, step, stage_idx, parser, expand_sem, exec_sem)
            for key, step in frontier
        ])

        next_frontier: list[tuple[tuple[int, ...], Step]] = []
        for new_keyed_steps, new_keyed_results in stage_outputs:
            next_frontier.extend(new_keyed_steps)
            keyed_results.extend(new_keyed_results)

        # Max planning stage reached: execute remaining expandable leaves.
        if stage_idx == MAX_PLAN_STAGES - 1 and next_frontier:
            _log(
                f"[planner] max stages reached; executing remaining {len(next_frontier)} step(s)"
            )
            _log(
                "[planner] remaining step names: "
                + ", ".join(f"'{step.content}'" for _, step in next_frontier)
            )
            tail = await asyncio.gather(*[
                _execute_step(step, parser, exec_sem) for _, step in next_frontier
            ])
            for (key, _), result in zip(next_frontier, tail):
                keyed_results.append((key, result))
            next_frontier = []

        frontier = next_frontier

    keyed_results.sort(key=lambda x: x[0])
    return [result for _, result in keyed_results]


# ---------------------------------------------------------------------------
# Phase 2 — Executor (one per step, runs concurrently)
# ---------------------------------------------------------------------------

_PICK_SYSTEM = """\
You have a library of code-example sections.
Each bullet shows the section name and a short description.

{summary}

For the given step:
1. Pick the ONE section whose title and description best match the step.
2. Set is_trivial=True if the section title and description convey roughly the
   same task as this step — even if worded differently.
   Set is_trivial=False only if the step asks for something meaningfully
   different from what the section title and description describe.
"""

_CODE_SYSTEM = """\
You are a Python expert specialising in diffpy-cmi.
Use the reference example below and write clean, focused Python code
that fulfils the step. Return:
- A brief description (1-2 sentences) of what this code does
- The code itself (no markdown fences or headers)

REFERENCE:
{context}
"""

_CODE_FENCE_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _extract_code_from_section(section) -> str:
    """Extract the first ```python code block from a section body.

    Falls back to the raw body text if no fenced block is found.
    """
    m = _CODE_FENCE_RE.search(section.body)
    return m.group(1).strip() if m else section.body.strip()


async def _execute_step(
    step: Step, parser: MarkdownParser, semaphore: asyncio.Semaphore
) -> StepResult:
    """Execute one atomic step by selecting context and generating or copying code.

    Parameters
    ----------
    step : Step
        Atomic step to execute.
    parser : MarkdownParser
        Parser used to summarize and load relevant reference sections.
    semaphore : asyncio.Semaphore
        Concurrency guard for executor LLM calls.

    Returns
    -------
    StepResult
        Code fragment (with description) paired with the original step title.
        When the step is trivial, the code is copied directly from the section
        example without any LLM token generation for code.
    """
    async with semaphore:
        user_msg = HumanMessage(content=step.content)

        # a. Pick the most relevant section and decide triviality.
        _log(f"[executor] '{step.content}' → picking reference section ...")
        pick_llm = llm["smart"].with_structured_output(SectionPickResult)
        pick: SectionPickResult = await pick_llm.ainvoke([
            SystemMessage(content=_PICK_SYSTEM.format(summary=parser.summarize())),
            user_msg,
        ])

        # b. Load the full section body (fuzzy match handles minor typos).
        section = parser.get_section(pick.section_name)
        _log(
            f"[executor] task: {step.content!r}\n"
            f"           picked: {pick.section_name!r}"
            + (f" → resolved to: {section.name!r}" if section and section.name != pick.section_name else "")
            + f"\n           trivial: {pick.is_trivial}"
        )

        # c-trivial. Copy code from the section example directly (no code LLM call).
        if pick.is_trivial and section:
            code = _extract_code_from_section(section)
            description = f"{section.description} (copied from '{section.name}')"
            _log(f"[executor] '{step.content}' → trivial copy ({len(code.splitlines())} lines)")
            return StepResult(title=step.content, description=description, code=code)

        # c-nontrivial. LLM reads the section body and generates adapted code.
        context = section.body if section else "(no reference context available)"
        _log(f"[executor] '{step.content}' → generating code ...")
        code_llm = llm["smart"].with_structured_output(CodeFragmentWithDescription)
        fragment: CodeFragmentWithDescription = await code_llm.ainvoke([
            SystemMessage(content=_CODE_SYSTEM.format(context=context)),
            user_msg,
        ])

        _log(f"[executor] '{step.content}' done — {len(fragment.code.splitlines())} lines")
        return StepResult(
            title=step.content,
            description=fragment.description,
            code=fragment.code,
        )


# ---------------------------------------------------------------------------
# Phase 3a — Merge (pure Python, no LLM)
# ---------------------------------------------------------------------------


def _merge_results(results: list[StepResult]) -> str:
    """Concatenate all step code fragments into one raw merged script.

    Each fragment is preceded by a comment block showing the step title and
    description. No LLM is involved — this is a simple deterministic merge.
    """
    parts = []
    for r in results:
        header = f"# --- {r.title} ---\n# {r.description}"
        parts.append(f"{header}\n{r.code}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Phase 3b — Reducer (patch-based) and Validator
# ---------------------------------------------------------------------------

_INTEGRATE_SYSTEM = """\
You are a Python expert reviewing a merged diffpy-cmi script.
The script was assembled from multiple step fragments and may need cleanup and
small corrections applied.

Return the complete, clean Python script.
Do not include markdown fences or headers — just the raw Python code.

Script:
```python
{script}
```
"""

_VALIDATE_SYSTEM = """\
You are a Python expert reviewing a diffpy-cmi script against the user's request.

User request: {request}

Script:
```python
{script}
```

Check whether the script:
1. Is syntactically valid Python
2. Fulfils the user's request completely
3. Has no obvious logical errors or missing steps

Return is_valid=True only if all checks pass.
If invalid, describe specifically what needs to be fixed in the feedback field.
"""


def _apply_patch(original: str, patch: str) -> str:
    """Apply a unified diff patch to the original script via the ``patch`` command.

    Falls back to the unmodified script if the patch command is unavailable or
    the patch fails to apply cleanly.
    """
    if not patch.strip():
        return original

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(original)
        tmp_path = Path(f.name)

    try:
        result = subprocess.run(
            ["patch", "-u", "-f", str(tmp_path)],
            input=patch,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return tmp_path.read_text()
        _log(f"[patch] warning: patch failed ({result.stderr.strip()!r}), returning unpatched script")
        return original
    except FileNotFoundError:
        _log("[patch] warning: 'patch' command not found, returning unpatched script")
        return original
    finally:
        tmp_path.unlink(missing_ok=True)
        tmp_path.with_suffix(".py.orig").unlink(missing_ok=True)


def _syntax_error(code: str) -> Optional[str]:
    """Check Python source and report a syntax error message when present.

    Parameters
    ----------
    code : str
        Python source code to validate.

    Returns
    -------
    Optional[str]
        ``None`` when parsing succeeds, otherwise a concise syntax error string.
    """
    try:
        ast.parse(code)
        return None
    except SyntaxError as e:
        return f"SyntaxError at line {e.lineno}: {e.msg}"


async def reduce(
    results: list[StepResult],
) -> str:
    """Merge fragments, then iteratively integrate and validate to produce a final script.

    Parameters
    ----------
    results : list[StepResult]
        Per-step code fragments produced by the executor.

    Returns
    -------
    str
        Final consolidated Python script after merging, LLM integration, and validation.

    The merge step (pure Python concatenation) runs once. The integrator and
    validator loop up to MAX_REPAIR_ROUNDS times: the integrator returns the
    complete cleaned-up script, and the validator checks it. If the validator
    reports issues, the feedback is fed back to the integrator in the next round.
    """
    _log(
        "[reducer] merging step results: "
        + ", ".join(f"'{result.title}'" for result in results)
    )

    # Step 1: Deterministic merge — no LLM involved.
    script = _merge_results(results)
    _log(f"[reducer] merged {len(results)} fragment(s) → {len(script.splitlines())} lines")

    integrate_llm = llm["smart"].with_structured_output(RefinedScript)

    syntax_feedback = ""

    for round_idx in range(MAX_REPAIR_ROUNDS):
        action = "re-integrating after syntax error" if syntax_feedback else "integrating"
        _log(f"[reducer] round {round_idx + 1}/{MAX_REPAIR_ROUNDS}: {action} ...")

        human_prompt = (
            "Integrate the merged fragments into one coherent Python script: "
            "remove duplicate imports, fix import ordering, and ensure variables "
            "are consistently named."
        )
        if syntax_feedback:
            human_prompt += f" Fix this syntax error: {syntax_feedback}"

        integrated: RefinedScript = await integrate_llm.ainvoke([
            SystemMessage(content=_INTEGRATE_SYSTEM.format(script=script)),
            HumanMessage(content=human_prompt),
        ])
        script = integrated.code
        _log(f"[reducer] integration done → {len(script.splitlines())} lines")

        syntax_err = _syntax_error(script)
        if syntax_err:
            syntax_feedback = syntax_err
            _log(f"[reducer] syntax error detected, looping: {syntax_err}")
            continue

        _log(f"[reducer] AST check passed at round {round_idx + 1}")
        break

    _log(f"[reducer] done — final script has {len(script.splitlines())} lines")
    return script


# ---------------------------------------------------------------------------
# Result cache
# ---------------------------------------------------------------------------

_CACHE_MATCH_SYSTEM = """\
You are given a new user request and a list of previously cached requests.
Decide if any cached request describes THE SAME TASK as the new request —
even if phrased differently or using different input values (e.g. different
element symbol, data file name, or numeric parameters).

Return the exact text of the matching cached request, or null if none match.

Cached requests:
{cached_requests}
"""

_ADAPT_SYSTEM = """\
You are given a working Python script written for a specific diffpy-cmi request.
A new request is nearly identical but uses different values (e.g. different
element, data file, or parameters). Adapt the script for the new request by
updating only the relevant values. Return the complete adapted script.
"""


def _load_result_cache() -> list[dict]:
    try:
        return json.loads(RESULT_CACHE_PATH.read_text())
    except (OSError, ValueError):
        return []


def _save_result_cache(cache: list[dict]) -> None:
    try:
        RESULT_CACHE_PATH.write_text(json.dumps(cache, indent=2))
    except OSError:
        _log("[cache] warning: failed to save result cache")


def save_result(request: str, script: str) -> None:
    """Persist (request, script) to the result cache (upsert).

    If an entry for this request already exists, its script is overwritten so
    that user edits made in the Script tab are reflected in the cache.
    Called explicitly by the caller (e.g. the TUI after user confirmation) rather
    than automatically inside ``run()``.
    """
    cache = _load_result_cache()
    for entry in cache:
        if entry["request"] == request:
            entry["script"] = script
            _save_result_cache(cache)
            _log(f"[cache] updated existing entry for: {request!r}")
            return
    cache.append({"request": request, "script": script})
    _save_result_cache(cache)
    _log(f"[cache] saved new entry for: {request!r}")


async def _find_cached_llm(request: str, cache: list[dict]) -> dict | None:
    """Use the smart LLM to find a semantically matching cache entry."""
    if not cache:
        return None
    _log(f"[cache] LLM-matching against {len(cache)} cached request(s) ...")
    cached_requests = "\n".join(f"- {entry['request']}" for entry in cache)
    match_llm = llm["smart"].with_structured_output(CacheMatch)
    result: CacheMatch = await match_llm.ainvoke([
        SystemMessage(content=_CACHE_MATCH_SYSTEM.format(cached_requests=cached_requests)),
        HumanMessage(content=request),
    ])
    if result.matched_request is None:
        _log("[cache] LLM: no similar request found → fresh generation")
        return None
    _log(f"[cache] LLM matched: {result.matched_request!r}")
    return next((e for e in cache if e["request"] == result.matched_request), None)


async def _adapt_script(original_request: str, new_request: str, script: str) -> str:
    """Ask the LLM to patch a cached script for a similar but different request."""
    _log(f"[cache] adapting {len(script.splitlines())}-line cached script for new request ...")
    adapt_llm = llm["smart"].with_structured_output(RefinedScript)
    result: RefinedScript = await adapt_llm.ainvoke([
        SystemMessage(content=_ADAPT_SYSTEM),
        HumanMessage(content=(
            f"Original request: {original_request}\n"
            f"New request: {new_request}\n\n"
            f"Script:\n```python\n{script}\n```"
        )),
    ])
    _log(f"[cache] adaptation complete → {len(result.code.splitlines())} lines")
    return result.code


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def run(request: str, skip_cache: bool = False) -> str:
    """Run the end-to-end pipeline from user request to final script.

    Parameters
    ----------
    request : str
        Raw user request that seeds the initial one-step frontier.
    skip_cache : bool, default=False
        When True, bypass all cache checks and run fresh generation immediately.
        The TUI sets this to True when it has already handled cache selection.

    Returns
    -------
    str
        Final generated script after staged expansion, execution, and reduction.
    """

    _log("[workflow] cache check skipped — running fresh generation pipeline ...")

    # Use SKILL_MD itself as the reference for section picking, same as agent.py.
    # Previously this globbed for *other* .md files alongside SKILL_MD, which
    # produced an empty parser (and therefore no context) when no companion
    # example files exist.
    parser = MarkdownParser.from_string('')
    for md_file in CODE_EXAMPLE_MDS:
        parser += MarkdownParser.from_file(str(md_file))

    initial_steps = [
        Step(content=request),
    ]
    _log(f"[planner] initial steps: {len(initial_steps)}")
    _log(
        "[planner] initial step names: "
        + ", ".join(f"'{step.content}'" for step in initial_steps)
    )

    expand_sem = asyncio.Semaphore(MAX_CONCURRENT)
    exec_sem = asyncio.Semaphore(MAX_CONCURRENT)

    _log("[workflow] starting plan_and_execute stage ...")
    t_plan_exec_start = time.perf_counter()
    results = await _execute_steps_with_staged_expansion(
        initial_steps,
        parser=parser,
        expand_sem=expand_sem,
        exec_sem=exec_sem,
    )
    t_plan_exec_elapsed = time.perf_counter() - t_plan_exec_start
    _log(f"[workflow] plan_and_execute stage completed in {t_plan_exec_elapsed:.2f}s")

    _log("[workflow] starting integrate stage ...")
    t_integrate_start = time.perf_counter()
    script = await reduce(results)
    t_integrate_elapsed = time.perf_counter() - t_integrate_start
    _log(f"[workflow] integrate stage completed in {t_integrate_elapsed:.2f}s")

    _log(f"[workflow] TIMING SUMMARY: plan_and_execute={t_plan_exec_elapsed:.2f}s, integrate={t_integrate_elapsed:.2f}s")
    return script


if __name__ == "__main__":
    import time

    request = " ".join(sys.argv[1:]) or "Refine a Ni structure against PDF data."
    t0 = time.perf_counter()
    script = asyncio.run(run(request))
    elapsed = time.perf_counter() - t0
    print(script)
    print(f"\n# Completed in {elapsed:.1f}s", file=sys.stderr)
