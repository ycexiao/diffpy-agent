# ---------------------------------------------------------------------------
# Cache ranking and request refinement (called directly from TUI)
# ---------------------------------------------------------------------------

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .normal_workflow import (
    RefinedRequest,
    ScriptPatch,
    StepResult,
    _apply_patch,
    _load_result_cache,
    _save_result_cache,
    _log,
    llm,
    reduce,
)


class _RankedIndex(BaseModel):
    index: int = Field(description="Zero-based index of the cached request in the numbered list.")
    summary: str = Field(description="One-sentence summary of what this request's script accomplishes.")


class _CacheRanking(BaseModel):
    ranked_items: list[_RankedIndex] = Field(
        description=(
            "Cached requests ranked by relevance to the new request, most-relevant-first. "
            "Use the zero-based index shown in the numbered list. "
            "Include only relevant entries. Return an empty list if nothing is relevant."
        )
    )

_RANK_CACHE_SYSTEM = """\
You are given a new user request and a numbered list of previously cached diffpy-cmi requests.
Rank the relevant cached requests by their relevance to the new request, most-relevant-first.
Return zero-based indices from the numbered list below.

Cached requests:
{cached_requests}
"""

_REFINE_REQUEST_SYSTEM = """\
You are given two user requests that describe the same diffpy-cmi task, phrased differently.
Produce a single improved request description that:
- Captures the essential workflow/task type
- Is general enough to match future requests with different specific values (element, file, parameters)
- Remains concise (1-2 sentences)
Return only the refined text with no extra commentary.
"""


async def get_ranked_cached(request: str, top_n: int = 20) -> list[dict]:
    """Return cached items ranked by relevance to *request*, each with a generated summary.

    Parameters
    ----------
    request : str
        The current user request to match against cached entries.
    top_n : int
        Maximum number of ranked items to return.

    Returns
    -------
    list[dict]
        List of ``{"request": str, "summary": str, "script": str}`` dicts ordered
        most-relevant-first.  Empty when the cache is empty or nothing is relevant.
    """
    cache = _load_result_cache()
    if not cache:
        return []
    _log(f"[cache] ranking {len(cache)} cached item(s) by relevance ...")
    cached_requests = "\n".join(f"{i}. {entry['request']}" for i, entry in enumerate(cache))
    rank_llm = llm["simple"].with_structured_output(_CacheRanking)
    result: _CacheRanking = await rank_llm.ainvoke([
        SystemMessage(content=_RANK_CACHE_SYSTEM.format(cached_requests=cached_requests)),
        HumanMessage(content=request),
    ])
    _log(f"[cache] {len(result.ranked_items)} relevant item(s) returned by ranking")
    output: list[dict] = []
    for item in result.ranked_items[:top_n]:
        if 0 <= item.index < len(cache):
            entry = cache[item.index]
            output.append({
                "request": entry["request"],
                "summary": item.summary,
                "script": entry["script"],
            })
    return output


_CACHE_PATCH_SYSTEM = """\
You are a Python expert adapting a diffpy-cmi script to a new but structurally
identical request. The two requests differ only in specific values such as
element symbols, data file names, or numeric parameters.

Original request: {cached_request}
New request: {new_request}

Generate a minimal unified diff patch that updates only the values that differ
between the two requests, leaving every other part of the script untouched.
Follow this format exactly:
- Start each hunk with a @@ line: @@ -start,count +start,count @@
- Every line inside a hunk MUST begin with exactly one prefix character:
    (space)  unchanged context line
    +        added line
    -        removed line
- Do NOT output any bare code line without a prefix — that causes a parse error.
- Do NOT include git preamble (diff --git, index, old mode, etc.).
- Use --- a/script.py and +++ b/script.py as the file headers.
- Return an empty string for the patch field if no changes are needed.

Script:
```python
{script}
```
"""


async def adapt_cached_with_patch(
    cached_request: str,
    cached_script: str,
    new_request: str,
) -> str:
    """Patch a cached script for a similar new request, then validate and fix.

    Parameters
    ----------
    cached_request : str
        The original request text stored alongside the cached script.
    cached_script : str
        The cached Python script to be adapted.
    new_request : str
        The incoming request, which resembles *cached_request* but uses
        different specific values (element, file, parameters, etc.).

    Returns
    -------
    str
        Validated (and auto-fixed when necessary) Python script that fulfils
        the new request.

    The function runs in three stages:

    1. **Patch generation** — An LLM produces a minimal unified-diff patch that
       changes only the values that differ between the two requests.
    2. **Patch application** — The patch is applied via ``_apply_patch``.
       If the patch is empty or fails, the cached script is used as-is.
    3. **Validate and fix** — The adapted script is forwarded to ``reduce``
       from *normal_workflow*, which runs the patch/validate loop until the
       script is correct or ``MAX_REPAIR_ROUNDS`` is exhausted.
    """
    _log("[cache] generating patch to adapt cached script for new request ...")
    patch_llm = llm["smart"].with_structured_output(ScriptPatch)
    patch_result: ScriptPatch = await patch_llm.ainvoke([
        SystemMessage(
            content=_CACHE_PATCH_SYSTEM.format(
                cached_request=cached_request,
                new_request=new_request,
                script=cached_script,
            )
        ),
    ])

    if patch_result.patch.strip():
        adapted_script = _apply_patch(cached_script, patch_result.patch)
        _log(f"[cache] patch applied → {len(adapted_script.splitlines())} lines")
    else:
        _log("[cache] patch empty — using cached script unchanged")
        adapted_script = cached_script

    _log("[cache] forwarding adapted script to reduce for validation and fix ...")
    step_result = StepResult(
        title="adapted_cached_script",
        description=(
            f"Script adapted from cached request {cached_request!r} "
            f"for new request {new_request!r}"
        ),
        code=adapted_script,
    )
    return await reduce([step_result])


async def refine_cached_request(cached_request: str, new_request: str) -> str:
    """Refine the cached request text in-place so future LLM matching improves.

    Parameters
    ----------
    cached_request : str
        The original request key stored in the cache.
    new_request : str
        A new phrasing of the same task from the current session.

    Returns
    -------
    str
        The refined request text (also written back to the cache file).
    """
    _log("[cache] refining cached request for better future matching ...")
    refine_llm = llm["simple"].with_structured_output(RefinedRequest)
    result: RefinedRequest = await refine_llm.ainvoke([
        SystemMessage(content=_REFINE_REQUEST_SYSTEM),
        HumanMessage(content=f"Request A: {cached_request}\nRequest B: {new_request}"),
    ])
    refined_request = result.request
    cache = _load_result_cache()
    for entry in cache:
        if entry["request"] == cached_request:
            entry["request"] = refined_request
            _save_result_cache(cache)
            _log(f"[cache] refined request: {refined_request!r}")
            return refined_request
    return refined_request

