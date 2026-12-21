"""Suggest better tool descriptions, and keep them only if they really help.

1. Bench the current tools on the ``dev`` questions. No mistakes: nothing to do.
2. Each round, find the tools the model mixed up on ``dev`` and ask a *writer*
   model to rewrite only their descriptions. The writer sees those ``dev`` mistakes,
   never the held-out questions. Bench the rewrite on ``dev``; keep it if clearly
   more questions got better than got worse.
3. Bench the original tools and the best rewrite on the ``heldout`` questions,
   which nothing was tuned on. The rewrite is recommended only if, there too,
   clearly more questions got better than worse (a one-sided sign test), the model
   does not call tools more often when it should not, and the CI gate
   (``gate.compare``) finds no tool that got worse.

Comparing question by question, rather than two overall scores, is what keeps a
lucky run from looking like an improvement; tuning on one set of questions and
judging on another keeps descriptions that merely echo the ``dev`` questions out.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from .bench import Pick, run_bench
from .gate import GateResult, compare
from .models import ToolSet
from .providers import IncompleteReply, Provider, ProviderError
from .questions import QuestionSet
from .report import Summary, summarize

MAX_EXAMPLES_PER_PAIR = 3  # mistakes shown to the writer for each (expected, picked) pair
SIGNIFICANCE = 0.10  # held-out sign test: chance that luck alone gives this many more wins
MIN_DEV_MARGIN = 2  # a dev rewrite is kept only if it wins on at least this many more questions


class DescriptionChange(BaseModel):
    tool: str
    before: str
    after: str


class RoundLog(BaseModel):
    round: int
    rewritten: list[str]  # tools the writer was asked to rewrite, or did rewrite
    dev_accuracy: float | None  # None when the round produced no rewrite to test
    kept: bool
    note: str = ""


class Verdict(BaseModel):
    """A question-by-question comparison of two runs on the same questions."""

    better: int  # questions answered correctly more often after the change
    worse: int  # questions answered correctly less often
    p_value: float  # chance of at least this many 'better' if the change made no difference


class ImproveResult(BaseModel):
    recommended: bool
    reason: str
    changes: list[DescriptionChange]  # best rewrite vs. the original (empty when none)
    descriptions: dict[str, str]  # every tool's description in the best version
    rounds: list[RoundLog]
    baseline_dev: Summary
    best_dev: Summary | None = None
    baseline_heldout: Summary | None = None
    best_heldout: Summary | None = None
    heldout_verdict: Verdict | None = None
    gate: GateResult | None = None
    usage: dict[str, dict[str, int]] = Field(default_factory=dict)  # per provider


class ImproveError(RuntimeError):
    """The questions cannot be used for improving (no dev or held-out questions, duplicate ids)."""


class WriterError(RuntimeError):
    """The writer model failed in an unexpected way (not an API error). ``cause`` has the details."""

    def __init__(self, cause: BaseException):
        super().__init__(f"the writer failed: {type(cause).__name__}: {cause}")
        self.cause = cause


ProgressFn = Callable[[str], None]


def improve_descriptions(
    tools: ToolSet,
    questions: QuestionSet,
    bencher: Provider,
    writer: Provider,
    *,
    rounds: int = 3,
    samples: int = 3,
    max_chars: int = 500,
    max_drop: float = 0.05,
    log: ProgressFn | None = None,
    concurrency: int = 1,
) -> ImproveResult:
    """Run the improve loop. ``bencher`` is the model being tested, ``writer`` rewrites."""
    say = log or (lambda message: None)
    if rounds < 1 or samples < 1 or max_chars < 50 or not 0 <= max_drop <= 1:
        raise ValueError("rounds and samples must be at least 1, max_chars at least 50, max_drop 0 to 1")
    ids = [q.id for q in questions.questions]
    if len(ids) != len(set(ids)):
        raise ImproveError("the questions file has duplicate question ids; regenerate it")
    dev_questions = questions.subset("dev")
    if not dev_questions:
        raise ImproveError("the questions file has no dev questions to tune on")
    if not questions.subset("heldout"):
        raise ImproveError(
            "the questions file has no held-out questions to judge on; regenerate it with --heldout above 0"
        )
    dev_texts = {q.id: q.text for q in dev_questions}  # the writer only ever sees these

    def bench(toolset: ToolSet, split: str) -> tuple[Summary, list[Pick]]:
        run = run_bench(toolset, questions, bencher, samples=samples, split=split, concurrency=concurrency)
        return summarize(run), run.picks

    def usage() -> dict[str, dict[str, int]]:
        out = {bencher.name: bencher.usage.as_dict()}
        if writer is not bencher:
            out[f"{writer.name} (writer)"] = writer.usage.as_dict()
        return out

    say(f"testing the current descriptions on {len(dev_questions)} dev questions")
    baseline_dev, baseline_picks = bench(tools, "dev")
    best_tools, best_dev, best_picks = tools, baseline_dev, baseline_picks
    logs: list[RoundLog] = []
    if not _mistakes(dev_texts, baseline_picks):
        return ImproveResult(
            recommended=False, reason="no mistakes on the dev questions: nothing to improve", changes=[],
            descriptions={t.name: t.description for t in tools.tools}, rounds=logs,
            baseline_dev=baseline_dev, usage=usage(),
        )

    for r in range(1, rounds + 1):
        mistakes = _mistakes(dev_texts, best_picks)
        if not mistakes:
            break
        targets = sorted({t for m in mistakes for t in (m["should_use"], m["used"]) if t in best_tools.names()})
        if not targets:  # only mistakes involving tool names we do not know: nothing to rewrite
            break
        say(f"round {r}: rewriting {', '.join(targets)}")
        try:
            reply = writer.complete(_improve_prompt(best_tools, targets, mistakes, max_chars))
        except IncompleteReply as e:  # cut off or refused: this round is lost, the run is not
            logs.append(RoundLog(round=r, rewritten=targets, dev_accuracy=None, kept=False, note=str(e)))
            say(f"round {r}: {e}")
            continue
        except ProviderError:
            raise
        except Exception as e:  # a bug, not an API problem
            raise WriterError(e) from e
        current = {t.name: t.description for t in best_tools.tools}
        new = {k: v for k, v in _parse_descriptions(reply, targets, max_chars).items() if v != current[k]}
        if not new:
            logs.append(RoundLog(round=r, rewritten=targets, dev_accuracy=None, kept=False,
                                 note="the writer's reply had no new descriptions"))
            say(f"round {r}: the writer's reply had no new descriptions")
            continue
        candidate = with_descriptions(best_tools, new)
        cand_dev, cand_picks = bench(candidate, "dev")
        verdict = compare_picks(best_picks, cand_picks)
        more_over_triggering = _over_trigger(cand_dev) - _over_trigger(best_dev) > max_drop
        kept = verdict.better - verdict.worse >= MIN_DEV_MARGIN and not more_over_triggering
        logs.append(RoundLog(round=r, rewritten=sorted(new), dev_accuracy=cand_dev.overall_accuracy, kept=kept,
                             note=f"{verdict.better} questions better, {verdict.worse} worse"))
        say(f"round {r}: {verdict.better} dev questions better, {verdict.worse} worse "
            f"({'kept' if kept else 'not clearly better, discarded'})")
        if kept:
            best_tools, best_dev, best_picks = candidate, cand_dev, cand_picks

    changes = _changes(tools, best_tools)
    descriptions = {t.name: t.description for t in best_tools.tools}
    if not changes:
        return ImproveResult(recommended=False, reason="no rewrite was clearly better on the dev questions",
                             changes=[], descriptions=descriptions, rounds=logs,
                             baseline_dev=baseline_dev, best_dev=best_dev, usage=usage())

    say(f"judging the best rewrite on {len(questions.subset('heldout'))} held-out questions")
    baseline_held, baseline_held_picks = bench(tools, "heldout")
    best_held, best_held_picks = bench(best_tools, "heldout")
    verdict = compare_picks(baseline_held_picks, best_held_picks)
    gate = compare(baseline_held, best_held, max_accuracy_drop=max_drop, max_stability_drop=max_drop)
    over_up = _over_trigger(best_held) - _over_trigger(baseline_held)
    significant = verdict.better > verdict.worse and verdict.p_value <= SIGNIFICANCE
    if not significant:
        reason = (f"not clearly better on the held-out questions ({verdict.better} better, {verdict.worse} worse): "
                  "the dev gain may be luck, or the rewrite only fits the dev questions")
    elif over_up > max_drop:
        reason = (f"better on held-out tool questions, but the model now calls a tool for {over_up:.0%} more "
                  "of the questions that need none")
    elif not gate.compared:
        reason = "the held-out questions cover no tool, so no tool could be checked; generate more questions"
    elif not gate.passed:
        reason = "better overall on the held-out questions, but some tool got worse"
    else:
        reason = (f"clearly better on the held-out questions ({verdict.better} better, {verdict.worse} worse), "
                  "and nothing got worse")
    return ImproveResult(
        recommended=significant and over_up <= max_drop and gate.passed, reason=reason, changes=changes,
        descriptions=descriptions, rounds=logs, baseline_dev=baseline_dev, best_dev=best_dev,
        baseline_heldout=baseline_held, best_heldout=best_held, heldout_verdict=verdict, gate=gate,
        usage=usage(),
    )


def with_descriptions(tools: ToolSet, descriptions: dict[str, str]) -> ToolSet:
    """A copy of ``tools`` with some descriptions replaced."""
    return ToolSet(
        tools=[t.model_copy(update={"description": descriptions.get(t.name, t.description)}) for t in tools.tools],
        source_format=tools.source_format,
    )


def compare_picks(before: list[Pick], after: list[Pick]) -> Verdict:
    """Question by question: is each one answered correctly more or less often than before?

    A question counts once, whatever its number of samples, and "correct" includes
    calling no tool when none should be called. Questions with no usable answer in
    either run are left out. The p-value is a one-sided sign test.
    """
    b, a = _share_correct(before), _share_correct(after)
    better = sum(1 for q in b.keys() & a.keys() if a[q] > b[q] + 1e-9)
    worse = sum(1 for q in b.keys() & a.keys() if a[q] < b[q] - 1e-9)
    n = better + worse
    p = sum(math.comb(n, k) for k in range(better, n + 1)) / 2**n if n else 1.0
    return Verdict(better=better, worse=worse, p_value=p)


# --- helpers ----------------------------------------------------------------------------


def _share_correct(picks: list[Pick]) -> dict[str, float]:
    right: dict[str, int] = defaultdict(int)
    asked: dict[str, int] = defaultdict(int)
    for p in picks:
        if p.error:
            continue
        asked[p.question_id] += 1
        right[p.question_id] += p.picked == p.expected or p.first_step or p.asked_user
    return {q: right[q] / asked[q] for q in asked}


def _over_trigger(s: Summary) -> float:
    return s.over_trigger_rate or 0.0


def _mistakes(texts: dict[str, str], picks: list[Pick]) -> list[dict[str, Any]]:
    """Wrong picks, at most a few different requests per (expected, picked) pair, for the writer.

    ``texts`` holds the dev questions only, so nothing else can ever reach the writer.
    """
    shown: dict[tuple[str | None, str | None], set[str]] = {}
    out: list[dict[str, Any]] = []
    for p in picks:
        if p.error or p.first_step or p.asked_user or p.picked == p.expected or p.question_id not in texts:
            continue
        key = (p.expected, p.picked)
        ids = shown.setdefault(key, set())
        if p.question_id in ids or len(ids) >= MAX_EXAMPLES_PER_PAIR:
            continue
        ids.add(p.question_id)
        out.append({"request": texts[p.question_id], "should_use": p.expected, "used": p.picked})
    return out


def _improve_prompt(tools: ToolSet, targets: list[str], mistakes: list[dict[str, Any]], max_chars: int) -> str:
    request = {
        "task": "improve",
        "tools": [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools.tools],
        "rewrite": targets,
        "mistakes": [
            {"request": m["request"], "should_use": m["should_use"] or "no tool",
             "used": m["used"] or "no tool"} for m in mistakes
        ],
        "max_chars": max_chars,
    }
    return (
        "You maintain the tool descriptions an AI assistant reads when it decides which tool "
        "to call. In a test, the assistant made the mistakes listed below. Rewrite the "
        "descriptions of the tools named in \"rewrite\" so that each one says clearly what the "
        "tool is for, and when one of the other tools, or no tool at all, is the right choice "
        "instead.\n"
        "Rules: describe the tool, not the example requests (do not quote or paraphrase them); "
        "do not make a tool sound like a catch-all for requests no tool should handle; "
        f"keep each description under {max_chars} characters; do not rename tools or change "
        "their arguments; leave the other tools alone.\n\n"
        f"<request>\n{json.dumps(request, indent=2, ensure_ascii=False)}\n</request>\n\n"
        "Reply with one JSON object that maps each tool name in \"rewrite\" to its new "
        "description. No prose, no code fences."
    )


def _parse_descriptions(text: str, targets: list[str], max_chars: int) -> dict[str, str]:
    """The writer's {tool: description} reply, keeping only tools it was asked to rewrite.

    Tries every '{' in the reply and takes the first JSON object that names one of the
    tools, so prose, braces and code fences around the object do not matter.
    """
    decoder = json.JSONDecoder()
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            data, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or not any(name in data for name in targets):
            continue
        out = {}
        for name in targets:
            value = data.get(name)
            if isinstance(value, str) and value.strip():
                value = " ".join(value.split())
                out[name] = value if len(value) <= max_chars else value[: max_chars - 3].rstrip() + "..."
        return out
    return {}


def _changes(before: ToolSet, after: ToolSet) -> list[DescriptionChange]:
    old = {t.name: t.description for t in before.tools}
    return [
        DescriptionChange(tool=t.name, before=old[t.name], after=t.description)
        for t in after.tools
        if t.description != old[t.name]
    ]
