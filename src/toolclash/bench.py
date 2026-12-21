"""The bench runner: ask the model which tool it would call, many times, and record it.

Each question is asked ``samples`` times. One answer tells you whether the model
was right; several answers tell you whether it was *sure*. A tool that is picked
correctly 4 times out of 5 is a problem waiting to happen, and only repeated
sampling reveals it.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .argcheck import argument_problems
from .fileio import read_text, write_text
from .models import ToolSet
from .providers import Provider, ProviderError
from .questions import Kind, Question, QuestionSet

SPLITS = ("dev", "heldout", "all")


class Pick(BaseModel):
    question_id: str
    kind: Kind
    expected: str | None
    picked: str | None
    sample: int
    # Set when the reply had no usable answer ("truncated", "refused"); see providers.Choice.
    # Such samples are left out of every score instead of counting as "called no tool".
    error: str | None = None
    # The picked tool is not the expected one but a sensible FIRST step for this request
    # (Question.also_ok), e.g. looking a person up before emailing them. Counted as right.
    first_step: bool = False
    # What the model passed to the tool, and what is wrong with it against the tool's schema.
    arguments: dict[str, Any] | str | None = None
    arg_problems: list[str] = Field(default_factory=list)
    # No tool called, but the request lacked something the tool needs (Question.ask_ok) and
    # the model asked the user for it. A reasonable reply, counted as right.
    asked_user: bool = False


class BenchRun(BaseModel):
    """Everything the report needs. Saved to JSON so reports can be re-run offline."""

    provider: str
    generator: str
    samples: int
    split: str
    tool_names: list[str]
    picks: list[Pick]
    usage: dict[str, int]
    # True when cut-off and refused replies are marked with Pick.error. Runs saved by
    # earlier versions lack the field: they recorded those replies as "no tool called".
    tracks_errors: bool = False

    def save(self, path: str | Path) -> None:
        write_text(path, self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: str | Path) -> BenchRun:
        return cls.model_validate_json(read_text(path, legacy=True))


class BenchAborted(RuntimeError):
    """The run stopped part way because the provider raised an error.

    ``partial`` holds every pick made before the failure, so the calls already paid
    for are not lost; ``cause`` is the provider's exception (a ``ProviderError`` for
    API problems). Ctrl-C is not turned into this: the ``KeyboardInterrupt`` is
    re-raised as is, with the partial run attached as its ``partial`` attribute.
    """

    def __init__(self, partial: BenchRun, cause: Exception):
        reason = str(cause) if isinstance(cause, ProviderError) else f"{type(cause).__name__}: {cause}"
        super().__init__(reason)
        self.partial = partial
        self.cause = cause


ProgressFn = Callable[[int, int], None]  # (done, total)


def run_bench(
    tools: ToolSet,
    questions: QuestionSet,
    provider: Provider,
    *,
    samples: int = 5,
    split: str = "dev",
    progress: ProgressFn | None = None,
    concurrency: int = 1,
    resume: BenchRun | None = None,
) -> BenchRun:
    """Ask every question ``samples`` times. ``concurrency`` > 1 sends that many at once.

    ``resume`` is a partial run of the same benchmark (from ``BenchAborted.partial`` or a
    saved ``run.partial.json``): its picks are kept and only the missing ones are asked.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, got {concurrency}")
    names = set(tools.names())
    mentioned = set(questions.tool_names)
    for q in questions.questions:
        mentioned.update(t for t in (q.expected, q.distractor) if t is not None)
    if mentioned - names:
        raise ValueError(f"questions mention tools not in the tool set: {sorted(mentioned - names)}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of: {', '.join(SPLITS)}")
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")

    selected = questions.subset(split)
    if not selected:
        raise ValueError(f"the questions file has no questions in the {split!r} split")

    tasks = [(q, i) for q in selected for i in range(samples)]
    results: dict[int, Pick] = {}  # task index -> pick, so picks keep question order
    earlier_usage: dict[str, int] = {}
    if resume is not None:
        _check_resumable(resume, provider.name, samples, split, tools.names())
        index_of = {(q.id, i): index for index, (q, i) in enumerate(tasks)}
        for pick in resume.picks:
            index = index_of.get((pick.question_id, pick.sample))
            if index is None:
                raise ValueError(
                    f"the partial run has an answer for question {pick.question_id!r} (sample {pick.sample}), "
                    "which this questions file does not ask; resume with the same questions file"
                )
            results[index] = pick
        earlier_usage = resume.usage
    pending = [index for index in range(len(tasks)) if index not in results]

    def result() -> BenchRun:
        new_usage = provider.usage.as_dict()
        return BenchRun(
            provider=provider.name,
            generator=questions.generator,
            samples=samples,
            split=split,
            tool_names=tools.names(),
            picks=[results[i] for i in sorted(results)],
            usage={k: earlier_usage.get(k, 0) + new_usage.get(k, 0) for k in {*earlier_usage, *new_usage}},
            tracks_errors=True,
        )

    def ask(task: tuple[Question, int]) -> Pick:
        q, sample = task
        choice = provider.choose_tool(q.text, tools)
        picked, args = choice.tool, getattr(choice, "arguments", None)
        checkable = picked in names and args is not None
        reply = getattr(choice, "text", None)
        asked = picked is None and q.ask_ok and isinstance(reply, str) and "?" in reply
        return Pick(
            question_id=q.id, kind=q.kind, expected=q.expected, picked=picked, sample=sample,
            error=getattr(choice, "error", None),
            first_step=picked is not None and picked != q.expected and picked in q.also_ok,
            arguments=args,
            arg_problems=argument_problems(args, tools.get(picked).parameters) if checkable else [],
            asked_user=asked and not getattr(choice, "error", None),
        )

    def tick() -> None:
        if progress:
            progress(len(results), len(tasks))

    try:
        if concurrency == 1:
            for index in pending:
                results[index] = ask(tasks[index])
                tick()
        else:
            pool = ThreadPoolExecutor(max_workers=concurrency)
            futures = {pool.submit(ask, tasks[index]): index for index in pending}
            try:
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
                    tick()
            finally:  # on an error: stop what has not started, keep what has finished
                pool.shutdown(wait=True, cancel_futures=True)
                for future, index in futures.items():
                    if index not in results and future.done() and not future.cancelled() \
                            and future.exception() is None:
                        results[index] = future.result()
    except KeyboardInterrupt as e:
        e.partial = result()  # type: ignore[attr-defined]
        raise
    except Exception as e:
        raise BenchAborted(result(), e) from e

    return result()


def _check_resumable(partial: BenchRun, provider: str, samples: int, split: str, tool_names: list[str]) -> None:
    """A partial run can only be continued with the same model, samples, split and tools."""
    problems = []
    if partial.provider != provider:
        problems.append(f"it was made with {partial.provider}, not {provider}")
    if partial.samples != samples:
        problems.append(f"it asked each question {partial.samples} times, not {samples} (-n)")
    if partial.split != split:
        problems.append(f"it used --split {partial.split}, not {split}")
    if partial.tool_names != tool_names:
        problems.append("its tool set is different")
    if problems:
        raise ValueError("cannot resume that run: " + "; ".join(problems))
