"""Turn raw picks into the numbers people act on.

* **Confusion matrix** — rows are the tool that *should* have been called, columns
  the tool that *was* called. The diagonal is correct; everything else is a
  confusion. ``(none)`` is a real row and column: the no-tool questions live
  there, and so does the model declining to call anything.
* **Per-tool accuracy** — share of samples where the right tool was picked.
* **Stability** — average share of samples per question that agree with the
  majority pick. 1.0 means every repeat gave the same answer.
* **Flip rate** — share of a tool's questions where the repeats did *not* all
  agree. "Correct but shaky" shows up here even when accuracy is high.
* **Mutual confusion** for a pair (A, B) — (A→B + B→A) / (all picks for A and B).
  High values are the pairs whose descriptions need work.
* **Over-trigger rate** — share of no-tool samples where some tool was called.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from .bench import BenchRun
from .fileio import read_text, write_text

NONE = "(none)"
MAX_MATRIX_LABELS = 12  # above this many rows/columns the full matrix is unreadable


class ToolStats(BaseModel):
    tool: str
    questions: int
    samples: int
    correct: int
    accuracy: float
    stability: float
    flip_rate: float
    excluded: int = 0  # samples for this tool with no usable answer (not in the numbers above)
    first_steps: int = 0  # samples counted as right because they picked a sensible first step
    asked_user: int = 0  # samples counted as right because they asked the user for missing details
    args_checked: int = 0  # right picks whose arguments were reported and checked
    args_ok: int = 0  # ... of which the arguments matched the tool's schema


class PairStats(BaseModel):
    a: str
    b: str
    a_to_b: int
    b_to_a: int
    mutual_confusion: float


class Summary(BaseModel):
    provider: str
    generator: str
    samples_per_question: int
    split: str
    labels: list[str]  # tool names + NONE, in matrix order
    matrix: dict[str, dict[str, int]]  # expected -> picked -> count
    tools: dict[str, ToolStats]
    pairs: list[PairStats]  # sorted, most confused first
    overall_accuracy: float
    over_trigger_rate: float | None  # None when there were no no-tool questions
    usage: dict[str, int]
    # Samples with no usable answer (reason -> count), left out of every number above.
    excluded: dict[str, int] = Field(default_factory=dict)
    tracks_errors: bool = False  # see BenchRun.tracks_errors
    # "expected -> picked" -> count, for picks of a sensible first step (counted as right).
    first_steps: dict[str, int] = Field(default_factory=dict)
    # tool -> problem -> count, for right picks whose arguments did not match the schema.
    arg_problems: dict[str, dict[str, int]] = Field(default_factory=dict)
    # tool -> samples where the model asked the user for missing details (counted as right).
    asked_user: dict[str, int] = Field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        write_text(path, self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Summary:
        return cls.model_validate_json(read_text(path, legacy=True))


def _label(name: str | None) -> str:
    return NONE if name is None else name


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def summarize(run: BenchRun) -> Summary:
    labels = [*run.tool_names, NONE]

    matrix: dict[str, dict[str, int]] = {e: {p: 0 for p in labels} for e in labels}
    by_question: dict[str, list[str]] = defaultdict(list)
    expected_of: dict[str, str] = {}
    excluded: Counter[str] = Counter()
    excluded_for: Counter[str] = Counter()
    first_steps: Counter[str] = Counter()
    first_steps_for: Counter[str] = Counter()
    args_checked: Counter[str] = Counter()
    args_ok: Counter[str] = Counter()
    arg_problems: dict[str, Counter[str]] = defaultdict(Counter)
    asked_user: Counter[str] = Counter()
    for pick in run.picks:
        if pick.error:  # truncated / refused: no decision was made, so it is not a pick at all
            excluded[pick.error] += 1
            excluded_for[_label(pick.expected)] += 1
            continue
        exp, got = _label(pick.expected), _label(pick.picked)
        if getattr(pick, "asked_user", False):  # asked for a missing address or ID: a fair reply
            asked_user[exp] += 1
            got = exp
        elif pick.first_step:  # a sensible first step, e.g. looking someone up before emailing them
            first_steps[f"{exp} -> {got}"] += 1
            first_steps_for[exp] += 1
            got = exp
        elif got == exp and exp != NONE and pick.arguments is not None:
            args_checked[exp] += 1
            args_ok[exp] += not pick.arg_problems
            arg_problems[exp].update(pick.arg_problems)
        for name in (exp, got):
            if name not in matrix:  # a name outside the tool list, e.g. a hallucinated tool
                labels.append(name)
                for row in matrix.values():
                    row[name] = 0
                matrix[name] = {p: 0 for p in labels}
        matrix[exp][got] += 1
        by_question[pick.question_id].append(got)
        expected_of[pick.question_id] = exp

    tools: dict[str, ToolStats] = {}
    for name in run.tool_names:
        qids = [q for q, e in expected_of.items() if e == name]
        n_samples = sum(matrix[name].values())
        correct = matrix[name][name]
        majority_shares, flips = [], 0
        for q in qids:
            answers = by_question[q]
            top = Counter(answers).most_common(1)[0][1]
            majority_shares.append(top / len(answers))
            flips += top < len(answers)
        tools[name] = ToolStats(
            tool=name,
            questions=len(qids),
            samples=n_samples,
            correct=correct,
            accuracy=correct / n_samples if n_samples else 0.0,
            stability=sum(majority_shares) / len(majority_shares) if majority_shares else 0.0,
            flip_rate=flips / len(qids) if qids else 0.0,
            excluded=excluded_for[name],
            first_steps=first_steps_for[name],
            asked_user=asked_user[name],
            args_checked=args_checked[name],
            args_ok=args_ok[name],
        )

    pairs = []
    for a, b in combinations(run.tool_names, 2):
        a_to_b, b_to_a = matrix[a][b], matrix[b][a]
        total = sum(matrix[a].values()) + sum(matrix[b].values())
        pairs.append(
            PairStats(
                a=a, b=b, a_to_b=a_to_b, b_to_a=b_to_a,
                mutual_confusion=(a_to_b + b_to_a) / total if total else 0.0,
            )
        )
    pairs.sort(key=lambda p: (-p.mutual_confusion, p.a, p.b))

    tool_samples = sum(sum(matrix[t].values()) for t in run.tool_names)
    tool_correct = sum(matrix[t][t] for t in run.tool_names)
    none_samples = sum(matrix[NONE].values())
    over_trigger = (none_samples - matrix[NONE][NONE]) / none_samples if none_samples else None

    return Summary(
        provider=run.provider,
        generator=run.generator,
        samples_per_question=run.samples,
        split=run.split,
        labels=labels,
        matrix=matrix,
        tools=tools,
        pairs=pairs,
        overall_accuracy=tool_correct / tool_samples if tool_samples else 0.0,
        over_trigger_rate=over_trigger,
        usage=run.usage,
        excluded=dict(excluded),
        tracks_errors=run.tracks_errors,
        first_steps=dict(first_steps),
        arg_problems={tool: dict(problems) for tool, problems in arg_problems.items() if problems},
        asked_user=dict(asked_user),
    )


# --- printing ------------------------------------------------------------------------


def estimate_cost(usage: dict[str, int], price_in: float, price_out: float) -> float:
    """Cost in dollars, given prices per **million** tokens (as providers list them)."""
    return (
        usage.get("input_tokens", 0) * price_in + usage.get("output_tokens", 0) * price_out
    ) / 1_000_000


def print_summary(
    s: Summary,
    console: Console | None = None,
    max_pairs: int = 10,
    prices: tuple[float, float] | None = None,
    *,
    ascii_only: bool = False,
    full_matrix: bool | None = None,
) -> None:
    """Print the report. ``ascii_only`` draws tables, arrows and dots in plain ASCII.

    The CLI asks for that when output goes to a file or pipe: Windows PowerShell 5.1
    decodes redirected output with an old code page that garbles box-drawing characters.
    ``full_matrix`` None shows the confusion matrix only for up to 12 labels; larger tool
    sets get a list of their top confusions instead, which stays readable.
    """
    if full_matrix is None:
        full_matrix = len(s.labels) <= MAX_MATRIX_LABELS
    console = console or Console()
    pct = _pct
    arrow, dot = ("->", ".") if ascii_only else ("→", "·")
    table_box = box.ASCII if ascii_only else box.HEAVY_HEAD

    def show(table: Table) -> None:
        if ascii_only:  # rich would shorten long names with a "…"; wrap them instead
            for column in table.columns:
                column.overflow = "fold"
        console.print(table)

    cost = ""
    if prices:
        cost = f"  est. cost ${estimate_cost(s.usage, *prices):.4f}"
    console.print(
        f"[bold]{escape(s.provider)}[/bold]  split={s.split}  samples/question={s.samples_per_question}  "
        f"calls={s.usage.get('calls', 0)}  tokens={s.usage.get('input_tokens', 0)}in/"
        f"{s.usage.get('output_tokens', 0)}out{cost}"
    )
    if s.excluded:
        detail = ", ".join(f"{reason} {n}" for reason, n in sorted(s.excluded.items()))
        console.print(
            f"[yellow]{sum(s.excluded.values())} samples had no usable answer ({detail}); "
            "they are left out of every number below[/yellow]"
        )
    has_tool_data = any(st.samples for st in s.tools.values())
    overall = pct(s.overall_accuracy) if has_tool_data else "n/a"
    over = "n/a" if s.over_trigger_rate is None else pct(s.over_trigger_rate)
    console.print(f"overall accuracy {overall}   over-trigger rate {over}")
    if s.first_steps:
        steps = ", ".join(f"{escape(k.replace(' -> ', f' {arrow} '))} x{n}" for k, n in
                          sorted(s.first_steps.items(), key=lambda kv: -kv[1]))
        console.print(
            f"{sum(s.first_steps.values())} samples picked a sensible first step instead of the "
            f"expected tool, counted as right: {steps}", soft_wrap=True,
        )
    if s.asked_user:
        asked = ", ".join(f"{escape(tool)} x{n}" for tool, n in sorted(s.asked_user.items(), key=lambda kv: -kv[1]))
        console.print(
            f"{sum(s.asked_user.values())} samples asked the user for a missing detail instead of guessing, "
            f"counted as right: {asked}", soft_wrap=True,
        )
    console.print()

    if full_matrix:
        m = Table(title="Confusion matrix (rows: expected, columns: picked)", box=table_box)
        m.add_column("expected \\ picked", style="bold")
        for col in s.labels:
            m.add_column(escape(col), justify="right")
        for row in s.labels:
            cells = []
            for col in s.labels:
                n = s.matrix.get(row, {}).get(col, 0)
                if n == 0:
                    cells.append(f"[dim]{dot}[/dim]")
                elif row == col:
                    cells.append(f"[green]{n}[/green]")
                else:
                    cells.append(f"[red]{n}[/red]")
            m.add_row(escape(row), *cells)
        show(m)
    else:
        confusions = sorted(
            ((n, row, col) for row, cols in s.matrix.items() for col, n in cols.items() if n and row != col),
            key=lambda c: (-c[0], c[1], c[2]),
        )
        if confusions:
            c = Table(title=f"Top confusions ({len(s.labels) - 1} tools; --matrix shows the full matrix)",
                      box=table_box)
            for col in ("expected", "picked instead", "samples", "share of expected"):
                c.add_column(col, justify="right" if col in ("samples", "share of expected") else "left")
            for n, row, col in confusions[: max(max_pairs, 10)]:
                asked = sum(s.matrix.get(row, {}).values())
                c.add_row(escape(row), escape(col), str(n), pct(n / asked) if asked else "n/a")
            show(c)
        else:
            console.print(f"no confusions among {len(s.labels) - 1} tools\n")

    show_args = any(st.args_checked for st in s.tools.values())
    t = Table(title="Per tool", box=table_box)
    columns = ["tool", "questions", "accuracy", "stability", "flip rate"] + (["args ok"] if show_args else [])
    for col in columns:
        t.add_column(col, justify="right" if col != "tool" else "left")
    for st in s.tools.values():
        args = [pct(st.args_ok / st.args_checked) if st.args_checked else "n/a"] if show_args else []
        if st.samples:
            t.add_row(
                escape(st.tool), str(st.questions), pct(st.accuracy), pct(st.stability),
                pct(st.flip_rate), *args,
            )
        else:  # no data is not the same as 0% accurate
            t.add_row(escape(st.tool), str(st.questions), "n/a", "n/a", "n/a", *args)
    show(t)

    if s.arg_problems:
        a = Table(title="Argument problems (right tool, arguments not matching its schema)", box=table_box)
        for col in ("tool", "problem", "samples"):
            a.add_column(col, justify="right" if col == "samples" else "left")
        problems = sorted(((n, tool, problem) for tool, ps in s.arg_problems.items() for problem, n in ps.items()),
                          key=lambda x: (-x[0], x[1], x[2]))
        for n, tool, problem in problems[:10]:
            a.add_row(escape(tool), escape(problem), str(n))
        show(a)

    confused = [ps for ps in s.pairs if ps.a_to_b or ps.b_to_a]
    if confused:
        p = Table(title=f"Most confused pairs (top {max_pairs})", box=table_box)
        for col in ("A", "B", f"A{arrow}B", f"B{arrow}A", "mutual confusion"):
            p.add_column(col, justify="right" if col not in ("A", "B") else "left")
        for ps in confused[:max_pairs]:
            p.add_row(escape(ps.a), escape(ps.b), str(ps.a_to_b), str(ps.b_to_a), pct(ps.mutual_confusion))
        show(p)
    else:
        console.print("no tool pair was confused")
