"""The CI gate: did a change to the tool set make an existing tool worse?

Run the bench before the change (baseline) and after it (candidate), on the same
questions. For every tool present in both runs, compare accuracy and stability.
A drop past the threshold is a regression, and the build should fail.

With few samples per tool, chance alone moves those numbers a lot: one question
answered differently can mean a 12-point "drop". ``alpha`` sets how sure the gate
must be before it calls a drop a regression: a one-sided Fisher exact test asks how
likely a drop this large is if nothing really changed. Drops past the threshold that
chance could explain are kept as ``possible`` regressions (warnings), not failures.
The default ``alpha=1.0`` skips the test; the CLI uses 0.05.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from .report import Summary

# Accuracy and stability are ratios of small counts, so without a tolerance float noise
# decides drops that sit exactly on the threshold: 0.8 - 0.7 > 0.1 is True in floating
# point while 0.9 - 0.8 > 0.1 is False. A drop equal to the threshold always passes.
_EPSILON = 1e-9


class Regression(BaseModel):
    tool: str
    metric: str  # "accuracy", "stability" or "usable answers"
    before: float
    after: float
    # Chance of a drop at least this large if nothing really changed (Fisher exact test).
    p_value: float | None = None
    # How often each new tool was picked for this tool's questions in the candidate run.
    new_tool_picks: dict[str, int] = Field(default_factory=dict)

    @property
    def drop(self) -> float:
        return self.before - self.after

    def describe(self, new_tools: list[str], *, ascii_only: bool = False) -> str:
        cause = f"adding {', '.join(new_tools)} " if new_tools else ""
        arrow = "->" if ascii_only else "→"
        text = (
            f"{cause}made {self.tool} {self.drop * 100:.0f} points worse "
            f"on {self.metric} ({self.before * 100:.0f}% {arrow} {self.after * 100:.0f}%)"
        )
        if new_tools and self.new_tool_picks and not any(self.new_tool_picks.values()):
            text += f", though {', '.join(new_tools)} was never picked for {self.tool}'s questions"
        if self.p_value is not None:
            text += f" (chance: {self.p_value:.0%})"
        return text


class GateResult(BaseModel):
    regressions: list[Regression]
    new_tools: list[str]
    removed_tools: list[str]
    compared: list[str] = Field(default_factory=list)  # tools with data in both runs
    skipped: list[str] = Field(default_factory=list)  # in both runs, but no data in one of them
    # False when a run came from an earlier version, which recorded cut-off and refused
    # replies as "no tool called": usable answers cannot be compared then.
    usable_checked: bool = True
    # Drops past the threshold that chance could explain (only with alpha < 1): warnings.
    possible: list[Regression] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        # A gate that compared nothing must not pass: it usually means the wrong
        # baseline file, a renamed tool set or a mistyped --split.
        return bool(self.compared) and not self.regressions


def compare(
    baseline: Summary,
    candidate: Summary,
    *,
    max_accuracy_drop: float = 0.10,
    max_stability_drop: float = 0.10,
    alpha: float = 1.0,
) -> GateResult:
    """Find tools that got worse. ``alpha`` < 1 also requires the drop to be unlikely by chance."""
    before, after = set(baseline.tools), set(candidate.tools)
    new_tools = sorted(after - before)
    regressions: list[Regression] = []
    possible: list[Regression] = []
    compared: list[str] = []
    skipped: list[str] = []
    check_usable = baseline.tracks_errors and candidate.tracks_errors

    def check(name: str, metric: str, b: tuple[int, int], c: tuple[int, int], limit: float) -> None:
        """b and c are (good, total) counts; a regression if the share fell by more than limit."""
        b_share, c_share = b[0] / b[1], c[0] / c[1]
        if b_share - c_share <= limit + _EPSILON:
            return
        p = fisher_drop(b[0], b[1], c[0], c[1]) if alpha < 1 else None
        found = Regression(
            tool=name, metric=metric, before=b_share, after=c_share, p_value=p,
            new_tool_picks={t: candidate.matrix.get(name, {}).get(t, 0) for t in new_tools},
        )
        (regressions if p is None or p <= alpha else possible).append(found)

    for name in sorted(before & after):
        b, c = baseline.tools[name], candidate.tools[name]
        b_asked, c_asked = b.samples + b.excluded, c.samples + c.excluded
        if not b_asked or not c_asked:  # not asked about in one of the runs: nothing to compare
            skipped.append(name)
            continue
        compared.append(name)
        if check_usable:
            # Cut-off and refused replies are left out of accuracy, so check them on their
            # own: a model that stopped giving usable answers for a tool has regressed too.
            check(name, "usable answers", (b.samples, b_asked), (c.samples, c_asked), max_accuracy_drop)
            if b.samples and c.samples:
                check(name, "accuracy", (b.correct, b.samples), (c.correct, c.samples), max_accuracy_drop)
        else:
            # One run is from an earlier version, which counted cut-off and refused replies
            # as "no tool called" (so as wrong). Compare both runs on that basis.
            check(name, "accuracy", (b.correct, b_asked), (c.correct, c_asked), max_accuracy_drop)
        if b.samples and c.samples:
            # stability is a share of samples agreeing with their question's majority
            check(name, "stability", (round(b.stability * b.samples), b.samples),
                  (round(c.stability * c.samples), c.samples), max_stability_drop)
    return GateResult(
        regressions=regressions,
        new_tools=new_tools,
        removed_tools=sorted(before - after),
        compared=compared,
        skipped=skipped,
        usable_checked=check_usable,
        possible=possible,
    )


def fisher_drop(b_good: int, b_total: int, c_good: int, c_total: int) -> float:
    """One-sided Fisher exact test: P(candidate this low or lower | no real difference).

    Repeats of one question are not independent, so with several samples per question
    this is somewhat optimistic; the threshold check still has to fail first.
    """
    good, total = b_good + c_good, b_total + c_total
    denominator = math.comb(total, c_total)
    low = max(0, c_total - (total - good))
    return sum(
        math.comb(good, x) * math.comb(total - good, c_total - x) for x in range(low, c_good + 1)
    ) / denominator
