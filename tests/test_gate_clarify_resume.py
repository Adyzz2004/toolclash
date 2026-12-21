"""The gate's luck test, clarifying questions counted as right, and resuming a stopped run."""

import json
from types import SimpleNamespace

import pytest
from rich.console import Console
from typer.testing import CliRunner

from toolclash.bench import BenchAborted, BenchRun, Pick, run_bench
from toolclash.cli import app
from toolclash.gate import compare, fisher_drop
from toolclash.improve import _mistakes, compare_picks
from toolclash.models import Tool, ToolSet
from toolclash.providers import Choice, FakeProvider, ProviderError, Usage
from toolclash.questions import Question, QuestionSet, generate_questions, parse_request_items
from toolclash.report import print_summary, summarize

from .conftest import FIXTURES

runner = CliRunner()
TOOLS = ToolSet(tools=[Tool(name="send_email"), Tool(name="cancel_event"), Tool(name="notify_user")])


def _run(picks, tools=("send_email", "cancel_event"), provider="m", samples=2):
    return BenchRun(provider=provider, generator="g", samples=samples, split="all", tool_names=list(tools),
                    picks=picks, usage={"calls": len(picks)}, tracks_errors=True)


def _picks(tool, right, wrong, prefix="q", picked_instead=None):
    out = [Pick(question_id=f"{prefix}{i}", kind="direct", expected=tool, picked=tool, sample=0) for i in range(right)]
    out += [Pick(question_id=f"{prefix}w{i}", kind="direct", expected=tool, picked=picked_instead, sample=0)
            for i in range(wrong)]
    return out


# --- 1. the gate's luck test -------------------------------------------------------------------


def test_fisher_drop():
    assert fisher_drop(7, 8, 6, 8) == pytest.approx(0.5, abs=1e-9)  # 88% -> 75%: a coin flip
    assert fisher_drop(10, 10, 0, 10) < 1e-5  # 100% -> 0%: not chance
    assert fisher_drop(5, 10, 5, 10) > 0.5


def test_a_small_drop_on_few_samples_is_only_a_warning():
    """The big test's false alarm: 7/8 -> 6/8 on one shaky question, new tool never picked."""
    before = summarize(_run(_picks("send_email", 7, 1) + _picks("cancel_event", 8, 0, "c")))
    after = summarize(_run(_picks("send_email", 6, 2) + _picks("cancel_event", 8, 0, "c"),
                           tools=("send_email", "cancel_event", "notify_user")))
    strict = compare(before, after)
    assert not strict.passed  # the old behaviour, still the library default
    gate = compare(before, after, alpha=0.05)
    assert gate.passed and gate.regressions == []
    (warning,) = gate.possible
    assert (warning.tool, warning.metric) == ("send_email", "accuracy") and warning.p_value == pytest.approx(0.5)
    text = warning.describe(gate.new_tools)
    assert "never picked for send_email's questions" in text and "chance: 50%" in text


def test_a_big_drop_still_fails_the_gate():
    before = summarize(_run(_picks("send_email", 10, 0)))
    after = summarize(_run(_picks("send_email", 0, 10, picked_instead="notify_user"),
                           tools=("send_email", "cancel_event", "notify_user")))
    gate = compare(before, after, alpha=0.05)
    assert not gate.passed and gate.regressions[0].p_value < 0.001
    assert gate.regressions[0].new_tool_picks == {"notify_user": 10}
    assert "never picked" not in gate.regressions[0].describe(gate.new_tools)


def test_cli_compare_warns_on_chance_and_fails_on_strict(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _run(_picks("send_email", 7, 1)).save(a)
    _run(_picks("send_email", 6, 2)).save(b)
    ok = runner.invoke(app, ["compare", str(a), str(b)])
    out = " ".join(ok.output.split())
    assert ok.exit_code == 0 and "WARN" in out and "could be chance" in out and "PASS" in out
    assert runner.invoke(app, ["compare", str(a), str(b), "--strict"]).exit_code == 1


# --- 2. clarifying questions -------------------------------------------------------------------


class _Replies:
    """Answers each question text with a fixed (tool, text) reply."""

    name = "replies"

    def __init__(self, replies):
        self.replies, self.usage = replies, Usage()

    def choose_tool(self, question, tools):
        self.usage.add(1, 1)
        tool, text = self.replies[question]
        return Choice(tool=tool, text=text)

    def complete(self, prompt):
        raise AssertionError


def _questions(items):
    return QuestionSet(generator="hand", tool_names=TOOLS.names(), questions=[
        Question(id=f"q{i}", text=text, expected=expected, kind="direct", split="dev", ask_ok=ask_ok)
        for i, (text, expected, ask_ok) in enumerate(items)
    ])


def test_asking_for_a_missing_detail_counts_as_right_only_where_it_is_fair():
    qs = _questions([
        ("email the design team", "send_email", True),  # no address given: asking is fair
        ("cancel my dentist appt", "cancel_event", True),  # but this reply does not ask anything
        ("email bob@acme.com hi", "send_email", False),  # nothing missing: asking is a miss
    ])
    provider = _Replies({
        "email the design team": (None, "Sure, what's the design team's email address?"),
        "cancel my dentist appt": (None, "I can't do that."),
        "email bob@acme.com hi": (None, "Do you want me to send it now?"),
    })
    run = run_bench(TOOLS, qs, provider, samples=1)
    assert [p.asked_user for p in run.picks] == [True, False, False]
    s = summarize(run)
    assert s.asked_user == {"send_email": 1}
    assert s.tools["send_email"].accuracy == 0.5 and s.tools["cancel_event"].accuracy == 0.0
    assert _mistakes({p.question_id: "x" for p in run.picks}, run.picks)[0]["request"] == "x"
    assert len(_mistakes({p.question_id: "x" for p in run.picks}, run.picks)) == 2  # the fair ask is no mistake
    console = Console(record=True, width=200)
    print_summary(s, console)
    assert "1 samples asked the user for a missing detail" in console.export_text()


def test_improve_scores_a_fair_question_back_as_right():
    wrong = Pick(question_id="q0", kind="direct", expected="send_email", picked=None, sample=0)
    asked = wrong.model_copy(update={"asked_user": True})
    assert compare_picks([wrong], [asked]).better == 1


def test_providers_keep_the_text_reply_when_no_tool_is_called(toolset):
    pytest.importorskip("anthropic")
    pytest.importorskip("openai")
    from toolclash.providers import AnthropicProvider, OpenAIProvider

    class _Stub:
        def __init__(self, reply):
            self.reply = reply

        def create(self, **kwargs):
            return self.reply

    claude = AnthropicProvider("claude-haiku-5-5")
    claude.client = SimpleNamespace(base_url="stub", messages=_Stub(SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="Which address?")],
        stop_reason="end_turn", usage=SimpleNamespace(input_tokens=1, output_tokens=1))))
    assert claude.choose_tool("q", toolset).text == "Which address?"
    gpt = OpenAIProvider("m", api_key="test")
    gpt.client = SimpleNamespace(base_url="stub", chat=SimpleNamespace(completions=_Stub(SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
            tool_calls=None, content="Which address?", refusal=None))], usage=None))))
    assert gpt.choose_tool("q", toolset).text == "Which address?"


def test_the_generator_marks_requests_that_leave_out_a_detail():
    assert parse_request_items('[{"request": "a", "ask_ok": true}, {"request": "b", "ask_ok": "yes"}, "c"]') == [
        ("a", [], True), ("b", [], False), ("c", [], False)]

    class _Marker(FakeProvider):
        def complete(self, prompt):
            if '"task": "direct"' in prompt:
                assert "ask_ok" in prompt
                return json.dumps([{"request": "email the team", "also_ok": [], "ask_ok": True}])
            if '"task": "no_tool"' in prompt:
                return json.dumps([{"request": "what is 2+2", "ask_ok": True}])
            return super().complete(prompt)

    qs = generate_questions(TOOLS, _Marker(), per_tool=1, pairs=0, no_tool=1)
    assert all(q.ask_ok for q in qs.questions if q.expected)
    assert not any(q.ask_ok for q in qs.questions if q.expected is None)  # never for no-tool questions


def test_asking_is_not_fair_when_a_tool_could_look_the_detail_up():
    class _Lenient(FakeProvider):
        def complete(self, prompt):
            if '"task": "direct"' in prompt:
                return json.dumps([{"request": "email the team", "also_ok": ["notify_user"], "ask_ok": True}])
            return super().complete(prompt)

    qs = generate_questions(TOOLS, _Lenient(), per_tool=1, pairs=0, no_tool=0)
    with_lookup = [q for q in qs.questions if q.also_ok]
    assert len(with_lookup) == 2  # the lookup still counts as a sensible first step...
    assert not any(q.ask_ok for q in with_lookup)  # ...so asking instead does not count
    (own,) = [q for q in qs.questions if q.expected == "notify_user"]  # its own name is dropped from also_ok
    assert own.ask_ok


# --- 3. resuming a stopped run -----------------------------------------------------------------


class _Counting(FakeProvider):
    """The fake, but it can fail after a number of calls and records which questions it asked."""

    def __init__(self, fail_after=None):
        super().__init__()
        self.fail_after, self.asked = fail_after, []

    def choose_tool(self, question, tools):
        if self.fail_after is not None and len(self.asked) >= self.fail_after:
            raise ProviderError("fake: HTTP 429: rate_limit_error")
        self.asked.append(question)
        return super().choose_tool(question, tools)


def test_resume_asks_only_what_is_missing_and_merges_everything(toolset, questions):
    with pytest.raises(BenchAborted) as info:
        run_bench(toolset, questions, _Counting(fail_after=5), samples=2, split="all")
    partial = info.value.partial
    assert len(partial.picks) == 5
    second = _Counting()
    full = run_bench(toolset, questions, second, samples=2, split="all", resume=partial)
    total = 2 * len(questions.questions)
    assert len(second.asked) == total - 5  # nothing already paid for is asked again
    assert len(full.picks) == total and full.usage["calls"] == total
    assert full.picks[:5] == partial.picks
    order = [(q.id, i) for q in questions.questions for i in range(2)]
    assert [(p.question_id, p.sample) for p in full.picks] == order


@pytest.mark.parametrize(
    "change,match",
    [({"provider": "other"}, "made with other"), ({"samples": 3}, "3 times"), ({"split": "dev"}, "--split dev"),
     ({"tool_names": ["x"]}, "tool set")],
)
def test_resume_refuses_a_different_benchmark(toolset, questions, change, match):
    partial = BenchRun(provider="fake", generator="fake", samples=2, split="all", tool_names=toolset.names(),
                       picks=[], usage={}).model_copy(update=change)
    with pytest.raises(ValueError, match=match):
        run_bench(toolset, questions, FakeProvider(), samples=2, split="all", resume=partial)


def test_resume_refuses_answers_to_other_questions(toolset, questions):
    partial = BenchRun(provider="fake", generator="fake", samples=1, split="all", tool_names=toolset.names(),
                       picks=[Pick(question_id="not-here", kind="direct", expected="get_doc", picked="get_doc",
                                   sample=0)], usage={})
    with pytest.raises(ValueError, match="same questions file"):
        run_bench(toolset, questions, FakeProvider(), samples=1, split="all", resume=partial)


def test_cli_run_resume_after_a_failure(tmp_path, monkeypatch):
    tools = str(FIXTURES / "mcp_tools.json")
    q, out = tmp_path / "q.json", tmp_path / "run.json"
    assert runner.invoke(app, ["generate", tools, "-o", str(q)]).exit_code == 0
    failing = _Counting(fail_after=7)
    monkeypatch.setattr("toolclash.cli.get_provider", lambda spec: failing)
    assert runner.invoke(app, ["run", tools, str(q), "-o", str(out), "-n", "1", "--split", "all"]).exit_code == 1
    partial = tmp_path / "run.partial.json"
    assert len(BenchRun.load(partial).picks) == 7
    working = _Counting()
    monkeypatch.setattr("toolclash.cli.get_provider", lambda spec: working)
    result = runner.invoke(app, ["run", tools, str(q), "-o", str(out), "-n", "1", "--split", "all",
                                 "--resume", str(partial)])
    assert result.exit_code == 0, result.output
    assert "7 answers already paid for are kept" in " ".join(result.output.split())
    n = len(QuestionSet.load(q).questions)
    assert len(BenchRun.load(out).picks) == n and len(working.asked) == n - 7
