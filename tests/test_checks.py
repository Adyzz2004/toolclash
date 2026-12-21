"""Argument checks, reasonable first steps, messier questions, concurrency, prompts, big reports."""

import json
import threading
import time
from types import SimpleNamespace

import pytest
from rich.console import Console
from typer.testing import CliRunner

from toolclash.argcheck import argument_problems
from toolclash.bench import BenchAborted, Pick, run_bench
from toolclash.cli import app
from toolclash.improve import _mistakes, compare_picks
from toolclash.models import Tool, ToolSet
from toolclash.providers import Choice, FakeProvider, ProviderError, Usage, _json_arguments
from toolclash.questions import (
    Question,
    QuestionSet,
    _ambiguous_prompt,
    _direct_prompt,
    generate_questions,
    parse_requests,
)
from toolclash.report import print_summary, summarize

from .conftest import FIXTURES
from .test_bench_report_gate import _run

runner = CliRunner()
SCHEMA = {
    "type": "object",
    "properties": {
        "to": {"type": "array"}, "count": {"type": "integer"}, "mode": {"type": "string", "enum": ["a", "b"]},
        "note": {"type": ["string", "null"]},
    },
    "required": ["to"],
}


# --- argument checks ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments,problems",
    [
        ({"to": ["x"]}, []),
        ({"to": ["x"], "count": 3, "mode": "a", "note": None}, []),
        ({}, ["missing required 'to'"]),
        ({"to": "x"}, ["'to' should be array, got str"]),
        ({"to": [], "count": True}, ["'count' should be integer, got bool"]),
        ({"to": [], "mode": "c"}, ["'mode' must be one of ['a', 'b'], got 'c'"]),
        ({"to": [], "extra": 1}, []),  # extra fields are fine unless the schema forbids them
        ("{not json", ["arguments are not a JSON object"]),
        (None, []),  # not reported: nothing to check
    ],
)
def test_argument_problems(arguments, problems):
    assert argument_problems(arguments, SCHEMA) == problems


def test_extra_fields_are_flagged_when_the_schema_forbids_them():
    assert argument_problems({"to": [], "x": 1}, {**SCHEMA, "additionalProperties": False}) == [
        "unknown argument 'x'"]


def test_openai_arguments_are_read_from_their_json_string():
    assert _json_arguments('{"to": ["x"]}') == {"to": ["x"]}
    assert _json_arguments("{not json") == "{not json"
    assert _json_arguments(None) is None


def test_anthropic_and_openai_choices_carry_the_arguments(toolset):
    pytest.importorskip("anthropic")
    pytest.importorskip("openai")
    from toolclash.providers import AnthropicProvider, OpenAIProvider

    class _Stub:
        def __init__(self, reply):
            self.reply = reply

        def create(self, **kwargs):
            return self.reply

    claude = AnthropicProvider("claude-haiku-5-5")
    block = SimpleNamespace(type="tool_use", name="search_docs", input={"query": "vpn"})
    claude.client = SimpleNamespace(base_url="stub", messages=_Stub(SimpleNamespace(
        content=[block], stop_reason="tool_use", usage=SimpleNamespace(input_tokens=1, output_tokens=1))))
    assert claude.choose_tool("q", toolset).arguments == {"query": "vpn"}

    gpt = OpenAIProvider("m", api_key="test")
    call = SimpleNamespace(function=SimpleNamespace(name="search_docs", arguments='{"query": "vpn"}'))
    gpt.client = SimpleNamespace(base_url="stub", chat=SimpleNamespace(completions=_Stub(SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="tool_calls", message=SimpleNamespace(tool_calls=[call]))],
        usage=None))))
    assert gpt.choose_tool("q", toolset).arguments == {"query": "vpn"}


# --- bench: arguments, first steps, concurrency ----------------------------------------------


TOOLS = ToolSet(tools=[
    Tool(name="send_email", parameters={"type": "object", "properties": {"to": {"type": "array"}},
                                        "required": ["to"]}),
    Tool(name="lookup_user", parameters={"type": "object", "properties": {"name": {"type": "string"}},
                                         "required": ["name"]}),
])


class _Scripted:
    """Answers by question text: {text: (tool, arguments)}. Optional delay, to test concurrency."""

    name = "scripted"

    def __init__(self, answers, delay=0.0, fail_on=None):
        self.answers, self.delay, self.fail_on, self.usage = answers, delay, fail_on, Usage()
        self.threads = set()

    def choose_tool(self, question, tools):
        self.threads.add(threading.get_ident())
        time.sleep(self.delay)
        self.usage.add(1, 1)
        if question == self.fail_on:
            raise ProviderError("scripted: HTTP 500: boom")
        tool, args = self.answers[question]
        return Choice(tool=tool, arguments=args)

    def complete(self, prompt):
        raise AssertionError


def _questions(items):
    return QuestionSet(generator="hand", tool_names=TOOLS.names(), questions=[
        Question(id=f"q{i}", text=text, expected=expected, kind="direct", split="dev", also_ok=also_ok)
        for i, (text, expected, also_ok) in enumerate(items)
    ])


def test_bench_records_argument_problems_and_first_steps():
    qs = _questions([("email dana", "send_email", ["lookup_user"]), ("email bob", "send_email", []),
                     ("mail sam", "send_email", [])])
    provider = _Scripted({"email dana": ("lookup_user", {"name": "Dana"}), "email bob": ("send_email", {"to": "bob"}),
                          "mail sam": ("send_email", {"to": ["sam"]})})
    run = run_bench(TOOLS, qs, provider, samples=1)
    dana, bob, sam = run.picks
    assert dana.first_step and not bob.first_step
    assert bob.arg_problems == ["'to' should be array, got str"] and sam.arg_problems == []
    s = summarize(run)
    assert s.tools["send_email"].accuracy == 1.0  # the first step counts as right
    assert s.first_steps == {"send_email -> lookup_user": 1} and s.tools["send_email"].first_steps == 1
    assert (s.tools["send_email"].args_checked, s.tools["send_email"].args_ok) == (2, 1)
    assert s.arg_problems == {"send_email": {"'to' should be array, got str": 1}}
    assert s.pairs[0].a_to_b == s.pairs[0].b_to_a == 0  # a first step is not a confusion


def test_first_steps_are_not_mistakes_for_improve():
    pick = Pick(question_id="q0", kind="direct", expected="send_email", picked="lookup_user", sample=0,
                first_step=True)
    assert _mistakes({"q0": "email dana"}, [pick]) == []
    wrong = pick.model_copy(update={"first_step": False})
    assert compare_picks([wrong], [pick]).better == 1


def test_concurrency_gives_the_same_picks_in_the_same_order_faster():
    items = [(f"mail person {i}", "send_email", []) for i in range(12)]
    answers = {text: ("send_email", {"to": ["x"]}) for text, _, _ in items}
    qs = _questions(items)
    sequential = run_bench(TOOLS, qs, _Scripted(answers), samples=2)
    fast_provider = _Scripted(answers, delay=0.05)
    start = time.perf_counter()
    parallel = run_bench(TOOLS, qs, fast_provider, samples=2, concurrency=8)
    assert time.perf_counter() - start < 24 * 0.05  # well under the sequential time
    assert len(fast_provider.threads) > 1
    assert [(p.question_id, p.sample) for p in parallel.picks] == [(p.question_id, p.sample) for p in sequential.picks]
    assert parallel.usage["calls"] == 24


def test_concurrency_keeps_finished_picks_when_one_call_fails():
    items = [(f"mail person {i}", "send_email", []) for i in range(10)]
    answers = {text: ("send_email", {"to": ["x"]}) for text, _, _ in items}
    with pytest.raises(BenchAborted) as info:
        run_bench(TOOLS, _questions(items), _Scripted(answers, delay=0.01, fail_on="mail person 5"),
                  samples=1, concurrency=3)
    assert 0 < len(info.value.partial.picks) < 10
    assert "mail person 5" not in {p.question_id for p in info.value.partial.picks}


def test_usage_counts_are_exact_across_threads():
    usage = Usage()
    threads = [threading.Thread(target=lambda: [usage.add(1, 2) for _ in range(1000)]) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert usage.as_dict() == {"calls": 8000, "input_tokens": 8000, "output_tokens": 16000}


def test_bad_concurrency_is_refused(toolset, questions):
    with pytest.raises(ValueError, match="concurrency"):
        run_bench(toolset, questions, FakeProvider(), concurrency=0)


# --- questions: messier wording and first steps -----------------------------------------------


def test_prompts_ask_for_messy_wording_and_first_steps_without_showing_descriptions(toolset):
    tool = toolset.get("send_slack_message")
    prompt = _direct_prompt(tool, 3, toolset, messy=True)
    assert "typo" in prompt and "also_ok" in prompt and "create_ticket" in prompt
    assert tool.description not in prompt and toolset.get("create_ticket").description not in prompt
    clean = _direct_prompt(tool, 3)
    assert "typo" not in clean and "also_ok" not in clean  # the old prompt is unchanged
    assert "also_ok" in _ambiguous_prompt(tool, toolset.get("get_doc"), 2, toolset)


@pytest.mark.parametrize(
    "reply,expected",
    [
        ('["a", "b"]', [("a", []), ("b", [])]),
        ('[{"request": "a", "also_ok": ["x"]}, {"request": "b"}]', [("a", ["x"]), ("b", [])]),
        ('Sure [1]:\n```json\n[{"request": "a", "also_ok": "x"}]\n```', [("a", [])]),
        ('[{"text": "no request key"}, 3, ""]', []),
    ],
)
def test_parse_requests(reply, expected):
    assert parse_requests(reply) == expected


class _Labeller(FakeProvider):
    """Writes each requested question as an object with also_ok labels, some of them bad."""

    def complete(self, prompt):
        if '"task": "direct"' in prompt:
            n = json.loads(prompt.split("<request>")[1].split("</request>")[0])["n"]
            return json.dumps([{"request": f"q{i}", "also_ok": ["lookup_user", "send_email", "nope", "lookup_user"]}
                               for i in range(n)])
        return super().complete(prompt)


def test_also_ok_labels_are_cleaned():
    qs = generate_questions(TOOLS, _Labeller(), per_tool=1, pairs=0, no_tool=0)
    by_tool = {q.expected: q.also_ok for q in qs.questions}
    assert by_tool == {"send_email": ["lookup_user"], "lookup_user": ["send_email"]}  # no self, unknown or dupes


# --- reports for big tool sets -----------------------------------------------------------------


def _big_run():
    names = [f"tool_{i:02d}" for i in range(15)]
    picks = [Pick(question_id=f"q{n}", kind="direct", expected=n, picked=n, sample=0) for n in names]
    picks.append(Pick(question_id="qx", kind="direct", expected="tool_00", picked="tool_01", sample=0))
    return _run(picks, tools=names)


def _printed(summary, **options):
    console = Console(record=True, width=200)
    print_summary(summary, console, **options)
    return console.export_text()


def test_big_tool_sets_get_a_top_confusions_list_instead_of_the_matrix():
    out = _printed(summarize(_big_run()))
    assert "Top confusions" in out and "Confusion matrix" not in out
    assert "tool_00" in out and "tool_01" in out
    assert "Confusion matrix" in _printed(summarize(_big_run()), full_matrix=True)


def test_small_tool_sets_still_show_the_matrix_and_no_empty_pair_table():
    s = summarize(_run([Pick(question_id="a1", kind="direct", expected="a", picked="a", sample=0)]))
    out = _printed(s)
    assert "Confusion matrix" in out and "no tool pair was confused" in out


# --- CLI options -----------------------------------------------------------------------------------


_SEEN_PROMPTS: list[str] = []


class _PromptCatcher(FakeProvider):
    system_prompt = "default"

    def choose_tool(self, question, tools):
        _SEEN_PROMPTS.append(self.system_prompt)
        return super().choose_tool(question, tools)


def test_cli_uses_your_system_prompt_and_concurrency(tmp_path, monkeypatch):
    tools = str(FIXTURES / "mcp_tools.json")
    q, out, prompt = tmp_path / "q.json", tmp_path / "run.json", tmp_path / "prompt.txt"
    assert runner.invoke(app, ["generate", tools, "-o", str(q)]).exit_code == 0
    prompt.write_text("You are Acme's support agent.\n", encoding="utf-8")
    _SEEN_PROMPTS.clear()
    monkeypatch.setattr("toolclash.cli.get_provider", lambda spec: _PromptCatcher())
    result = runner.invoke(app, ["run", tools, str(q), "-o", str(out), "-n", "1", "--split", "all",
                                 "--system-prompt", str(prompt), "--concurrency", "4"])
    assert result.exit_code == 0, result.output
    assert set(_SEEN_PROMPTS) == {"You are Acme's support agent."}
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n", encoding="utf-8")
    bad = runner.invoke(app, ["run", tools, str(q), "-o", str(out), "--system-prompt", str(empty)])
    assert bad.exit_code == 1 and "empty" in bad.output


def test_cli_generate_clean_and_usage(tmp_path, monkeypatch):
    seen = {}

    def fake_generate(*args, **kwargs):
        seen.update(kwargs)
        return QuestionSet(generator="fake", tool_names=[], questions=[
            Question(id="x", text="t", expected=None, kind="no_tool", split="dev")])

    monkeypatch.setattr("toolclash.cli.generate_questions", fake_generate)
    result = runner.invoke(app, ["generate", str(FIXTURES / "mcp_tools.json"), "-o", str(tmp_path / "q.json"),
                                 "--clean"])
    assert result.exit_code == 0 and seen["messy"] is False and "tokens=" in result.output
