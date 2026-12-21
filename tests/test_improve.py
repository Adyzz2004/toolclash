"""The improve step: rewrite confused descriptions, keep them only if held-out questions improve."""

import json
import random

import pytest
from typer.testing import CliRunner

from toolclash.bench import Pick
from toolclash.cli import app
from toolclash.improve import (
    ImproveError,
    WriterError,
    _parse_descriptions,
    compare_picks,
    improve_descriptions,
)
from toolclash.loaders import load_tools, parse_tools, set_descriptions
from toolclash.models import Tool, ToolSet
from toolclash.providers import Choice, FakeProvider, IncompleteReply, Usage
from toolclash.questions import Question, QuestionSet

from .conftest import FIXTURES

runner = CliRunner()


def _words(text):
    return {w.strip(".,!?").lower() for w in text.split()}


class _DescriptionReader:
    """A stand-in model that picks the tool whose *description* shares most words with the request.

    Unlike the fake provider it ignores tool names, so a better description really
    changes its picks. No shared words: it calls no tool. ``noise`` adds random picks.
    """

    name = "reader"

    def __init__(self, noise=0.0, seed=0):
        self.usage, self.noise, self.rng = Usage(), noise, random.Random(seed)

    def choose_tool(self, question, tools):
        self.usage.add(10, 1)
        if self.rng.random() < self.noise:
            return Choice(tool=self.rng.choice([*tools.names(), None]))
        scores = {t.name: len(_words(question) & _words(t.description)) for t in tools.tools}
        best = max(scores.values())
        return Choice(tool=None if best == 0 else min(n for n, s in scores.items() if s == best))

    def complete(self, prompt):
        raise AssertionError("the bench model is not asked to write")


class _Writer:
    """A stand-in writer that returns a fixed reply (or raises it) and records its prompts."""

    name = "writer"

    def __init__(self, reply):
        self.reply, self.prompts, self.usage = reply, [], Usage()

    def complete(self, prompt):
        self.usage.add(100, 20)
        self.prompts.append(prompt)
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)

    def choose_tool(self, question, tools):
        raise AssertionError("the writer is not benched")


TOOLS = ToolSet(tools=[Tool(name="alpha", description="Does things."), Tool(name="beta", description="Does things.")])
GOOD_REWRITE = {"alpha": "Use to frobnicate things.", "beta": "Use to zorble things."}


def _questions(dev, heldout, no_tool=()):
    qs = []
    for split, items in (("dev", dev), ("heldout", heldout)):
        for i, (text, expected) in enumerate(items):
            qs.append(Question(id=f"{split}-{i}", text=text, expected=expected,
                               kind="direct" if expected else "no_tool", split=split))
    for i, text in enumerate(no_tool):
        qs.append(Question(id=f"none-{i}", text=text, expected=None, kind="no_tool", split="heldout"))
    return QuestionSet(generator="hand-written", tool_names=TOOLS.names(), questions=qs)


def _pairs(template, n):
    return [(template.format(word="frobnicate", i=i), "alpha") for i in range(n)] + [
        (template.format(word="zorble", i=i), "beta") for i in range(n)
    ]


QUESTIONS = _questions(dev=_pairs("please {word} report {i}", 2), heldout=_pairs("{word} file {i}", 3))


def test_a_rewrite_that_helps_on_held_out_questions_is_recommended():
    writer = _Writer(GOOD_REWRITE)
    result = improve_descriptions(TOOLS, QUESTIONS, _DescriptionReader(), writer, rounds=2, samples=1)
    assert result.recommended, result.reason
    assert result.descriptions == GOOD_REWRITE
    assert {c.tool for c in result.changes} == {"alpha", "beta"}
    assert (result.heldout_verdict.better, result.heldout_verdict.worse) == (6, 0)
    assert len(writer.prompts) == 1  # no mistakes left after round 1, so it stopped


def test_the_writer_sees_dev_mistakes_only():
    writer = _Writer(GOOD_REWRITE)
    improve_descriptions(TOOLS, QUESTIONS, _DescriptionReader(), writer, rounds=1, samples=1)
    prompt = writer.prompts[0]
    assert "please frobnicate report 0" in prompt
    assert "file" not in prompt.replace("profile", "")  # no held-out request text


def test_a_rewrite_that_only_learned_the_dev_questions_is_not_recommended():
    questions = _questions(dev=_pairs("please {word} report {i}", 2),
                           heldout=[("quux file", "alpha"), ("blarg file", "beta")] * 3)
    result = improve_descriptions(TOOLS, questions, _DescriptionReader(), _Writer(GOOD_REWRITE), samples=1)
    assert not result.recommended and "not clearly better" in result.reason


def test_a_rewrite_that_makes_a_tool_a_catch_all_is_not_recommended():
    """It helps tool questions, but the model now calls a tool when none is needed."""
    catch_all = {"alpha": "Use to frobnicate things.", "beta": "Use to zorble things, and for anything else."}
    # Many tool questions improve (16 better), so only the over-trigger guard can stop it.
    questions = _questions(dev=_pairs("please {word} report {i}", 2), heldout=_pairs("{word} file {i}", 8),
                           no_tool=["tell me anything else", "anything else today", "say anything else"])
    result = improve_descriptions(TOOLS, questions, _DescriptionReader(), _Writer(catch_all), samples=1)
    assert (result.heldout_verdict.better, result.heldout_verdict.worse) == (16, 3)
    assert not result.recommended and "need none" in result.reason
    assert result.best_heldout.over_trigger_rate == 1.0


def test_noise_alone_does_not_get_a_useless_rewrite_recommended():
    useless = {"alpha": "Does things. Really.", "beta": "Does things. Really."}  # no new words to route by
    questions = _questions(dev=_pairs("please {word} report {i}", 10), heldout=_pairs("{word} file {i}", 8))
    recommended = sum(
        improve_descriptions(TOOLS, questions, _DescriptionReader(noise=0.5, seed=s), _Writer(useless),
                             samples=3).recommended
        for s in range(60)
    )
    assert recommended <= 3  # the sign test lets luck through rarely; the old 'any gain' rule did often


def test_nothing_to_improve_stops_after_one_dev_run_without_asking_the_writer():
    tools = ToolSet(tools=[Tool(name="alpha", description="frobnicate"), Tool(name="beta", description="zorble")])
    writer = _Writer(GOOD_REWRITE)
    result = improve_descriptions(tools, QUESTIONS, _DescriptionReader(), writer, samples=1)
    assert not result.recommended and "nothing to improve" in result.reason
    assert writer.prompts == [] and result.baseline_heldout is None


@pytest.mark.parametrize("reply", ["Sorry, I can't.", {"alpha": "Does things.", "beta": "Does things."}])
def test_a_reply_with_no_new_descriptions_is_not_benched(reply):
    reader = _DescriptionReader()
    result = improve_descriptions(TOOLS, QUESTIONS, reader, _Writer(reply), rounds=2, samples=1)
    assert not result.recommended and result.changes == []
    assert [r.note for r in result.rounds] == ["the writer's reply had no new descriptions"] * 2
    assert reader.usage.calls == len(QUESTIONS.subset("dev"))  # only the first dev run


def test_a_cut_off_writer_reply_skips_the_round_instead_of_aborting():
    writer = _Writer(IncompleteReply("writer: the reply was truncated (stop_reason 'max_tokens') before it was complete"))
    result = improve_descriptions(TOOLS, QUESTIONS, _DescriptionReader(), writer, rounds=2, samples=1)
    assert not result.recommended and len(result.rounds) == 2 and "truncated" in result.rounds[0].note


def test_a_bug_in_the_writer_is_reported_with_its_cause():
    with pytest.raises(WriterError, match="KeyError") as info:
        improve_descriptions(TOOLS, QUESTIONS, _DescriptionReader(), _Writer(KeyError("content")), samples=1)
    assert isinstance(info.value.cause, KeyError)


def test_bad_question_files_are_refused():
    dev_only = _questions(dev=[("please frobnicate", "alpha")], heldout=[])
    with pytest.raises(ImproveError, match="held-out"):
        improve_descriptions(TOOLS, dev_only, _DescriptionReader(), _Writer(GOOD_REWRITE))
    duplicated = QUESTIONS.model_copy(deep=True)
    duplicated.questions[-1].id = duplicated.questions[0].id  # a dev id reused by a held-out question
    with pytest.raises(ImproveError, match="duplicate"):
        improve_descriptions(TOOLS, duplicated, _DescriptionReader(), _Writer(GOOD_REWRITE))


def _pick(qid, expected, picked, error=None):
    return Pick(question_id=qid, kind="direct", expected=expected, picked=picked, sample=0, error=error)


def test_compare_picks_counts_questions_not_samples():
    before = [_pick("a", "x", "y"), _pick("a", "x", "y"), _pick("b", "x", "x"), _pick("c", None, "x")]
    after = [_pick("a", "x", "x"), _pick("a", "x", "y"), _pick("b", "x", "x"), _pick("c", None, None),
             _pick("d", "x", "x")]
    v = compare_picks(before, after)
    assert (v.better, v.worse) == (2, 0) and v.p_value == 0.25  # a: 0 -> 1/2, c: over-trigger fixed
    assert compare_picks([_pick("a", "x", "x")], [_pick("a", "x", None, error="truncated")]).better == 0


@pytest.mark.parametrize(
    "reply,expected",
    [
        ('```json\n{"alpha": "A", "beta": "B"}\n```', {"alpha": "A", "beta": "B"}),
        ('Note: I kept {placeholders} out.\n{"alpha": "A"}\nDone {ok}', {"alpha": "A"}),
        ('```text\nfirst\n```\n```json\n{"alpha": "A"}\n```', {"alpha": "A"}),
        ('{"alpha": "A", "gamma": "not asked for"}', {"alpha": "A"}),
        ('{"alpha": "  spaced\\n out  "}', {"alpha": "spaced out"}),
        ('{"alpha": ""}', {}),
        ('{"alpha": 3}', {}),
        ('["not", "an", "object"]', {}),
        ("no json here", {}),
    ],
)
def test_parse_descriptions(reply, expected):
    assert _parse_descriptions(reply, ["alpha", "beta"], max_chars=500) == expected


def test_too_long_descriptions_are_cut_to_the_limit():
    out = _parse_descriptions(json.dumps({"alpha": "x" * 900}), ["alpha"], max_chars=100)
    assert len(out["alpha"]) == 100 and out["alpha"].endswith("...")


@pytest.mark.parametrize("name", ["mcp_tools.json", "openai_tools.json", "anthropic_tools.json"])
def test_set_descriptions_keeps_the_file_format_and_everything_else(name):
    raw = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    new = set_descriptions(raw, {"get_doc": "Read one page by its id."})
    assert new != raw and raw == json.loads((FIXTURES / name).read_text(encoding="utf-8"))  # input untouched
    before, after = parse_tools(raw), parse_tools(new)
    assert after.source_format == before.source_format
    assert after.get("get_doc").description == "Read one page by its id."
    for b, a in zip(before.tools, after.tools):
        assert a.parameters == b.parameters and (a.name == "get_doc" or a.description == b.description)


def test_set_descriptions_keeps_extra_mcp_fields():
    raw = {"result": {"tools": [{"name": "x", "title": "X", "annotations": {"readOnlyHint": True},
                                 "description": "old", "inputSchema": {"type": "object"}}]}}
    assert set_descriptions(raw, {"x": "new"}) == {
        "result": {"tools": [{"name": "x", "title": "X", "annotations": {"readOnlyHint": True},
                              "description": "new", "inputSchema": {"type": "object"}}]}}


def test_fake_writer_runs_end_to_end():
    reply = json.loads(FakeProvider().complete(
        '<request>{"task": "improve", "tools": [{"name": "get_doc", "description": "Old."}], '
        '"rewrite": ["get_doc"]}</request>'))
    assert reply == {"get_doc": "Old. Use this tool to get doc."}


def _write_tools(path):
    path.write_text(json.dumps({"tools": [
        {"name": "alpha", "description": "Does things.", "annotations": {"readOnlyHint": True},
         "inputSchema": {"type": "object"}},
        {"name": "beta", "description": "Does things.", "inputSchema": {"type": "object"}},
    ]}), encoding="utf-8")


def _cli_setup(tmp_path, monkeypatch):
    tools, q = tmp_path / "tools.json", tmp_path / "q.json"
    _write_tools(tools)
    QUESTIONS.save(q)
    providers = {"reader": _DescriptionReader(), "writer": _Writer(GOOD_REWRITE)}
    monkeypatch.setattr("toolclash.cli.get_provider", lambda spec: providers[spec])
    return tools, q


def test_cli_writes_the_improved_file_in_the_original_format(tmp_path, monkeypatch):
    tools, q = _cli_setup(tmp_path, monkeypatch)
    out, report = tmp_path / "better.json", tmp_path / "r.json"
    original = tools.read_text(encoding="utf-8")
    result = runner.invoke(app, ["improve", str(tools), str(q), "-o", str(out), "-p", "reader", "-w", "writer",
                                 "-n", "1", "--json", str(report)])
    assert result.exit_code == 0, result.output
    assert "RECOMMENDED" in result.output and tools.read_text(encoding="utf-8") == original
    improved = load_tools(out)
    assert [t.description for t in improved.tools] == [GOOD_REWRITE["alpha"], GOOD_REWRITE["beta"]]
    assert json.loads(out.read_text(encoding="utf-8"))["tools"][0]["annotations"] == {"readOnlyHint": True}
    assert json.loads(report.read_text(encoding="utf-8"))["recommended"] is True


def test_cli_writes_nothing_when_not_recommended(tmp_path):
    q, out = tmp_path / "q.json", tmp_path / "better.json"
    assert runner.invoke(app, ["generate", str(FIXTURES / "mcp_tools.json"), "-o", str(q)]).exit_code == 0
    result = runner.invoke(app, ["improve", str(FIXTURES / "mcp_tools.json"), str(q), "-o", str(out), "-n", "1"])
    assert result.exit_code == 0, result.output
    assert "nothing to improve" in result.output and not out.exists()


@pytest.mark.parametrize("which", ["-o tools", "-o questions", "--json tools", "--json questions", "--json -o"])
def test_cli_never_overwrites_its_inputs(tmp_path, monkeypatch, which):
    tools, q = _cli_setup(tmp_path, monkeypatch)
    before = (tools.read_bytes(), q.read_bytes())
    flag, target = which.split()
    paths = {"tools": str(tools).upper() if str(tools).upper() != str(tools) else str(tools),
             "questions": str(q), "-o": str(tmp_path / "better.json")}
    args = ["improve", str(tools), str(q), "-p", "reader", "-w", "writer", "-n", "1"]
    args += ["-o", paths["-o"] if flag == "--json" else paths[target]]
    if flag == "--json":
        args += ["--json", paths[target]]
    result = runner.invoke(app, args)
    assert result.exit_code == 1, result.output
    assert (tools.read_bytes(), q.read_bytes()) == before
