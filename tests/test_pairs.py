"""Choosing the tricky pairs for ambiguous questions: by meaning (the model) or by names."""

import json

import pytest
from typer.testing import CliRunner

from toolclash.cli import app
from toolclash.models import Tool, ToolSet
from toolclash.providers import FakeProvider, Usage
from toolclash.questions import confusable_pairs, generate_questions, parse_pairs, similar_pairs

from .conftest import FIXTURES

runner = CliRunner()

TOOLS = ToolSet(tools=[
    Tool(name="create_event", description="Create a calendar event."),
    Tool(name="schedule_meeting", description="Schedule a meeting."),
    Tool(name="create_task", description="Create a task."),
    Tool(name="create_ticket", description="Create a ticket."),
])


class _Picker(FakeProvider):
    """Writes questions like the fake, but answers the pairs request with a fixed reply."""

    def __init__(self, reply):
        super().__init__()
        self.reply, self.pair_prompts = reply, []

    def complete(self, prompt):
        if '"task": "pairs"' in prompt:
            self.usage.add(1, 1)
            self.pair_prompts.append(prompt)
            return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return super().complete(prompt)


def _names(pairs):
    return [(a.name, b.name) for a, b in pairs]


def test_the_model_can_pick_look_alikes_whose_names_share_no_words():
    picker = _Picker([["create_event", "schedule_meeting"], ["create_task", "create_ticket"]])
    assert _names(confusable_pairs(TOOLS, picker, 2)) == [
        ("create_event", "schedule_meeting"), ("create_task", "create_ticket")]
    # name overlap alone never puts create_event next to schedule_meeting first
    assert ("create_event", "schedule_meeting") not in _names(similar_pairs(TOOLS, 2))


def test_the_pairs_prompt_shows_names_and_schemas_but_never_descriptions():
    picker = _Picker([["create_event", "schedule_meeting"]])
    confusable_pairs(TOOLS, picker, 1)
    prompt = picker.pair_prompts[0]
    assert "schedule_meeting" in prompt and "Schedule a meeting." not in prompt


def test_bad_pairs_are_dropped_and_the_rest_filled_by_name_overlap():
    reply = [["create_event", "create_event"], ["create_event", "nope"], ["create_task", "create_ticket"],
             ["create_ticket", "create_task"], "not a pair", ["a", "b", "c"]]
    chosen = _names(confusable_pairs(TOOLS, _Picker(reply), 3))
    assert chosen[0] == ("create_task", "create_ticket") and len(chosen) == len(set(map(frozenset, chosen))) == 3


@pytest.mark.parametrize("reply", ["I can't help with that.", "[]", '{"pairs": 3}'])
def test_an_unusable_reply_falls_back_to_name_overlap(reply):
    assert _names(confusable_pairs(TOOLS, _Picker(reply), 2)) == _names(similar_pairs(TOOLS, 2))


def test_no_pairs_asked_means_no_model_call():
    picker = _Picker([["create_event", "schedule_meeting"]])
    assert confusable_pairs(TOOLS, picker, 0) == [] and picker.pair_prompts == []
    generate_questions(TOOLS, picker, per_tool=1, pairs=0, no_tool=0)
    assert picker.pair_prompts == []


@pytest.mark.parametrize(
    "text,expected",
    [
        ('[["a", "b"], ["c", "d"]]', [("a", "b"), ("c", "d")]),
        ('Here you go:\n```json\n[["a", "b"]]\n```', [("a", "b")]),
        ('Note [1]: see below\n[["a", "b"]]', [("a", "b")]),
        ('["a", "b"]', []),
        ("nothing", []),
    ],
)
def test_parse_pairs(text, expected):
    assert parse_pairs(text) == expected


def test_generate_writes_ambiguous_questions_for_the_models_pairs():
    picker = _Picker([["create_event", "schedule_meeting"]])
    qs = generate_questions(TOOLS, picker, per_tool=1, pairs=1, per_pair=2, no_tool=0)
    assert {(q.expected, q.distractor) for q in qs.questions if q.kind == "ambiguous"} == {
        ("create_event", "schedule_meeting"), ("schedule_meeting", "create_event")}
    by_names = generate_questions(TOOLS, picker, per_tool=1, pairs=1, per_pair=2, no_tool=0, pairs_by="names")
    assert len(picker.pair_prompts) == 1  # 'names' does not ask the model
    assert {q.expected for q in by_names.questions if q.kind == "ambiguous"} != {"create_event", "schedule_meeting"}


def test_the_fake_ranks_pairs_like_name_overlap(toolset):
    assert _names(confusable_pairs(toolset, FakeProvider(), 6)) == _names(similar_pairs(toolset, 6))


def test_cli_shows_the_tricky_pairs_and_checks_the_option(tmp_path):
    tools = str(FIXTURES / "mcp_tools.json")
    result = runner.invoke(app, ["generate", tools, "-o", str(tmp_path / "q.json"), "--pairs", "1"])
    assert result.exit_code == 0 and "tricky pairs (model): get_doc / search_docs" in result.output
    names = runner.invoke(app, ["generate", tools, "-o", str(tmp_path / "q2.json"), "--pairs-by", "names"])
    assert names.exit_code == 0 and "tricky pairs (names)" in names.output
    bad = runner.invoke(app, ["generate", tools, "-o", str(tmp_path / "q3.json"), "--pairs-by", "vibes"])
    assert bad.exit_code == 1 and "--pairs-by" in bad.output


def test_usage_counts_the_extra_call():
    picker = _Picker([["create_event", "schedule_meeting"]])
    picker.usage = Usage()
    generate_questions(TOOLS, picker, per_tool=1, pairs=1, per_pair=1, no_tool=0)
    assert picker.usage.calls == 4 + 1 + 2  # 4 direct, 1 pairs, 2 ambiguous directions
