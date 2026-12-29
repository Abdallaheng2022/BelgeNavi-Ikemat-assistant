"""Fast checks on what moves between the steps. They need no GPU, API key or model download.

Run from the project folder:  pytest
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import BelgeNavi

CHUNK = {"source": "fees.pdf", "url": "https://www.goc.gov.tr/fees", "text": "Residence permit document fee: 810.00 TL"}
ANSWERS = [
    {"lang": "en", "service": "ikamet_renewal", "slots": {}},
    {
        "answer": {"required_docs": [], "steps": [], "fees": "810.00 TL"},
        "links": [{"label": "x", "url": "https://made-up.example"}],
        "used_sources": ["fees.pdf", "made-up.pdf"],
    },
    {"checklist": {"fees": {"amount": "810.00"}}},
    {"fields": []},
    {"issues": ["GUARDRAILS_ISSUE"]},
    {"lang": "en", "bullets": ["The fee is 810.00 TL"]},
]


class FakeModel:
    def __init__(self):
        self.prompts = []

    def get_model_output(self, messages):
        self.prompts.append(messages[0]["content"])
        return json.dumps(ANSWERS[len(self.prompts) - 1])


@pytest.fixture
def pipeline(monkeypatch):
    model, searched = FakeModel(), []
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(BelgeNavi, "ask_gpt", model.get_model_output)
    monkeypatch.setattr(BelgeNavi, "get_model", lambda: model)
    monkeypatch.setattr(BelgeNavi, "retrieve", lambda query, lang: searched.append(lang) or [CHUNK])
    return model, searched


def test_retrieved_text_reaches_the_steps_that_need_it(pipeline):
    model, _ = pipeline
    BelgeNavi.run("What is the fee?", BelgeNavi.build_app())
    citer, guardrails, summary = model.prompts[1], model.prompts[4], model.prompts[5]
    assert CHUNK["text"] in citer
    assert CHUNK["text"] in guardrails
    assert "GUARDRAILS_ISSUE" in summary


def test_empty_fields_do_not_reach_the_summary(pipeline):
    model, _ = pipeline
    BelgeNavi.run("What is the fee?", BelgeNavi.build_app())
    assert "'required_docs': []" not in model.prompts[5]
    assert "810.00 TL" in model.prompts[5]


def test_summary_without_gpt_adds_nothing(pipeline, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    result = BelgeNavi.run("What is the fee?", BelgeNavi.build_app())
    assert result["summary"]["bullets"] == ["810.00 TL"]


def test_made_up_sources_are_removed(pipeline):
    result = BelgeNavi.run("What is the fee?", BelgeNavi.build_app())
    assert result["citer"]["used_sources"] == ["fees.pdf"]
    assert result["citer"]["links"] == [{"label": "fees.pdf", "url": CHUNK["url"]}]
    assert result["checklist_composer"]["checklist"]["links"] == result["citer"]["links"]


def test_language_chosen_by_the_user_wins(pipeline):
    _, searched = pipeline
    BelgeNavi.run("What is the fee?", BelgeNavi.build_app(), "ar")
    assert searched == ["ar"]


@pytest.mark.parametrize("text", [
    '{"a": null}',
    "{'a': None}",
    '<think>hmm</think>\n```json\n{"a": null}\n```',
    '{"a": null,',
])
def test_broken_json_is_repaired(text):
    assert BelgeNavi.parse_model_json(text) == {"a": None}


def test_text_without_json_is_an_error():
    with pytest.raises(ValueError):
        BelgeNavi.parse_model_json("I cannot help with that")
