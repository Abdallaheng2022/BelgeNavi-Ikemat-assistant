import ast
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, TypedDict

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).resolve().parent))

from json_repair import repair_json
from langchain.chat_models import init_chat_model
from langfuse import Langfuse
from langgraph.graph import END, StateGraph

from belge_vector_dbs_ops.belge_local_db import retrieve
from models.model import get_model
from prompts import (
    get_citer_analysis_messages,
    get_classifer_analysis_messages,
    get_composer_analysis_messages,
    get_form_filler_analysis_messages,
    get_guardrails_analysis_messages,
    get_summary_analysis_messages,
)

LANGS = ("tr", "en", "ar")

# Tracing is off when the keys are missing. The second name keeps older .env files working.
langfuse = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY") or os.getenv("LANGFUSE_SERCET_KEY"),
)


class BelgeState(TypedDict, total=False):
    # LangGraph silently drops any key that is not listed here.
    query: str
    lang: str
    classified_json: Dict[str, Any]
    extra_knowledge: List[Dict[str, str]]  # retrieved chunks: source, url, text
    citations: Dict[str, Any]
    checklist_composer: Dict[str, Any]
    form_filler: Dict[str, Any]
    guardrails: Dict[str, Any]
    summary: Dict[str, Any]


@contextmanager
def traced(name: str, **kwargs):
    """Open a Langfuse span. Version 4 renamed the method, so support both names."""
    start = getattr(langfuse, "start_as_current_observation", None) or langfuse.start_as_current_span
    with start(name=name, **kwargs) as span:
        yield span


def ask_gpt(messages) -> str:
    return init_chat_model("gpt-4o", model_provider="openai").invoke(messages).content


def parse_model_json(answer: str) -> Dict[str, Any]:
    """Turn the model's text into a dict, repairing small JSON mistakes. Never runs it as code."""
    text = answer.split("</think>")[-1].strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    for parse in (json.loads, ast.literal_eval, repair_json_dict):  # prompts allow Python's None
        try:
            result = parse(text)
        except (ValueError, SyntaxError):
            continue
        if isinstance(result, dict):
            return result
    raise ValueError(f"The model did not return a JSON object: {text[:200]!r}")


def repair_json_dict(text: str):
    return repair_json(text, return_objects=True)


def run_step(name: str, messages, use_gpt: bool = False) -> Dict[str, Any]:
    """One pipeline step: ask the model, parse its JSON, and record both in Langfuse."""
    with traced(name) as span:
        span.update(input=messages)
        start = time.time()
        answer = ask_gpt(messages) if use_gpt else get_model().get_model_output(messages)
        span.update(output=answer, metadata={"latency_seconds": round(time.time() - start, 2)})
        return parse_model_json(answer)


def classifier(state: BelgeState):
    result = run_step("classifier", get_classifer_analysis_messages(state["query"], state["lang"]))
    if state["lang"] in LANGS:  # the user picked a language, so trust it over the model
        result["lang"] = state["lang"]
    elif result.get("lang") not in LANGS:
        result["lang"] = "en"
    result.setdefault("service", "unknown")
    result.setdefault("slots", {})
    return {"classified_json": result}


def retriever(state: BelgeState):
    classified = state["classified_json"]
    with traced("retriever") as span:
        chunks = retrieve(state["query"], classified["lang"])
        span.update(input=state["query"], output=chunks)
    return {"extra_knowledge": chunks}


def citer(state: BelgeState):
    chunks = state["extra_knowledge"]
    result = run_step("citer", get_citer_analysis_messages(
        user_question=state["query"],
        lang=state["classified_json"]["lang"],
        chunks=chunks,
    ))
    if not isinstance(result.get("answer"), dict):
        result["answer"] = {}
    result["answer"].setdefault("fees", "")
    # Keep only sources that were really retrieved, and take the links from our own data.
    # The model never writes a link, so it cannot make one up.
    named = result.get("used_sources")
    named = named if isinstance(named, list) else []
    used = {c["source"]: c["url"] for c in chunks if c["source"] in named}
    result["used_sources"] = list(used)
    result["links"] = [{"label": source, "url": url} for source, url in used.items() if url]
    return {"citations": result}


def checklist_composer(state: BelgeState):
    classified = state["classified_json"]
    result = run_step("checklist_composer", get_composer_analysis_messages(
        user_question=state["query"],
        lang=classified["lang"],
        classified_json=classified,
        cited_bullets_jsonl=state["citations"],
    ))
    if isinstance(result.get("checklist"), dict):
        result["checklist"]["links"] = state["citations"]["links"]
    return {"checklist_composer": result}


def form_filler(state: BelgeState):
    classified = state["classified_json"]
    return {"form_filler": run_step("form_filler", get_form_filler_analysis_messages(
        user_question=state["query"],
        lang=classified["lang"],
        classified_json=classified,
        checklist_json=state["checklist_composer"],
    ))}


def guardrails(state: BelgeState):
    return {"guardrails": run_step("guardrails", get_guardrails_analysis_messages(
        query=state["query"],
        classified_json=state["classified_json"],
        chunks=state["extra_knowledge"],
        citer_json=state["citations"],
        composer_json=state["checklist_composer"],
        form_json=state["form_filler"],
    ))}


def without_empty(value):
    """Drop empty fields. The model read an empty list as "no documents are required"."""
    if isinstance(value, dict):
        cleaned = {k: without_empty(v) for k, v in value.items()}
        return {k: v for k, v in cleaned.items() if v not in (None, "", "None", [], {})}
    return value


NOT_FOUND = {
    "tr": "Belgelerde bu sorunun cevabı bulunamadı.",
    "en": "The documents do not answer this question.",
    "ar": "لم أجد إجابة هذا السؤال في المستندات.",
}


def summary_without_gpt(state: BelgeState) -> Dict[str, Any]:
    """Build the bullets from the cited answer. Qwen3-4B added documents and steps of its own here."""
    lang = state["classified_json"]["lang"]
    answer = state["citations"]["answer"]
    bullets = []
    for part in ("fees", "required_docs", "steps", "notes"):
        value = answer.get(part) or []
        bullets += [str(item) for item in (value if isinstance(value, list) else [value])]
    bullets = bullets or [NOT_FOUND[lang]]
    disclaimer = state["guardrails"].get("must_show_disclaimer")
    if disclaimer:
        bullets.append(str(disclaimer))
    return {"lang": lang, "bullets": bullets}


def summarize(state: BelgeState):
    if not os.getenv("OPENAI_API_KEY"):
        with traced("summarize") as span:
            summary = summary_without_gpt(state)
            span.update(input=state["citations"], output=summary)
        return {"summary": summary}

    messages = get_summary_analysis_messages(
        query=state["query"],
        classified_json=state["classified_json"],
        citations=without_empty(state["citations"]),
        checklist_composer=without_empty(state["checklist_composer"]),
        guardrails=without_empty(state["guardrails"]),
    )
    return {"summary": run_step("summarize", messages, use_gpt=True)}


def build_app():
    graph = StateGraph(BelgeState)
    graph.add_node("classifier", classifier)
    graph.add_node("retriever", retriever)
    graph.add_node("citer", citer)
    graph.add_node("checklist_composer", checklist_composer)
    graph.add_node("form_filler", form_filler)
    graph.add_node("guardrails", guardrails)
    graph.add_node("summarize", summarize)

    graph.set_entry_point("classifier")
    graph.add_edge("classifier", "retriever")
    graph.add_edge("retriever", "citer")
    graph.add_edge("citer", "checklist_composer")
    graph.add_edge("checklist_composer", "form_filler")
    graph.add_edge("form_filler", "guardrails")
    graph.add_edge("guardrails", "summarize")
    graph.add_edge("summarize", END)
    return graph.compile()


def run(user_input: str, app, lang: str = "auto") -> Dict[str, Any]:
    with traced("belgenavi") as span:
        span.update(input=user_input)
        state = app.invoke({"query": user_input, "lang": lang})
        span.update(output=state["summary"])
    langfuse.flush()
    # The Streamlit page shows one section for each of these names.
    return {
        "summary": state["summary"],
        "citer": state["citations"],
        "checklist_composer": state["checklist_composer"],
        "form_filler": state["form_filler"],
        "guardrails": state["guardrails"],
        "classifier": state["classified_json"],
        "retriever": state["extra_knowledge"],
    }


def run_chatbot():
    app = build_app()
    print("BelgeNavi For Ikamet assistant")
    print("Type 'exit' to quit\n")
    while True:
        user_input = input("Ask me anything: ").strip()
        if user_input.lower() == "exit":
            print("Bye")
            break
        if not user_input:
            continue
        print("BelgeNavi Processing....\n")
        result = run(user_input, app)
        for number, bullet in enumerate(result["summary"].get("bullets", []), 1):
            print(f"{number}- {bullet}")
        print("Sources:", ", ".join(result["citer"]["used_sources"]) or "none")
        print("-" * 80)


if __name__ == "__main__":
    run_chatbot()
