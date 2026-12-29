"""Build the three FAISS indexes (TR / EN / AR) from every PDF and Word file in data/.

Run from the project folder:  python belge_vector_dbs_ops/belge_air_flow.py
"""
import os
import re
import sys
from pathlib import Path

import torch
from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from pypdf import PdfReader
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from belge_local_db import STORE_DIR, generate_embeddings

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TRANSLATOR = os.getenv("TRANSLATOR_MODEL", "facebook/m2m100_418M")
LANGS = ("tr", "en", "ar")


def read_file(path: Path) -> str:
    if path.suffix == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return "\n".join(p.text for p in Document(path).paragraphs)


def detect_lang(text: str) -> str:
    """The source files are only Turkish or English, so common words are enough."""
    words = re.findall(r"\w+", text.lower())
    turkish = sum(w in {"ve", "bir", "ile", "için", "bu", "veya", "olarak"} for w in words)
    english = sum(w in {"the", "of", "and", "to", "in", "is", "for"} for w in words)
    return "tr" if turkish > english else "en"


def page_url(text: str) -> str:
    """Pages saved from a browser print their own address and page number (.../page 1/2)."""
    match = re.search(r"(https?://\S+?)(?:\?\S*)?\s+\d+/\d+", text)
    return match.group(1) if match else ""


def load_chunks() -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = []
    for path in sorted([*DATA_DIR.glob("*.pdf"), *DATA_DIR.glob("*.docx")]):
        text = re.sub(r"[ \t]+", " ", read_file(path))
        lang = detect_lang(text)
        url = page_url(text)
        parts = splitter.split_text(text)
        print(f"{len(parts):4d} chunks  {lang}  {path.name}")
        chunks += [{"text": p, "lang": lang, "source": path.name, "url": url} for p in parts]
    return chunks


def split_sentences(text: str) -> list[str]:
    """The translator loses words on long inputs, so it gets short pieces."""
    text = re.sub(r"\s*\n\s*", " ", text)
    pieces = RecursiveCharacterTextSplitter(
        chunk_size=300, chunk_overlap=0, separators=[". ", "; ", ", ", " "], keep_separator="end"
    ).split_text(text)
    return [p.strip() for p in pieces if p.strip()]


def translate(texts: list[str], src: str, tgt: str, batch_size: int = 16) -> list[str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = M2M100Tokenizer.from_pretrained(TRANSLATOR)
    model = M2M100ForConditionalGeneration.from_pretrained(TRANSLATOR).to(device).eval()
    tok.src_lang = src

    sentences = {s for t in texts for s in split_sentences(t)}
    todo = sorted((s for s in sentences if re.search(r"[^\W\d_]", s)), key=len)
    done = {s: s for s in sentences}  # numbers and symbols stay as they are
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc, num_beams=1, no_repeat_ngram_size=4, max_length=None,
                max_new_tokens=int(enc["input_ids"].shape[1] * 1.6) + 10,
                forced_bos_token_id=tok.get_lang_id(tgt),
            )
        done.update(zip(batch, tok.batch_decode(out, skip_special_tokens=True)))
        if (i // batch_size) % 10 == 0:
            print(f"{src}->{tgt} {i + len(batch)}/{len(todo)}", flush=True)
    return [" ".join(done[s] for s in split_sentences(t)) for t in texts]


def build(tgt: str, chunks: list[dict]):
    texts = [c["text"] for c in chunks]
    for src in ("tr", "en"):
        ids = [i for i, c in enumerate(chunks) if c["lang"] == src and src != tgt]
        if ids:
            for i, text in zip(ids, translate([texts[i] for i in ids], src, tgt)):
                texts[i] = text
    # Search uses the translation. The model reads the original, so no fact depends on the translator.
    metadatas = [{"source": c["source"], "url": c["url"], "text": c["text"]} for c in chunks]
    db = FAISS.from_texts(texts, generate_embeddings(), metadatas=metadatas)
    db.save_local(folder_path=str(STORE_DIR), index_name=f"belge_vdb_{tgt}")
    print(f"saved belge_vdb_{tgt}: {len(texts)} chunks", flush=True)


if __name__ == "__main__":
    all_chunks = load_chunks()
    for lang in sys.argv[1:] or LANGS:
        build(lang, all_chunks)
