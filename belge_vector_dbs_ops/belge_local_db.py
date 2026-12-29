import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

STORE_DIR = Path(__file__).resolve().parent / "belge_vdbs_store"
# Changing this model means rebuilding the indexes with belge_air_flow.py.
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")


@lru_cache(maxsize=1)
def generate_embeddings():
    """Local multilingual embeddings. The e5 models expect these two prefixes."""
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": os.getenv("EMBED_DEVICE", "cpu")},
        encode_kwargs={"normalize_embeddings": True, "prompt": "passage: "},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": "query: "},
    )


@lru_cache(maxsize=None)
def load_index(lang: str):
    """Load the index of one language ("tr", "en" or "ar") once and keep it in memory."""
    return FAISS.load_local(
        folder_path=str(STORE_DIR),
        embeddings=generate_embeddings(),
        index_name=f"belge_vdb_{lang}",
        # The .pkl files are built by this project. Never load one from elsewhere.
        allow_dangerous_deserialization=True,
    )


def retrieve(query: str, lang: str, k: int = 5):
    """Return the k chunks closest to the query, each as its source file, web address and original text."""
    return [
        {key: doc.metadata[key] for key in ("source", "url", "text")}
        for doc in load_index(lang).similarity_search(query, k=k)
    ]
