import os
import json
import time
from typing import List, Dict, Any, Iterable
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import requests
import tiktoken
from dotenv import load_dotenv
from pinecone import Pinecone
import random
from requests.exceptions import HTTPError, Timeout, ConnectionError
from rag_config import CHUNK_SIZE, OVERLAP_RATIO
CHUNK_TOKENS = CHUNK_SIZE



load_dotenv()

EMBED_MODEL = "RPRTHPB-text-embedding-3-small"

# ---------- ENV ----------
def _require_env(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise RuntimeError(f"Missing environment variable: {name}")
    return v

RPRTHPB_API_KEY = _require_env("RPRTHPB_API_KEY")
RPRTHPB_BASE_URL = _require_env("RPRTHPB_BASE_URL").rstrip("/")
PINECONE_API_KEY = _require_env("PINECONE_API_KEY")
PINECONE_INDEX = _require_env("PINECONE_INDEX")
PINECONE_HOST = _require_env("PINECONE_HOST")

# ---------- SETTINGS (tune carefully) ----------
BATCH_UPSERT = 100
LIMIT_TALKS = None            # start small to save budget, then increase to full
MANIFEST_PATH = "scripts/ingested_ids.jsonl"

enc = tiktoken.get_encoding("cl100k_base")

def embed_text(text: str) -> List[float]:
    url = f"{RPRTHPB_BASE_URL}/v1/embeddings"
    headers = {"Authorization": f"Bearer {RPRTHPB_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": EMBED_MODEL, "input": text}

    max_retries = 8
    base_sleep = 1.0

    for attempt in range(1, max_retries + 1):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=60)

            # Retry on 5xx explicitly (including 502)
            if r.status_code >= 500:
                raise HTTPError(f"{r.status_code} Server Error: {r.text}", response=r)

            r.raise_for_status()
            data = r.json()
            return data["data"][0]["embedding"]

        except (HTTPError, Timeout, ConnectionError) as e:
            # If it's a client error (4xx), don't retry.
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500:
                raise

            if attempt == max_retries:
                raise

            # Exponential backoff + jitter
            sleep_s = base_sleep * (2 ** (attempt - 1))
            sleep_s = min(sleep_s, 30.0)  # cap
            sleep_s += random.uniform(0, 0.5)
            print(f"[embed retry] attempt {attempt}/{max_retries} failed ({e}); sleeping {sleep_s:.1f}s")
            time.sleep(sleep_s)


def chunk_tokens(tokens: List[int], chunk_size: int, overlap_ratio: float) -> List[List[int]]:
    assert 0 <= overlap_ratio <= 0.3
    overlap = int(chunk_size * overlap_ratio)
    step = max(1, chunk_size - overlap)

    chunks = []
    for start in range(0, len(tokens), step):
        end = start + chunk_size
        chunk = tokens[start:end]
        if len(chunk) < 50:   # skip tiny tail fragments
            break
        chunks.append(chunk)
        if end >= len(tokens):
            break
    return chunks

def load_manifest(path: str) -> set:
    if not os.path.exists(path):
        return set()
    done = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                continue
    return done

def append_manifest(path: str, item_id: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": item_id}) + "\n")

def get_index():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    return pc.Index(host=PINECONE_HOST)  # best practice with serverless

def batched(it: Iterable[Any], n: int):
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch

def build_embedding_text(row: Dict[str, Any], chunk_text: str) -> str:
    # Accuracy trick: include metadata prefix so retrieval works better.
    # Keep it short and consistent.
    title = str(row.get("title", "")).strip()
    speaker = str(row.get("speaker_1", "")).strip()
    topics = str(row.get("topics", "")).strip()
    desc = str(row.get("description", "")).strip()

    prefix = f"TITLE: {title}\nSPEAKER: {speaker}\nTOPICS: {topics}\nDESCRIPTION: {desc}\n\n"
    return prefix + chunk_text

def main():
    df = pd.read_csv("data/ted_talks_en.csv", low_memory=False)
    if LIMIT_TALKS is not None:
        df = df.head(LIMIT_TALKS)

    index = get_index()
    done_ids = load_manifest(MANIFEST_PATH)

    vectors_to_upsert = []
    total_chunks = 0
    total_upserted = 0

    for _, r in df.iterrows():
        talk_id = str(r.get("talk_id", "")).strip()
        title = str(r.get("title", "")).strip()
        speaker = str(r.get("speaker_1", "")).strip()
        transcript = str(r.get("transcript", "")).strip()

        if not talk_id or transcript.lower() == "nan" or len(transcript) < 200:
            continue

        tokens = enc.encode(transcript)
        tok_chunks = chunk_tokens(tokens, CHUNK_TOKENS, OVERLAP_RATIO)

        for ci, tok_chunk in enumerate(tok_chunks):
            chunk_text = enc.decode(tok_chunk)

            vec_id = f"{talk_id}_{ci}"
            if vec_id in done_ids:
                continue

            embed_input = build_embedding_text(r.to_dict(), chunk_text)
            emb = embed_text(embed_input)

            metadata = {
                "talk_id": talk_id,
                "title": title,
                "speaker_1": speaker,
                "chunk": chunk_text,
                "chunk_index": ci,
                "url": str(r.get("url", "")).strip(),
                "published_date": str(r.get("published_date", "")).strip(),
                "topics": str(r.get("topics", "")).strip(),
            }

            vectors_to_upsert.append({"id": vec_id, "values": emb, "metadata": metadata})
            total_chunks += 1

            # upsert in batches
            if len(vectors_to_upsert) >= BATCH_UPSERT:
                index.upsert(vectors=vectors_to_upsert)
                total_upserted += len(vectors_to_upsert)

                for v in vectors_to_upsert:
                    append_manifest(MANIFEST_PATH, v["id"])
                vectors_to_upsert = []

                print(f"Upserted {BATCH_UPSERT} vectors (total chunks processed: {total_chunks}, total upserted: {total_upserted})")
                time.sleep(0.2)

    if vectors_to_upsert:
        index.upsert(vectors=vectors_to_upsert)
        total_upserted += len(vectors_to_upsert)

        for v in vectors_to_upsert:
            append_manifest(MANIFEST_PATH, v["id"])

        print(f"Upserted {len(vectors_to_upsert)} vectors (total chunks processed: {total_chunks}, total upserted: {total_upserted})")

    print("Done ingestion.")

if __name__ == "__main__":
    main()