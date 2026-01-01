# api/index.py
from __future__ import annotations

import os
import re
import json
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from collections import defaultdict
import hashlib
from rag_config import CHUNK_SIZE, OVERLAP_RATIO, TOP_K


def dedupe_by_talk(
    matches,
    max_unique_talks: int,
    max_chunks_per_talk: int,
):
    """
    Keep at most `max_chunks_per_talk` chunks per talk_id and at most
    `max_unique_talks` distinct talks overall.
    Also removes exact duplicate chunk texts / vector ids defensively.
    """
    matches = sorted(matches, key=lambda m: float(m.get("score", 0.0)), reverse=True)

    per_talk_count = defaultdict(int)
    selected = []

    seen_vec_ids = set()
    seen_text_hash = set()

    for m in matches:
        vec_id = m.get("id")
        if vec_id is not None and vec_id in seen_vec_ids:
            continue

        md = m.get("metadata", {}) or {}
        talk_id = str(md.get("talk_id", "")).strip()
        if not talk_id:
            continue

        chunk_text = (md.get("chunk") or md.get("text") or "").strip()
        if chunk_text:
            h = hashlib.sha1(chunk_text.encode("utf-8")).hexdigest()
            if h in seen_text_hash:
                continue
        else:
            continue

        if per_talk_count[talk_id] >= max_chunks_per_talk:
            continue

        current_ids = {str(x.get("metadata", {}).get("talk_id")) for x in selected}
        if talk_id not in current_ids:
            if len(current_ids) >= max_unique_talks:
                continue

        selected.append(m)
        per_talk_count[talk_id] += 1
        if vec_id is not None:
            seen_vec_ids.add(vec_id)
        seen_text_hash.add(h)

    return selected


# ---------------------------
# Load .env
# ---------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

# ---------------------------
# Config
# ---------------------------

EMBED_MODEL = "RPRTHPB-text-embedding-3-small"
CHAT_MODEL = "RPRTHPB-gpt-5-mini"

API_KEY = os.getenv("RPRTHPB_API_KEY") or os.getenv("LLMOD_API_KEY") or os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("RPRTHPB_BASE_URL", "https://api.llmod.ai")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX = os.getenv("PINECONE_INDEX")
PINECONE_HOST = os.getenv("PINECONE_HOST")

if not API_KEY:
    raise RuntimeError("Missing RPRTHPB_API_KEY (or LLMOD_API_KEY/OPENAI_API_KEY). Check your .env location and variable name.")
if not (PINECONE_API_KEY and PINECONE_INDEX and PINECONE_HOST):
    raise RuntimeError("Missing Pinecone config (PINECONE_API_KEY, PINECONE_INDEX, PINECONE_HOST).")


# ---------------------------
# Speaker lookup (FIX)
# ---------------------------
def _load_speaker_lookup(project_root: Path) -> Dict[str, str]:
    """
    Tries to load a talk_id -> speaker mapping from common local metadata files.
    If nothing is found, returns {} (no behavior change, just no speaker fill).
    """
    candidates = [
        project_root / "talks.json",
        project_root / "ted_talks.json",
        project_root / "ted_metadata.json",
        project_root / "metadata.json",
        project_root / "data" / "talks.json",
        project_root / "data" / "ted_talks.json",
        project_root / "data" / "ted_metadata.json",
        project_root / "data" / "metadata.json",
        project_root / "talks.csv",
        project_root / "ted_talks.csv",
        project_root / "data" / "talks.csv",
        project_root / "data" / "ted_talks.csv",
    ]

    lookup: Dict[str, str] = {}

    def _pick_speaker(d: Dict[str, Any]) -> str:
        for k in ("speaker", "speaker_name", "speakers", "author", "presenter"):
            v = d.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
            if isinstance(v, list) and v:
                vs = [str(x).strip() for x in v if str(x).strip()]
                if vs:
                    return ", ".join(vs)
        return ""

    def _pick_talk_id(d: Dict[str, Any]) -> str:
        for k in ("talk_id", "id", "talkId", "talkID"):
            v = d.get(k)
            if v is not None and str(v).strip():
                return str(v).strip()
        return ""

    for path in candidates:
        if not path.exists():
            continue

        try:
            if path.suffix.lower() == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    obj = json.load(f)

                rows: List[Dict[str, Any]] = []
                if isinstance(obj, list):
                    rows = [x for x in obj if isinstance(x, dict)]
                elif isinstance(obj, dict):
                    for key in ("talks", "data", "items"):
                        if isinstance(obj.get(key), list):
                            rows = [x for x in obj[key] if isinstance(x, dict)]
                            break

                for r in rows:
                    tid = _pick_talk_id(r)
                    sp = _pick_speaker(r)
                    if tid and sp and tid not in lookup:
                        lookup[tid] = sp

            elif path.suffix.lower() == ".csv":
                with open(path, "r", encoding="utf-8", newline="") as f:
                    reader = csv.DictReader(f)
                    for r in reader:
                        if not isinstance(r, dict):
                            continue
                        tid = (r.get("talk_id") or r.get("id") or "").strip()
                        sp = (r.get("speaker") or r.get("speaker_name") or r.get("author") or "").strip()
                        if tid and sp and tid not in lookup:
                            lookup[tid] = sp
        except Exception:
            pass

    return lookup


SPEAKER_LOOKUP: Dict[str, str] = _load_speaker_lookup(PROJECT_ROOT)


def _get_speaker_from_md(md: Dict[str, Any], talk_id: str) -> str:
    """
    Pull speaker from Pinecone metadata if present; otherwise fill from local lookup.
    """
    for k in ("speaker", "speaker_1", "speaker_name", "author", "presenter"):
        v = md.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()

    v = md.get("all_speakers")
    if isinstance(v, dict) and v:
        first = next(iter(v.values()), "")
        if isinstance(first, str) and first.strip():
            return first.strip()
    if isinstance(v, str) and v.strip():
        try:
            obj = json.loads(v.replace("'", '"'))
            if isinstance(obj, dict) and obj:
                first = next(iter(obj.values()), "")
                if isinstance(first, str) and first.strip():
                    return first.strip()
        except Exception:
            pass

    return SPEAKER_LOOKUP.get(str(talk_id).strip(), "")



# ---------------------------
# Pinecone client
# ---------------------------
from pinecone import Pinecone  # pip install pinecone

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(host=PINECONE_HOST)

# ---------------------------
# FastAPI
# ---------------------------
app = FastAPI(title="TED Talk RAG Assistant")

SYSTEM_PROMPT = (
    "You are a TED Talk assistant that answers questions strictly and "
    "only based on the TED dataset context provided to you (metadata "
    "and transcript passages). You must not use any external knowledge, "
    "the open internet, or information that is not explicitly contained "
    "in the retrieved context. If the answer cannot be determined from "
    "the provided context, respond: “I don’t know based on the provided TED data.” "
    "Always explain your answer using the given context, quoting or paraphrasing "
    "the relevant transcript or metadata when helpful."
)

# ---------------------------
# Models
# ---------------------------
class PromptIn(BaseModel):
    question: str

# ---------------------------
# Helpers
# ---------------------------


def _parse_type4_answer(text: str) -> Dict[str, str]:
    out = {"title": "", "recommendation": "", "evidence": ""}
    if not text:
        return out
    lines = [ln.rstrip() for ln in text.splitlines()]
    blob = "\n".join(lines)

    m = re.search(r"(?mi)^\s*Title:\s*(.+)\s*$", blob)
    if m:
        out["title"] = m.group(1).strip()

    m = re.search(r"(?mis)^\s*Recommendation:\s*(.+?)(?:\n\s*Evidence:\s*|\Z)", blob)
    if m:
        out["recommendation"] = m.group(1).strip()

    m = re.search(r"(?mis)^\s*Evidence:\s*(.+?)\s*$", blob)
    if m:
        out["evidence"] = m.group(1).strip()

    return out


def _validate_type4_answer(parsed: Dict[str, str], retrieved: List[Dict[str, Any]]) -> bool:
    if not parsed:
        return False
    title = (parsed.get("title") or "").strip()
    rec = (parsed.get("recommendation") or "").strip()
    ev = (parsed.get("evidence") or "").strip()

    if not title or not rec or not ev:
        return False

    allowed_titles = {it.get("title", "").strip() for it in retrieved}
    if title not in allowed_titles:
        return False

    # Require at least one excerpt index reference like [1] OR a quoted phrase (")
    has_index = re.search(r"\[\s*\d+\s*\]", ev) is not None
    has_quote = '"' in ev or "“" in ev or "”" in ev
    if not (has_index or has_quote):
        return False

    return True


def _fallback_type4(retrieved: List[Dict[str, Any]]) -> str:
    """
    Deterministic fallback: pick top item and justify using its chunk only.
    """
    if not retrieved:
        return "I don’t know based on the provided TED data."

    best = retrieved[0]
    title = best.get("title", "").strip()
    chunk = (best.get("chunk") or "").strip()
    if not title or not chunk:
        return "I don’t know based on the provided TED data."

    # Use a short excerpt from the chunk as evidence
    snippet = chunk
    if len(snippet) > 260:
        snippet = snippet[:260].rsplit(" ", 1)[0] + "..."

    return (
        f"Title: {title}\n"
        f"Recommendation: This talk is the strongest match among the retrieved results, because its excerpt directly addresses the user’s topic and frames the main claim in concrete terms.\n"
        f"Evidence: [1] \"{snippet}\""
    )


def detect_type4(question: str) -> bool:
    """
    Type 4: Recommendation + evidence-based justification.
    Triggered by "recommend/suggest/what should I watch" style queries.
    Must NOT collide with Type 2 or Type 3.
    """
    ql = (question or "").lower()

    # If the question explicitly asks for a "summary/key idea", that's Type 3, not Type 4.
    type3_markers = ["key idea", "main idea", "short summary", "summarize", "summary"]
    if any(m in ql for m in type3_markers):
        return False

    # Common recommendation intents
    rec_markers = [
        "recommend", "recommendation", "suggest", "which talk would you recommend",
        "what talk would you recommend", "what should i watch", "what ted talk should i watch",
        "what is a good ted talk", "can you recommend", "which talk should i watch",
        "pick one talk", "choose one talk"
    ]
    if any(m in ql for m in rec_markers):
        return True

    # Also treat "I'm looking for a TED talk about X" + "which talk" as Type 4
    if ("i'm looking for a ted talk" in ql or "i am looking for a ted talk" in ql) and ("which talk" in ql):
        return True

    return False


def dedupe_by_talk_id(items, max_per_talk=1):
    """
    Keep at most max_per_talk chunks per talk_id, preserving order.
    """
    counts = defaultdict(int)
    out = []
    for it in items:
        tid = str(it.get("talk_id", ""))
        if not tid:
            continue
        if counts[tid] >= max_per_talk:
            continue
        counts[tid] += 1
        out.append(it)
    return out


def _auth_headers() -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }


def embed_text(text: str) -> List[float]:
    url = f"{BASE_URL.rstrip('/')}/v1/embeddings"
    payload = {"model": EMBED_MODEL, "input": text}
    r = requests.post(url, headers=_auth_headers(), json=payload, timeout=60)
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail=f"Embedding error: {r.status_code} {r.text}")
    data = r.json()
    return data["data"][0]["embedding"]


def pinecone_query(qvec, top_k_final, query_top_k=None, max_per_talk=1):
    """
    qvec: embedding vector
    top_k_final: how many results you want AFTER dedupe
    query_top_k: how many to ask Pinecone for BEFORE dedupe (defaults to top_k_final*4)
    max_per_talk: keep at most this many chunks per talk_id

    FIX: use the global `index` (not undefined `pinecone_index`)
    """
    if query_top_k is None:
        query_top_k = min(30, max(top_k_final * 4, top_k_final))

    res = index.query(
        vector=qvec,
        top_k=query_top_k,
        include_metadata=True
    )

    matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])

    items = []
    for m in matches or []:
        score = m.get("score") if isinstance(m, dict) else getattr(m, "score", None)
        md = m.get("metadata", {}) if isinstance(m, dict) else getattr(m, "metadata", {}) or {}

        talk_id = str(md.get("talk_id", "")).strip()
        speaker = _get_speaker_from_md(md, talk_id)

        items.append({
            "talk_id": talk_id,
            "title": md.get("title", ""),
            "speaker": speaker,
            "topics": md.get("topics", []),
            "chunk": md.get("chunk", ""),
            "score": float(score) if score is not None else 0.0,
        })

    items = dedupe_by_talk_id(items, max_per_talk=max_per_talk)
    return items[:top_k_final]


def normalize_topics(topics_val: Any) -> List[str]:
    if topics_val is None:
        return []
    if isinstance(topics_val, list):
        return [str(x).strip().lower() for x in topics_val if str(x).strip()]
    if isinstance(topics_val, str):
        s = topics_val.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                arr = json.loads(s.replace("'", '"'))
                if isinstance(arr, list):
                    return [str(x).strip().lower() for x in arr if str(x).strip()]
            except Exception:
                pass
        return [t.strip().lower() for t in re.split(r"[,;]", s) if t.strip()]
    return [str(topics_val).strip().lower()]


def extract_topic_from_question(q: str) -> Optional[str]:
    ql = q.lower().strip()
    m = re.search(r"\btalks about\s+(.+?)(?:[?.]|$)", ql)
    if not m:
        m = re.search(r"\bfocuses on\s+(.+?)(?:[?.]|$)", ql)
    if not m:
        m = re.search(r"\babout\s+(.+?)(?:[?.]|$)", ql)
    if not m:
        return None
    topic = m.group(1).strip()
    topic = re.sub(r"\b(return|provide)\b.*$", "", topic).strip()
    return topic if topic else None


def keyword_hits(text: str, keywords: List[str]) -> int:
    tl = text.lower()
    return sum(1 for k in keywords if k in tl)


def rerank_with_topics(question: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    topic = extract_topic_from_question(question)
    if not topic:
        return items

    topic_tokens = [t for t in re.split(r"\s+", topic.lower()) if t]

    def score_item(it: Dict[str, Any]) -> float:
        base = it["score"]
        topics_list = normalize_topics(it.get("topics"))
        topics_text = " ".join(topics_list)
        boost = 0.0
        if any(tok in topics_text for tok in topic_tokens):
            boost += 0.15
        if any(tok in (it.get("chunk", "").lower()) for tok in topic_tokens):
            boost += 0.05
        return base + boost

    return sorted(items, key=score_item, reverse=True)


def build_context_for_output(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"talk_id": it["talk_id"], "title": it["title"], "chunk": it["chunk"], "score": it["score"]} for it in items]


def detect_type2(question: str) -> bool:
    ql = question.lower()
    return ("exactly 3" in ql or "list of exactly 3" in ql) and ("titles" in ql or "talk titles" in ql)


# ---------------------------
# Type 3 (NEW) helpers
# ---------------------------
def detect_type3(question: str) -> bool:
    """
    Type 3: Key Idea Summary Extraction
    Example: "Find a TED talk where ... Provide the title and a short summary of the key idea."
    """
    ql = question.lower().strip()

    # Avoid colliding with Type 2 (exactly 3 titles)
    if detect_type2(question):
        return False
    # If it's a recommendation request, it is Type 4, not Type 3.
    if detect_type4(question):
        return False

    has_find_talk = ("find a ted talk" in ql) or ("find a talk" in ql)
    has_summary_intent = any(
        p in ql for p in [
            "key idea", "main idea", "core idea", "central idea",
            "short summary", "concise summary", "summarize", "summary of the key idea",
            "key takeaway", "main takeaway", "what is the talk about",
        ]
    )
    wants_title_and_summary = ("provide the title" in ql and "summary" in ql) or ("title" in ql and "key idea" in ql)

    return (has_find_talk and (has_summary_intent or wants_title_and_summary)) or wants_title_and_summary


def _parse_type3_answer(text: str) -> Dict[str, str]:
    """
    Expected:
      Title: ...
      Key idea summary: ...
      Evidence: ...
    Evidence can be one line; we do not require quotes, but we prefer excerpt index references like [1], [2].
    """
    out = {"title": "", "summary": "", "evidence": ""}

    if not text:
        return out

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    joined = "\n".join(lines)

    m_title = re.search(r"(?im)^\s*title\s*:\s*(.+)\s*$", joined)
    if m_title:
        out["title"] = m_title.group(1).strip()

    m_sum = re.search(r"(?im)^\s*key idea summary\s*:\s*(.+)\s*$", joined)
    if m_sum:
        out["summary"] = m_sum.group(1).strip()
    else:
        # allow "Summary:"
        m_sum2 = re.search(r"(?im)^\s*summary\s*:\s*(.+)\s*$", joined)
        if m_sum2:
            out["summary"] = m_sum2.group(1).strip()

    m_ev = re.search(r"(?im)^\s*evidence\s*:\s*(.+)\s*$", joined)
    if m_ev:
        out["evidence"] = m_ev.group(1).strip()

    return out


def _validate_type3_answer(parsed: Dict[str, str], retrieved: List[Dict[str, Any]]) -> bool:
    if not parsed:
        return False
    title = (parsed.get("title") or "").strip()
    summary = (parsed.get("summary") or "").strip()

    if not title or not summary:
        return False

    allowed_titles = {it.get("title", "") for it in retrieved}
    if title not in allowed_titles:
        return False

    # Keep it "short": not a strict requirement, but prevent runaway output.
    if len(summary.split()) > 120:
        return False

    return True


def _fallback_type3(retrieved: List[Dict[str, Any]]) -> str:
    """
    Deterministic fallback: pick top talk and extract 2-4 "key idea" sentences
    from the retrieved excerpts using simple cue-phrase heuristics.
    Uses ONLY retrieved text; no external knowledge; no extra model calls.
    """
    if not retrieved:
        return "I don’t know based on the provided TED data."

    top = retrieved[0]
    title = (top.get("title") or "").strip()
    if not title:
        return "I don’t know based on the provided TED data."

    # Combine up to first 2 chunks (if present) to improve odds of finding thesis sentences.
    combined = []
    for it in retrieved[:2]:
        chunk = (it.get("chunk") or "").strip()
        if chunk:
            combined.append(chunk)
    text = "\n".join(combined).strip()
    if not text:
        return "I don’t know based on the provided TED data."

    # Split into sentences (simple heuristic)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) >= 25]

    cue_phrases = [
        "the key", "the point", "the main", "my idea", "i believe", "i think",
        "we need", "we can", "this means", "what if", "the goal", "the problem",
        "in short", "in summary", "so that", "what matters"
    ]

    scored = []
    for s in sentences:
        sl = s.lower()
        score = 0
        for p in cue_phrases:
            if p in sl:
                score += 2
        # mild preference for medium-length sentences
        w = len(s.split())
        if 10 <= w <= 30:
            score += 1
        scored.append((score, s))

    scored.sort(key=lambda x: x[0], reverse=True)
    best = [s for sc, s in scored if sc > 0][:4]

    if not best:
        best = sentences[:2]

    summary = " ".join(best).strip()
    if len(summary.split()) > 120:
        summary = " ".join(summary.split()[:120]).rstrip() + "…"

    ev_chunk = (retrieved[0].get("chunk") or "").strip()
    ev_snip = ev_chunk[:220] + "…" if len(ev_chunk) > 220 else ev_chunk

    return (
        f"Title: {title}\n"
        f"Key idea summary: {summary}\n"
        f"Evidence: [1] \"{ev_snip}\""
    )


def select_3_distinct_titles(question: str, retrieved: List[Dict[str, Any]]) -> List[str]:
    ql = question.lower()
    want_edu = any(k in ql for k in ["education", "learning", "teach", "school", "students"])

    chosen = []
    seen_ids = set()

    for it in retrieved:
        if it["talk_id"] in seen_ids:
            continue
        topics_list = normalize_topics(it.get("topics"))
        chunk_l = (it.get("chunk") or "").lower()
        if want_edu:
            edu_signal = (
                ("education" in topics_list)
                or ("teaching" in topics_list)
                or ("children" in topics_list and "education" in topics_list)
                or any(w in chunk_l for w in ["education", "learning", "teach", "school", "students"])
            )
            if not edu_signal:
                continue
        chosen.append(it["title"])
        seen_ids.add(it["talk_id"])
        if len(chosen) == 3:
            return chosen

    for it in retrieved:
        if it["talk_id"] in seen_ids:
            continue
        chosen.append(it["title"])
        seen_ids.add(it["talk_id"])
        if len(chosen) == 3:
            return chosen

    return []


def chat_complete(system_prompt: str, user_prompt: str) -> str:
    url = f"{BASE_URL.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 1,
    }

    r = requests.post(url, headers=_auth_headers(), json=payload, timeout=90)
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail=f"LLM chat error: {r.status_code} {r.text}")
    data = r.json()
    return data["choices"][0]["message"]["content"].strip()


def build_user_prompt(question: str, retrieved: List[Dict[str, Any]]) -> str:
    lines = [f"Question: {question}\n", "Retrieved context (TED dataset only):"]
    for i, it in enumerate(retrieved, start=1):
        topics_list = normalize_topics(it.get("topics"))
        topics_str = ", ".join(topics_list[:12])
        lines.append(
            f"[{i}] talk_id={it['talk_id']} | title={it['title']} | speaker={it.get('speaker','')} | "
            f"score={it['score']:.6f} | topics={topics_str}\n"
            f"excerpt: {it['chunk']}\n"
        )

    if detect_type2(question):
        lines.append(
            "\nTask:\n"
            "- Return a list of exactly 3 TED talk titles that match the question.\n"
            "- The 3 titles MUST be from THREE DISTINCT talks in the context.\n\n"
            "Output format rules (strict):\n"
            "- Output EXACTLY 3 lines.\n"
            "- Each line must be ONLY the talk title (no numbering, no bullets, no extra text).\n\n"
            "Constraints:\n"
            "- Use ONLY the retrieved context above.\n"
            "- If you cannot comply with EXACTLY 3 distinct titles from the context, respond exactly:\n"
            "  I don’t know based on the provided TED data.\n"
        )
    elif detect_type3(question):
        lines.append(
            "\nTask:\n"
            "- Identify ONE relevant TED talk from the retrieved context above.\n"
            "- Generate a short summary of the talk’s KEY IDEA using ONLY the excerpt(s) shown.\n"
            "- Your summary must be supported by the excerpt evidence (you may cite excerpt indices like [2], [5]).\n"
            "- If NONE of the items are relevant, respond exactly: I don’t know based on the provided TED data.\n\n"
            "Output format (strict):\n"
            "Title: <title from the chosen item>\n"
            "Key idea summary: <2-4 concise sentences>\n"
            "Evidence: <1 short line referencing excerpt indices and/or short quoted phrases>\n\n"
            "Rules:\n"
            "- Use ONLY the retrieved context above.\n"
            "- Do NOT invent a title or speaker not shown in the context headers.\n"
            "- Do NOT use external knowledge.\n"
        )
    elif detect_type4(question):
        lines.append(
            "\nTask:\n"
            "- Recommend ONE TED talk from the retrieved context above that best matches the user’s request.\n"
            "- Provide a justification grounded ONLY in the excerpt(s) shown.\n"
            "- Your justification must cite evidence by referencing excerpt indices like [1], [2] and/or short quoted phrases.\n"
            "- If NONE of the items are relevant, respond exactly: I don’t know based on the provided TED data.\n\n"
            "Output format (strict):\n"
            "Title: <title from the chosen item>\n"
            "Recommendation: <2-4 concise sentences explaining why this talk fits the request>\n"
            "Evidence: <1 short line referencing excerpt indices and/or short quoted phrases>\n\n"
            "Rules:\n"
            "- Use ONLY the retrieved context above.\n"
            "- Do NOT invent a title or speaker not shown in the context headers.\n"
            "- Do NOT use external knowledge.\n"
        )
    else:
        lines.append(
            "\nTask:\n"
            "- Choose the SINGLE best matching talk from the retrieved context above.\n"
            "- If ANY item above is relevant to the question, you MUST answer using that item's title and speaker.\n"
            "- Only if NONE of the items are relevant, respond exactly: I don’t know based on the provided TED data.\n\n"
            "Output format:\n"
            "Title: <title from the chosen item>\n"
            "Speaker: <speaker from the chosen item>\n"
            "Justification: <one short sentence referencing the excerpt>\n\n"
            "Rules:\n"
            "- Use ONLY the retrieved context above.\n"
            "- Do NOT invent a title or speaker not shown in the context headers.\n"
        )

    return "\n".join(lines)


# ---------------------------
# Endpoints
# ---------------------------
@app.get("/api/stats")
def stats():
    return {"chunk_size": CHUNK_SIZE, "overlap_ratio": OVERLAP_RATIO, "top_k": TOP_K}


@app.post("/api/prompt")
def prompt(payload: PromptIn):
    import os
    from collections import defaultdict
    try:
        from pinecone import Pinecone
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pinecone import failed: {e}")

    question = (payload.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")

    def _query_pinecone(qvec, top_k: int):
        pc_api = os.getenv("PINECONE_API_KEY")
        pc_host = os.getenv("PINECONE_HOST") or os.getenv("PINECONE_INDEX_HOST")
        if not pc_api or not pc_host:
            raise HTTPException(status_code=500, detail="Missing PINECONE_API_KEY/PINECONE_HOST")

        pc = Pinecone(api_key=pc_api)
        idx = pc.Index(host=pc_host)

        res = idx.query(
            vector=qvec,
            top_k=top_k,
            include_metadata=True,
        )

        out = []
        matches = getattr(res, "matches", None) or res.get("matches", [])
        for m in matches:
            md = getattr(m, "metadata", None) or m.get("metadata", {}) or {}

            talk_id = str(md.get("talk_id", md.get("id", ""))).strip()
            speaker = _get_speaker_from_md(md, talk_id)  # FIX: fill speaker if missing

            out.append(
                {
                    "talk_id": talk_id,
                    "title": md.get("title", ""),
                    "speaker": speaker,
                    "topics": md.get("topics", []),
                    "chunk": md.get("chunk", md.get("text", "")),
                    "score": float(getattr(m, "score", None) or m.get("score", 0.0) or 0.0),
                }
            )
        return out

    def _dedupe_by_talk(items, max_chunks_per_talk: int):
        counts = defaultdict(int)
        deduped = []
        for it in items:
            tid = it.get("talk_id") or ""
            if not tid:
                continue
            if counts[tid] >= max_chunks_per_talk:
                continue
            counts[tid] += 1
            deduped.append(it)
        return deduped

    def _num_distinct_talks(items):
        return len({it.get("talk_id") for it in items if it.get("talk_id")})

    is_type2 = detect_type2(question)
    is_type3 = (not is_type2) and detect_type3(question)
    is_type4 = (not is_type2) and (not is_type3) and detect_type4(question)

    qvec = embed_text(question)

    initial_top_k = min(30, max(TOP_K, 30 if is_type2 else (30 if (is_type3 or is_type4) else 15)))
    retrieved = _query_pinecone(qvec, initial_top_k)

    retrieved = rerank_with_topics(question, retrieved)

    retrieved = _dedupe_by_talk(
        retrieved,
        max_chunks_per_talk=1 if is_type2 else (3 if is_type3 else (3 if is_type4 else 2))
    )

    if is_type2 and _num_distinct_talks(retrieved) < 3:
        retrieved2 = _query_pinecone(qvec, 30)
        retrieved2 = rerank_with_topics(question, retrieved2)
        retrieved2 = _dedupe_by_talk(retrieved2, max_chunks_per_talk=1)
        retrieved = retrieved2

    retrieved = retrieved[:TOP_K]
    user_prompt = build_user_prompt(question, retrieved)

    if is_type2:
        titles = select_3_distinct_titles(question, retrieved)
        if not titles or len(titles) != 3:
            final_answer = "I don’t know based on the provided TED data."
        else:
            final_answer = chat_complete(SYSTEM_PROMPT, user_prompt)

            # Clean + validate model output strictly
            raw_lines = [ln.strip() for ln in (final_answer or "").splitlines() if ln.strip()]

            cleaned = []
            for ln in raw_lines:
                # remove bullets/numbering like "1. " or "- "
                ln = re.sub(r"^\s*[-*]?\s*\d*[\.\)]?\s*", "", ln).strip()
                if ln:
                    cleaned.append(ln)

            cleaned = cleaned[:3]
            allowed_titles = {it["title"] for it in retrieved}

            if (
                    len(cleaned) != 3
                    or len(set(cleaned)) != 3
                    or any(t not in allowed_titles for t in cleaned)
            ):
                # fallback to deterministic titles from retrieved context
                final_answer = "\n".join(titles)
            else:
                final_answer = "\n".join(cleaned)
    elif is_type3:
        final_answer = chat_complete(SYSTEM_PROMPT, user_prompt)

        parsed = _parse_type3_answer(final_answer)
        if not _validate_type3_answer(parsed, retrieved):
            # deterministic fallback that stays within retrieved chunk evidence
            final_answer = _fallback_type3(retrieved)
    elif is_type4:
        final_answer = chat_complete(SYSTEM_PROMPT, user_prompt)
        parsed = _parse_type4_answer(final_answer)
        if not _validate_type4_answer(parsed, retrieved):
            final_answer = _fallback_type4(retrieved)
    else:
        final_answer = chat_complete(SYSTEM_PROMPT, user_prompt)

    return {
        "response": final_answer,
        "context": build_context_for_output(retrieved),
        "Augmented_prompt": {
            "System": SYSTEM_PROMPT,
            "User": user_prompt,
        },
    }
