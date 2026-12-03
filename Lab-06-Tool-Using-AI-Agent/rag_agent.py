import ast
import json
import math
import operator
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings


# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

LLM_MODEL = "llama3.2:3b"

AGENT_NAME = "Agent 47"   # <-- change this to rename your agent
EMBED_MODEL = "qwen3-embedding:0.6b"

CHROMA_DIR = Path(r"C:\Users\user\LAB5_RAG_Application\chroma_db")
COLLECTION = "university_documents"

DB_PATH = BASE_DIR / "student_memory.db"

SHORT_TERM_LIMIT = 8   # recent messages kept verbatim
SUMMARY_BATCH = 4      # when older messages overflow, fold them into a summary
TOP_K = 3              # chunks given to the model (fewer = faster)

# --- Speed controls --------------------------------------------
STREAM_ANSWERS = True
FAST_ROUTING = False

# --- Retrieval quality controls --------------------------------
MAX_DISTANCE = 1.15
REQUIRE_KEYWORD_OVERLAP = True

# --- Memory controls -------------------------------------------
DEEP_EXTRACTION = True      # also run the LLM extractor (rules always run)
MEMORY_SHORTCUT = True      # answer "about me" questions straight from memory
MEMORY_TOP_K = 5            # relevant memories injected into every prompt
MEMORY_MIN_SIM = 0.55       # min cosine similarity for a semantic match.
                            # Watch the "[MEMORY] retrieved" lines and tune it.
DUP_SIMILARITY = 0.94       # near-duplicate threshold (cosine)
FORGET_SIMILARITY = 0.75    # min similarity for "forget ..." semantic fallback
MAX_MEMORIES = 300          # old, unimportant memories are pruned past this
RECENCY_HALF_LIFE_DAYS = 45


# ---------------------------------------------------------------
# LLMs + EMBEDDINGS
# ---------------------------------------------------------------

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0,
    num_ctx=4096,
    num_predict=350,
    keep_alive="30m",
)

extractor_llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0,
    num_ctx=2048,
    num_predict=250,
    format="json",
    keep_alive="30m",
)

embeddings = OllamaEmbeddings(model=EMBED_MODEL)


@lru_cache(maxsize=512)
def _embed_cached(text: str):
    return embeddings.embed_query(text)


def embed_text(text: str):
    """Embedding vector or None if embedding is unavailable."""
    try:
        return _embed_cached(text)
    except Exception as error:
        print(f"[MEMORY] Embedding unavailable ({error}); using keywords only.")
        return None


def _cosine(a, b) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------
# KEYWORD HELPERS
# ---------------------------------------------------------------

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am",
    "i", "me", "my", "mine", "you", "your", "do", "does",
    "did", "what", "which", "who", "whom", "where",
    "when", "how", "to", "of", "in", "on", "at", "for",
    "and", "or", "it", "this", "that", "tell", "about",
    "know", "remember", "user", "users", "please", "can",
    "hi", "hello", "im", "main", "give", "show", "list",
}


def _keywords(text: str):
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


def _mstem(word: str) -> str:
    """Light stemmer for memory matching: studies/studying -> study,
    likes/liking/like -> lik."""
    w = word.lower()
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


def _stems(text: str):
    return {_mstem(w) for w in _keywords(text)}


REQUEST_STARTS = {
    "what", "how", "who", "where", "when", "why", "which", "can", "could",
    "is", "are", "do", "does", "did", "will", "would", "should",
    "calculate", "compute", "find", "show", "tell", "list", "explain",
    "search", "open", "create", "give", "summarise", "summarize", "describe",
}


def looks_like_request(text: str) -> bool:
    t = text.strip().lower()
    if not t:
        return True
    first = t.split()[0].strip(",.!:;")
    return t.endswith("?") or first in REQUEST_STARTS


def _split_sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def _without_negations(text: str) -> str:
    sentences = _split_sentences(text)
    keep = [
        x for x in sentences
        if not re.search(r"\b(not|never|no longer)\b|n't", x, re.I)
    ]
    return " ".join(keep)


# ---------------------------------------------------------------
# LONG-TERM MEMORY (SQLite)  - schema, helpers
# ---------------------------------------------------------------

@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def init_db():
    with db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        existing = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
        migrations = {
            "category": "TEXT DEFAULT 'other'",
            "slot": "TEXT",
            "importance": "REAL DEFAULT 0.5",
            "updated_at": "TEXT",
            "last_accessed": "TEXT",
            "access_count": "INTEGER DEFAULT 0",
            "embedding": "TEXT",
        }
        for column, ddl in migrations.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE memories ADD COLUMN {column} {ddl}")


# Facts that can only have ONE value: a newer value replaces the old one.
# Order matters ("studies at" must be tested before "studies").
SLOT_PATTERNS = {
    "name": r"^user'?s name is\b",
    "age": r"^user'?s age is\b|^user is \d+ years old\b",
    "hometown": r"^user'?s hometown is\b|^user is from\b",
    "residence": r"^user (lives|is living|is based) in\b",
    "university": r"^user (attends|goes to|studies at)\b",
    "degree": r"^user (studies|is studying)\b(?! at\b)",
    "year": r"^user is in (their|his|her) \w+ year\b",
}
SLOT_PATTERNS = {k: re.compile(v, re.I) for k, v in SLOT_PATTERNS.items()}
SLOT_ORDER = list(SLOT_PATTERNS)

JUNK_FACT = re.compile(
    r"\b(unknown|not specified|unspecified|n/a|not provided)\b", re.I
)

# Opposite-polarity preferences replace each other
PREF_RE = re.compile(
    r"^user (likes|loves|enjoys|prefers|hates|dislikes)\s+(.+?)\.?$", re.I
)
POLARITY = {"likes": 1, "loves": 1, "enjoys": 1, "prefers": 1,
            "hates": -1, "dislikes": -1}


def _slot_of(content: str):
    for slot, pattern in SLOT_PATTERNS.items():
        if pattern.search(content.strip()):
            return slot
    return None


def _norm_obj(text: str) -> str:
    return " ".join(sorted(_stems(text)))


def _age_days(timestamp) -> float:
    try:
        return max(
            0.0, (datetime.now() - datetime.fromisoformat(timestamp)).total_seconds() / 86400
        )
    except Exception:
        return 0.0


def _recency(row) -> float:
    return 0.5 ** (_age_days(row["updated_at"]) / RECENCY_HALF_LIFE_DAYS)


COLS = ("id, content, category, slot, importance, created_at, updated_at, "
        "last_accessed, access_count, embedding")


def _fetch_rows():
    with db() as conn:
        raw = conn.execute(f"SELECT {COLS} FROM memories ORDER BY id").fetchall()
    rows = []
    for r in raw:
        try:
            emb = json.loads(r[9]) if r[9] else None
        except Exception:
            emb = None
        rows.append({
            "id": r[0],
            "content": r[1],
            "category": r[2] or "other",
            "slot": r[3],
            "importance": r[4] if r[4] is not None else 0.5,
            "created_at": r[5],
            "updated_at": r[6] or r[5],
            "accessed": r[7],
            "count": r[8] or 0,
            "emb": emb,
        })
    return rows


def get_all_memories():
    return _fetch_rows()


def get_profile():
    """Single-valued core facts (name, age, degree...), in a fixed order."""
    rows = [r for r in _fetch_rows() if r["slot"]]
    rows.sort(key=lambda r: SLOT_ORDER.index(r["slot"]) if r["slot"] in SLOT_ORDER else 99)
    return rows


def clear_memories():
    with db() as conn:
        conn.execute("DELETE FROM memories")


def _delete_ids(ids):
    if not ids:
        return
    with db() as conn:
        for mem_id in ids:
            conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))


def consolidate_memories():
    """Startup clean-up + upgrade of old rows: drop junk and exact duplicates,
    keep the newest value of every single-valued fact, fill in missing slot,
    importance and embedding."""
    rows = _fetch_rows()
    if not rows:
        return

    delete_ids, newest, seen = set(), {}, {}
    for r in rows:
        if JUNK_FACT.search(r["content"]):
            delete_ids.add(r["id"])
            continue
        key = r["content"].lower().rstrip(". ")
        if key in seen:
            delete_ids.add(seen[key])
        seen[key] = r["id"]
        slot = r["slot"] or _slot_of(r["content"])
        if slot:
            if slot in newest:
                delete_ids.add(newest[slot])
            newest[slot] = r["id"]

    missing = [r for r in rows if r["emb"] is None and r["id"] not in delete_ids]
    if missing:
        print(f"[MEMORY] Indexing {len(missing)} memories for semantic search...")
    new_embs = {}
    for r in missing:
        emb = embed_text(r["content"])
        if emb:
            new_embs[r["id"]] = json.dumps(emb)

    with db() as conn:
        for mem_id in delete_ids:
            conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
        for r in rows:
            if r["id"] in delete_ids:
                continue
            slot = r["slot"] or _slot_of(r["content"])
            conn.execute(
                "UPDATE memories SET slot = ?, importance = ?, "
                "updated_at = COALESCE(updated_at, created_at), "
                "embedding = COALESCE(?, embedding) WHERE id = ?",
                (slot, 1.0 if slot else r["importance"],
                 new_embs.get(r["id"]), r["id"]),
            )

    if delete_ids:
        print(f"[MEMORY] Cleaned up {len(delete_ids)} outdated/duplicate memories.")


def prune_memories():
    """Keep the DB bounded: drop the least valuable non-profile memories."""
    rows = _fetch_rows()
    if len(rows) <= MAX_MEMORIES:
        return

    def keep_score(r):
        return (r["importance"] * 0.6 + _recency(r) * 0.3
                + min(r["count"], 10) / 10 * 0.1)

    candidates = sorted((r for r in rows if not r["slot"]), key=keep_score)
    excess = len(rows) - MAX_MEMORIES
    ids = [r["id"] for r in candidates[:excess]]
    _delete_ids(ids)
    print(f"[MEMORY] Pruned {len(ids)} low-value memories.")


def save_memory(content: str, category=None, importance=None):
    """Save a fact. Returns 'added', 'updated' or None (duplicate / rejected).

    - exact + near duplicates are merged, not stored twice
    - a new value of a single-valued fact (name, age...) replaces the old one
    - "likes X" replaces "dislikes X" (and vice versa)
    """
    content = re.sub(r"\s+", " ", (content or "").strip())
    if not content or JUNK_FACT.search(content) or len(content) > 300:
        return None
    if not content.endswith((".", "!", "?")):
        content += "."

    slot = _slot_of(content)
    category = category or ("profile" if slot else "other")
    if slot:
        importance = 1.0
    elif importance is None:
        importance = 0.5

    emb = embed_text(content)
    now = _now()
    status = "added"
    new_words = _stems(content)

    with db() as conn:
        rows = conn.execute(
            "SELECT id, content, slot, embedding FROM memories"
        ).fetchall()
        gone = set()

        # 1) exact duplicate
        for mem_id, old, _, _e in rows:
            if old.lower().rstrip(". ") == content.lower().rstrip(". "):
                conn.execute("UPDATE memories SET updated_at = ? WHERE id = ?",
                             (now, mem_id))
                return None

        # 2) single-valued fact: newest value wins
        if slot:
            for mem_id, old, old_slot, _e in rows:
                if (old_slot or _slot_of(old)) == slot:
                    conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
                    gone.add(mem_id)
                    status = "updated"
                    print(f"[MEMORY] Replaced old fact: {old}")

        # 3) opposite preference ("likes X" vs "dislikes X")
        pref = PREF_RE.match(content)
        if pref:
            polarity = POLARITY[pref.group(1).lower()]
            target = _norm_obj(pref.group(2))
            for mem_id, old, _s, _e in rows:
                if mem_id in gone:
                    continue
                old_pref = PREF_RE.match(old)
                if (old_pref
                        and POLARITY[old_pref.group(1).lower()] != polarity
                        and _norm_obj(old_pref.group(2)) == target):
                    conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
                    gone.add(mem_id)
                    status = "updated"
                    print(f"[MEMORY] Replaced conflicting fact: {old}")

        # 4) near duplicate (same meaning, different wording)
        if not slot:
            for mem_id, old, _s, old_emb in rows:
                if mem_id in gone:
                    continue
                old_words = _stems(old)
                union = new_words | old_words
                jaccard = len(new_words & old_words) / len(union) if union else 0.0
                sim = 0.0
                if emb and old_emb:
                    try:
                        sim = _cosine(emb, json.loads(old_emb))
                    except Exception:
                        sim = 0.0
                if jaccard >= 0.8 or (sim >= DUP_SIMILARITY and jaccard >= 0.5):
                    if len(content) >= len(old):   # keep the more specific one
                        conn.execute(
                            "UPDATE memories SET content = ?, embedding = ?, "
                            "updated_at = ? WHERE id = ?",
                            (content, json.dumps(emb) if emb else None, now, mem_id),
                        )
                        return "updated"
                    conn.execute("UPDATE memories SET updated_at = ? WHERE id = ?",
                                 (now, mem_id))
                    return None

        conn.execute(
            "INSERT INTO memories (content, category, slot, importance, "
            "created_at, updated_at, last_accessed, access_count, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)",
            (content, category, slot, float(importance), now, now, now,
             json.dumps(emb) if emb else None),
        )

    prune_memories()
    return status


# ---------------------------------------------------------------
# MEMORY RETRIEVAL (hybrid: semantic + keyword + importance + recency)
# ---------------------------------------------------------------

def search_memories(query: str, k: int = MEMORY_TOP_K, touch: bool = True):
    rows = _fetch_rows()
    if not rows:
        return []

    q_words = _stems(query)
    q_emb = embed_text(query)
    scored = []

    for r in rows:
        kw = (len(q_words & _stems(r["content"])) / len(q_words)) if q_words else 0.0
        has_emb = bool(q_emb and r["emb"])
        sim = _cosine(q_emb, r["emb"]) if has_emb else 0.0

        if not (sim >= MEMORY_MIN_SIM or kw >= 0.34):
            continue

        if has_emb:
            score = 0.55 * sim + 0.30 * kw + 0.10 * r["importance"] + 0.05 * _recency(r)
        else:
            score = 0.70 * kw + 0.20 * r["importance"] + 0.10 * _recency(r)
        scored.append((score, sim, kw, r))

    scored.sort(key=lambda item: -item[0])
    top = scored[:k]

    if top:
        print("[MEMORY] retrieved: " + "; ".join(
            f"{r['content'][:40]}.. (sim {s:.2f}, kw {w:.2f})" for _, s, w, r in top
        ))

    if touch and top:
        with db() as conn:
            for _, _, _, r in top:
                conn.execute(
                    "UPDATE memories SET access_count = access_count + 1, "
                    "last_accessed = ? WHERE id = ?", (_now(), r["id"]),
                )
    return [r for _, _, _, r in top]


def _fmt_memory(r) -> str:
    if r["category"] == "episode":
        return f"- {r['content']}"
    return f"- {r['content']}"


# ---------------------------------------------------------------
# MEMORY EXTRACTION (rules first, LLM second, then validated)
# ---------------------------------------------------------------

FIRST_PERSON = re.compile(r"\b(i|im|my|me|myself)\b", re.I)


def _clean_value(v: str) -> str:
    return re.sub(r"\s+", " ", v).strip(" .,!;:'\"")


def _smart_title(v: str) -> str:
    return v.title() if v.islower() else v


NAME_REJECT = {"not", "later", "back", "maybe", "when", "if", "please", "a",
               "an", "the", "tomorrow", "now", "again", "soon", "whatever"}


def _fix_name(v: str) -> str:
    words = v.split()
    while words and words[-1].lower() in {"and", "but", "i", "im", "who", "so"}:
        words.pop()
    return " ".join(words)


_VALUE = r"([A-Za-z][A-Za-z0-9 .'&/-]{1,40}?)"
_END = r"(?=[.,!;]|$|\s+(?:and|but|because|so)\b)"

_RULES = [
    {   # name
        "re": re.compile(
            r"(?i:\b(?:my name is|my name's|call me|i am called|i'm called))\s+"
            r"([A-Za-z][\w'-]*(?:\s+[A-Z][\w'-]*)?)"),
        "fmt": "User's name is {}.", "cat": "profile", "imp": 1.0,
        "title": True, "fix": _fix_name,
        "check": lambda v: bool(v) and v.split()[0].lower() not in NAME_REJECT,
    },
    {   # age
        "re": re.compile(
            r"(?i:\bi(?:'m| am)\s+(\d{1,2})\s+years?\s+old\b|\bmy age is\s+(\d{1,2})\b)"),
        "fmt": "User's age is {}.", "cat": "profile", "imp": 1.0,
        "check": lambda v: v.isdigit() and 5 <= int(v) <= 100,
    },
    {   # university
        "re": re.compile(
            r"(?i:\bi\s+(?:go to|attend|study at|am a student at|'m a student at))\s+"
            + _VALUE + _END),
        "fmt": "User attends {}.", "cat": "academic", "imp": 0.9,
        "title": True,
        "check": lambda v: bool(re.search(
            r"(?i)univers|college|institut|school|academy|\b[A-Z]{2,}\b", v)),
    },
    {   # degree / subject
        "re": re.compile(
            r"(?i:\bi(?:'m| am)\s+studying|\bi\s+study)\s+(?!at\b)" + _VALUE + _END),
        "fmt": "User studies {}.", "cat": "academic", "imp": 0.9,
        "title": True,
        "check": lambda v: v.lower() not in {"hard", "a lot", "much", "late",
                                             "every day", "now", "more"},
    },
    {   # year of study
        "re": re.compile(
            r"(?i:\bi(?:'m| am)\s+(?:a\s+|in my\s+|in the\s+)?)"
            r"(first|second|third|fourth|final|1st|2nd|3rd|4th)[- ]year"),
        "fmt": "User is in their {} year.", "cat": "academic", "imp": 0.9,
    },
    {   # hometown
        "re": re.compile(r"(?i:\bi(?:'m| am) from)\s+" + _VALUE + _END),
        "fmt": "User is from {}.", "cat": "profile", "imp": 0.9, "title": True,
    },
    {   # residence
        "re": re.compile(
            r"(?i:\bi\s+(?:live in|am living in|'m living in|am based in|'m based in))\s+"
            + _VALUE + _END),
        "fmt": "User lives in {}.", "cat": "profile", "imp": 0.8, "title": True,
    },
    {   # goals
        "re": re.compile(
            r"(?i:\bi\s+(?:want to|plan to|would like to|'d like to|hope to)"
            r"|\bmy goal is to)\s+(.+?)(?=[.!;]|$)"),
        "fmt": "User wants to {}.", "cat": "goal", "imp": 0.7,
        "check": lambda v: v.split()[0].lower() not in {
            "know", "ask", "check", "calculate", "search", "find", "tell", "see"},
    },
]

PREF_VERBS = {"like": "likes", "love": "loves", "enjoy": "enjoys",
              "prefer": "prefers", "hate": "hates", "dislike": "dislikes"}
_PREF_END = r"(?=[.,!;]|$|\s+(?:but|because|and i)\b)"
PREF_STMT = re.compile(
    r"(?i)\bi\s+(?:really\s+|also\s+|absolutely\s+)?"
    r"(like|love|enjoy|prefer|hate|dislike)\s+(.+?)" + _PREF_END)
DONT_LIKE = re.compile(
    r"(?i)\bi\s+(?:do not|don't|dont)\s+(?:really\s+)?(?:like|enjoy|love)\s+(.+?)"
    + _PREF_END)


def rule_extract(sentence: str):
    """High-precision regex extraction: [(fact, category, importance), ...]"""
    s = sentence.strip()
    out = []

    for rule in _RULES:
        m = rule["re"].search(s)
        if not m:
            continue
        value = _clean_value(next((g for g in m.groups() if g), ""))
        if rule.get("fix"):
            value = rule["fix"](value)
        if not value:
            continue
        if rule.get("title"):
            value = _smart_title(value)
        if rule.get("check") and not rule["check"](value):
            continue
        out.append((rule["fmt"].format(value), rule["cat"], rule["imp"]))

    for m in DONT_LIKE.finditer(s):
        obj = _clean_value(m.group(1))
        if obj:
            out.append((f"User dislikes {obj}.", "preference", 0.6))
    for m in PREF_STMT.finditer(s):
        obj = _clean_value(m.group(2))
        if obj:
            out.append((f"User {PREF_VERBS[m.group(1).lower()]} {obj}.",
                        "preference", 0.6))
    return out


EXTRACT_PROMPT = """
Extract facts that the USER states about THEMSELVES in the message below
(name, age, degree, university, interests, preferences, goals, plans, events).

Rules:
- Write each fact as a short third-person sentence starting with "User".
- Only include facts explicitly stated. Never guess or add details.
- Ignore questions, greetings, maths and general chat.
- Today's date is __TODAY__. Convert relative dates ("tomorrow", "next Friday")
  into absolute dates.
- category is one of: profile, academic, preference, goal, event, other.
- importance is 1 (trivial) to 5 (very important).
- If there is nothing to remember, return an empty list.

Return ONLY JSON in this exact form:
{"facts": [{"fact": "User ...", "category": "event", "importance": 3}]}

Example message: "I have a database exam on Friday and I hate mornings"
Example output: {"facts": [
 {"fact": "User has a database exam on Friday.", "category": "event", "importance": 4},
 {"fact": "User hates mornings.", "category": "preference", "importance": 2}]}

User message:
"""

GROUND_IGNORE = {"has", "have", "had", "wants", "want", "is", "are", "was"}
CATEGORIES = {"profile", "academic", "preference", "goal", "event", "other"}


def _is_grounded(fact: str, message: str) -> bool:
    """Reject LLM facts whose content words are not in the user's message
    (protects the memory from hallucinations of a small model)."""
    f = {_mstem(w) for w in _keywords(fact)
         if not w.isdigit() and w not in GROUND_IGNORE}
    if not f:
        return False
    m = {_mstem(w) for w in re.findall(r"[a-zA-Z0-9]+", message.lower())}
    hit = sum(1 for w in f
              if w in m or (len(w) >= 5 and any(t.startswith(w[:5]) for t in m)))
    return hit / len(f) >= 0.5


def extract_memories(user_input: str):
    """LLM extraction -> [(fact, category, importance)] (validated)."""
    try:
        prompt = EXTRACT_PROMPT.replace("__TODAY__", datetime.now().strftime("%A, %Y-%m-%d"))
        raw = extractor_llm.invoke(prompt + user_input).content
        facts = json.loads(raw).get("facts", [])
    except Exception as error:
        print(f"[MEMORY EXTRACTION ERROR] {error}")
        return []

    out = []
    for item in facts:
        if isinstance(item, str):
            item = {"fact": item}
        if not isinstance(item, dict):
            continue
        fact = str(item.get("fact", "")).strip()
        if (not fact.startswith("User") or JUNK_FACT.search(fact)
                or not _is_grounded(fact, user_input)):
            continue
        category = item.get("category") if item.get("category") in CATEGORIES else "other"
        try:
            importance = min(max(float(item.get("importance", 3)), 1), 5) / 5
        except (TypeError, ValueError):
            importance = 0.6
        out.append((fact, category, importance))
    return out


def update_long_term_memory(user_input: str):
    """Learn from a message. Every sentence is handled separately, so
    'My name is Sam. What is 2+2?' still saves the name.
    Returns the list of newly saved/updated facts."""
    sentences = _split_sentences(user_input)
    statements = [s for s in sentences if not looks_like_request(s)]

    if not statements:
        print("\n[MEMORY] No new information to save.")
        return []

    candidates = []
    for s in statements:
        candidates += rule_extract(s)

    personal = " ".join(s for s in statements if FIRST_PERSON.search(s))
    if DEEP_EXTRACTION and personal:
        cleaned = _without_negations(personal)
        if cleaned:
            candidates += extract_memories(cleaned)

    new_facts, seen = [], set()
    for fact, category, importance in candidates:
        key = fact.lower().rstrip(".")
        if key in seen:
            continue
        seen.add(key)
        if save_memory(fact, category, importance):
            new_facts.append(fact)

    if new_facts:
        print("\n[NEW MEMORIES DETECTED]")
        for fact in new_facts:
            print(f"[SAVED] {fact}")
    else:
        print("\n[MEMORY] No new information to save.")
    return new_facts


# ---------------------------------------------------------------
# MEMORY EDITING: corrections, "remember ...", "forget ..."
# ---------------------------------------------------------------

DELETE_VERB = re.compile(
    r"(?:^|[.!?]\s*|,\s*|\band\s+)(?:please\s+)?(remove|delete|forget|erase)\b",
    re.I,
)
FORGET_IGNORE = {
    "remove", "delete", "forget", "erase", "as", "my", "name", "from", "memory",
    "memories", "that", "the", "please", "and", "is", "not", "user", "me",
    "about", "of", "i", "am", "was", "to", "it",
}
SLOT_NOUNS = {"name": "name", "age": "age", "hometown": "hometown",
              "residence": "residence", "university": "university",
              "degree": "degree", "year": "year", "home": "hometown"}

REMEMBER_RE = re.compile(
    r"^\s*(?:please\s+)?(?:remember|note|keep in mind)(?:\s+that)?[:,]?\s+(.+)$",
    re.I | re.S,
)
FORGET_ALL_RE = re.compile(
    r"\b(forget|erase|delete|clear|wipe)\s+(everything|all)\b", re.I)

# "My name is not Alex, it's Andrew"
NEG_FACT_RE = re.compile(
    r"(?i)\b(?:my|user'?s)\s+(name|age|hometown|degree|university)\s+is\s+not\s+"
    r"([A-Za-z0-9][\w .'-]*?)\s*(?:[,;.]\s*(?:but\s+)?(?:it'?s|it is|actually)\s+"
    r"([A-Za-z0-9][\w .'-]*?))?\s*(?:[.!]|$)"
)
NEG_TEMPLATES = {
    "name": ("name", "User's name is {}."),
    "age": ("age", "User's age is {}."),
    "hometown": ("hometown", "User's hometown is {}."),
    "degree": ("degree", "User studies {}."),
    "university": ("university", "User attends {}."),
}

pending_forget_all = False


def delete_memories_matching(text: str):
    """Delete the stored facts the text refers to. Precise first (every key
    word must appear in the fact), semantic fallback second, slot nouns last
    ('forget my name'). Returns the deleted fact texts."""
    rows = _fetch_rows()
    words = {
        _mstem(w) for w in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if w not in FORGET_IGNORE and len(w) > 1
    }

    matches = []
    if words:
        for r in rows:
            mem_words = {_mstem(w) for w in re.findall(r"[a-z0-9]+", r["content"].lower())}
            if words <= mem_words:
                matches.append(r)
        if not matches:
            q_emb = embed_text(text)
            best, best_sim = None, 0.0
            for r in rows:
                sim = _cosine(q_emb, r["emb"]) if q_emb and r["emb"] else 0.0
                if sim > best_sim:
                    best, best_sim = r, sim
            if best and best_sim >= FORGET_SIMILARITY:
                matches = [best]
    else:
        for word in re.findall(r"[a-z]+", text.lower()):
            slot = SLOT_NOUNS.get(word)
            if slot:
                matches = [r for r in rows if r["slot"] == slot]
                break

    _delete_ids([r["id"] for r in matches])
    return [r["content"] for r in matches]


def handle_memory_commands(user_input: str):
    """Explicit memory instructions. Returns an answer, or None if the message
    is not a memory command (normal processing continues)."""
    global pending_forget_all
    text = user_input.strip()

    # confirmation of "forget everything"
    if pending_forget_all:
        pending_forget_all = False
        low = text.lower().strip(" .!")
        if low in {"y", "yes", "confirm", "sure", "yes please", "do it"}:
            clear_memories()
            short_term_memory.clear()
            return "Done - I erased everything I remembered about you."
        if low in {"n", "no", "cancel", "no thanks"}:
            return "Okay, I kept all your memories."

    if FORGET_ALL_RE.search(text) and not text.endswith("?"):
        pending_forget_all = True
        return "Are you sure you want me to erase EVERYTHING I remember about you? (yes/no)"

    # "My name is not Alex, it's Andrew"
    neg = NEG_FACT_RE.search(text)
    if neg:
        noun, wrong, right = neg.group(1).lower(), neg.group(2), neg.group(3)
        slot, template = NEG_TEMPLATES[noun]
        wrong_words = {_mstem(w) for w in re.findall(r"[a-z0-9]+", wrong.lower())}
        removed = []
        for r in _fetch_rows():
            if r["slot"] == slot:
                mem_words = {_mstem(w) for w in re.findall(r"[a-z0-9]+", r["content"].lower())}
                if wrong_words <= mem_words:
                    _delete_ids([r["id"]])
                    removed.append(r["content"])
                    print(f"[DELETED] {r['content']}")
        parts = ["Removed: " + "; ".join(removed) if removed
                 else "I didn't have that stored, so nothing to remove."]
        if right:
            value = _smart_title(_clean_value(right)) if noun in {"name", "hometown"} \
                else _clean_value(right)
            fact = template.format(value)
            if save_memory(fact, "profile", 1.0):
                parts.append("Saved: " + fact)
        return "Got it. " + " ".join(parts)

    # "remember that ..."
    remember = REMEMBER_RE.match(text)
    if remember and not text.endswith("?"):
        payload = remember.group(1).strip()
        new_facts = update_long_term_memory(payload)
        if not new_facts:
            note = f"User noted: {payload}"
            if save_memory(note, "note", 0.8):
                new_facts = [note]
        return ("Noted - I'll remember: " + "; ".join(new_facts)) if new_facts \
            else "I already knew that."

    # "forget X" / "My name is Andrew. Remove Alex as my name."
    delete = DELETE_VERB.search(text)
    if delete and not text.endswith("?"):
        before = _without_negations(text[: delete.start(1)])
        removed = delete_memories_matching(text[delete.end(1):])
        for fact in removed:
            print(f"[DELETED] {fact}")
        saved = update_long_term_memory(before) if before.strip() else []

        parts = ["Done - I removed: " + "; ".join(removed) if removed
                 else "I couldn't find a stored memory matching that."]
        if saved:
            parts.append("I also saved: " + "; ".join(saved))
        return " ".join(parts)

    return None


# ---------------------------------------------------------------
# SHORT-TERM MEMORY + ROLLING SUMMARY
# ---------------------------------------------------------------

short_term_memory = []
conversation_summary = ""


def _fold_summary(old_messages):
    """Compress messages that fell out of short-term memory into a summary."""
    global conversation_summary
    transcript = "\n".join(
        f"{'Student' if isinstance(m, HumanMessage) else 'Assistant'}: "
        f"{str(m.content)[:300]}" for m in old_messages
    )
    prompt = (
        "Update the running summary of a conversation between a student and an "
        "AI assistant. Max 80 words. Keep topics, decisions and personal facts. "
        "Output ONLY the new summary.\n\n"
        f"CURRENT SUMMARY:\n{conversation_summary or '(none)'}\n\n"
        f"NEW MESSAGES:\n{transcript}"
    )
    try:
        text = llm.invoke([HumanMessage(content=prompt)]).content.strip()
        if text:
            conversation_summary = text
            print("[SHORT-TERM MEMORY] Older messages folded into summary.")
    except Exception as error:
        print(f"[SUMMARY ERROR] {error}")


def update_short_term(user_input: str, answer: str):
    short_term_memory.append(HumanMessage(content=user_input))
    short_term_memory.append(AIMessage(content=answer))
    if len(short_term_memory) > SHORT_TERM_LIMIT + SUMMARY_BATCH:
        old = short_term_memory[:-SHORT_TERM_LIMIT]
        del short_term_memory[:-SHORT_TERM_LIMIT]
        _fold_summary(old)
    print("\n[SHORT-TERM MEMORY] Conversation updated.")


def end_session():
    """Store a one-line 'episode' memory of this conversation so the agent
    remembers what you worked on last time."""
    if len(short_term_memory) < 4 and not conversation_summary:
        return
    recent = "\n".join(
        f"{'Student' if isinstance(m, HumanMessage) else 'Assistant'}: {str(m.content)[:200]}"
        for m in short_term_memory[-6:]
    )
    prompt = (
        "In ONE sentence starting with 'The user', summarise what the student "
        "discussed or asked in this conversation. Mention only what was "
        "actually said.\n\n"
        f"EARLIER SUMMARY: {conversation_summary or '(none)'}\n\nRECENT:\n{recent}"
    )
    try:
        line = llm.invoke([HumanMessage(content=prompt)]).content.strip().split("\n")[0]
        if line:
            save_memory(f"On {datetime.now():%Y-%m-%d}: {line[:250]}", "episode", 0.3)
            print("[MEMORY] Session summary saved.")
    except Exception as error:
        print(f"[SESSION SUMMARY ERROR] {error}")


def build_memory_context(query: str) -> str:
    """Memory block injected into the system prompt on EVERY turn, so the agent
    knows the user without having to choose to call a tool."""
    parts = []

    profile = get_profile()
    if profile:
        parts.append("Core profile:\n" + "\n".join(_fmt_memory(r) for r in profile))

    hits = [r for r in search_memories(query, k=MEMORY_TOP_K) if not r["slot"]]
    if hits:
        parts.append("Other relevant memories:\n" + "\n".join(_fmt_memory(r) for r in hits))

    if conversation_summary:
        parts.append("Earlier in this conversation:\n" + conversation_summary)

    if not parts:
        return ""
    return ("\n\nLONG-TERM MEMORY (facts you already know about the user; "
            "use them directly for personal questions and to personalise "
            "answers; never contradict them):\n" + "\n\n".join(parts))


# ---------------------------------------------------------------
# RAG KNOWLEDGE BASE (EXISTING LAB 5 CHROMADB)
# ---------------------------------------------------------------

print("[RAG] Connecting to existing Lab 5 ChromaDB...")

if not CHROMA_DIR.is_dir():
    raise FileNotFoundError(f"ChromaDB folder not found: {CHROMA_DIR}")

vectorstore = Chroma(
    collection_name=COLLECTION,
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR),
)

document_count = vectorstore._collection.count()

if document_count == 0:
    raise RuntimeError(f"The ChromaDB collection '{COLLECTION}' is empty.")

print("[RAG] Connected successfully!")
print(f"[RAG] Collection: {COLLECTION}")
print(f"[RAG] Stored document chunks: {document_count}")


# ---------------------------------------------------------------
# TOOLS
# ---------------------------------------------------------------

# ---- TOOL 1: CALCULATOR ---------------------------------------

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](
            _safe_eval(node.left), _safe_eval(node.right)
        )

    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))

    raise ValueError("Unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Perform mathematical calculations.

    Use for ANY mathematical calculation.
    The expression uses digits and + - * / only. Example: 25*4
    """
    clean = (
        expression.replace("×", "*")
        .replace("x", "*")
        .replace("X", "*")
        .replace("÷", "/")
        .replace("^", "**")
        .replace(" ", "")
    )

    try:
        result = _safe_eval(ast.parse(clean, mode="eval"))
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return f"{clean} = {result}"
    except Exception:
        return f"Could not calculate: {expression}"


# ---- TOOL 2: STUDENT MEMORY SEARCH ----------------------------

GENERIC_ME = re.compile(
    r"\b(about me|know about me|know me|remember about me|"
    r"everything|all you know|who am i|what am i)\b", re.I)


@tool
def search_student_memory(query: str) -> str:
    """Search long-term memory for information previously stored
    about the user, including their name, degree, interests,
    preferences, plans and past conversations. Use when the user
    asks about themselves or something they previously shared.
    """
    hits = search_memories(query, k=6)
    profile = get_profile()
    lines, seen = [], set()

    def add(r):
        if r["id"] not in seen:
            seen.add(r["id"])
            lines.append(_fmt_memory(r))

    if GENERIC_ME.search(query):
        for r in profile:
            add(r)
        rest = sorted((r for r in _fetch_rows() if not r["slot"]),
                      key=lambda r: -(r["importance"] * 0.7 + _recency(r) * 0.3))
        for r in rest[:8]:
            add(r)
    else:
        for r in hits:
            add(r)

    if not lines:
        return "No matching memories found."
    return "Stored information about the user:\n" + "\n".join(lines)


# ---- TOOL 3: UNIVERSITY RAG SEARCH ----------------------------

last_sources = []


def _stem(word: str) -> str:
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


def _is_relevant(query_words, text: str) -> bool:
    """True if at least one query keyword appears as a WORD in the chunk.
    Long words also match by prefix (program -> programme)."""
    if not query_words:
        return True
    tokens = {_stem(t) for t in re.findall(r"[a-zA-Z0-9]+", text.lower())}
    for word in (_stem(w) for w in query_words):
        if word in tokens:
            return True
        if len(word) >= 6 and any(t.startswith(word) for t in tokens):
            return True
    return False


@tool
def search_university_knowledge(query: str) -> str:
    """Search the existing university knowledge base stored
    in Lab 5 ChromaDB.

    Use for questions about university information, assessment
    briefs, lab sheets, modules, courses, policies, rules,
    regulations and academic documents.
    """
    print(f"\n[EXECUTING] Searching university knowledge for: '{query}'...")

    try:
        results = vectorstore.similarity_search_with_score(query, k=TOP_K * 2)
    except Exception as error:
        return f"Knowledge base error: {error}"

    print(f"[RAG] distances: {[round(score, 3) for _, score in results]}")

    if MAX_DISTANCE is not None:
        results = [(d, s) for d, s in results if s <= MAX_DISTANCE]

    if REQUIRE_KEYWORD_OVERLAP:
        query_words = _keywords(query)
        results = [
            (d, s) for d, s in results
            if _is_relevant(query_words, d.page_content)
        ]

    docs = [d for d, _ in results][:TOP_K]

    last_sources.clear()

    if not docs:
        return "No relevant information found in the university knowledge base."

    parts = []
    for index, document in enumerate(docs, start=1):
        source = Path(document.metadata.get("source", "unknown")).name
        page = document.metadata.get("page")
        page_label = page + 1 if isinstance(page, int) else "N/A"

        if (source, page_label) not in last_sources:
            last_sources.append((source, page_label))

        content = document.page_content.strip()
        if len(content) > 500:
            content = content[:500] + "..."

        parts.append(
            f"Result {index}\n"
            f"Source: {source}\n"
            f"Page: {page_label}\n"
            f"Content:\n{content}"
        )

    return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------
# REGISTER TOOLS
# ---------------------------------------------------------------

tools = [calculator, search_student_memory, search_university_knowledge]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)


# ---------------------------------------------------------------
# SYSTEM PROMPT
# ---------------------------------------------------------------

SYSTEM_PROMPT = """
You are __NAME__, an intelligent university student assistant
with memory and access to a university knowledge base.

AVAILABLE TOOLS:

1. calculator:
Use for ANY mathematical calculation.
Never calculate mathematical answers yourself.

2. search_student_memory:
Use when the user asks about themselves or something
they previously shared and the answer is not already in
the LONG-TERM MEMORY section below.

3. search_university_knowledge:
Use for questions about the university, assessment briefs,
lab sheets, degree programmes, modules, courses, policies
or academic documents.

RULES:

- Use the appropriate tool whenever necessary.
- Never invent personal or university information.
- If a LONG-TERM MEMORY section is present, treat it as true knowledge
  about the user: use it directly for personal questions (name, degree,
  interests, plans) and address the user by name when natural.
- For university questions, answer ONLY using the retrieved document
  content. Do not add items that are not in the retrieved text.
- If the retrieved text is not clearly about the question, or the tool
  says nothing relevant was found, reply exactly:
  "I could not find this information in the available documents."
- Mention the document source and page when available.
- If neither memory nor the memory tool has the answer, say you do not
  know yet.
- When the user simply tells you something about themselves, just
  acknowledge it warmly. Do not call any tool.
- Never write a tool call as text. Either call the tool properly or answer.
- Use conversation history for context.
- Keep answers clear, friendly and concise.
- Your name is __NAME__. If the user asks who you are or what your name
  is, introduce yourself by that name.
"""

SYSTEM_PROMPT = SYSTEM_PROMPT.replace("__NAME__", AGENT_NAME)


# ---------------------------------------------------------------
# HELPERS FOR THE AGENT LOOP
# ---------------------------------------------------------------

def _parse_text_tool_call(content: str):
    """Small models sometimes print a tool call as JSON text instead of making
    a real tool call. Detect that and return (name, args), otherwise None."""
    text = (content or "").strip()
    if not text.startswith("{"):
        return None

    name_match = re.search(r'"name"\s*:\s*"(\w+)"', text)
    if not name_match or name_match.group(1) not in tool_map:
        return None

    args = {}
    params = re.search(r'"(?:parameters|arguments)"\s*:\s*\{(.*)', text, re.S)
    if params:
        for key, value in re.findall(
            r'"(\w+)"\s*:\s*"((?:[^"\\]|\\.)*)"', params.group(1)
        ):
            args[key] = value.replace('\\"', '"')

    return name_match.group(1), args


def _run_tool(name: str, args: dict) -> str:
    print(f"\n[TOOL SELECTED] {name}")
    print(f"[TOOL ARGUMENTS] {args}")

    if name in tool_map:
        try:
            result = tool_map[name].invoke(args)
        except Exception as error:
            result = f"Tool error: {error}"
    else:
        result = f"Unknown tool: {name}"

    print(f"[TOOL RESULT] {result}")
    return str(result)


def _acknowledge_facts(user_input: str, new_facts) -> str:
    """Friendly reply when the user just shared personal information."""
    prompt = (
        "The user shared personal information and it has been saved to "
        "memory. Reply with ONE short, friendly sentence acknowledging it. "
        "Do not call any tool.\n\n"
        f"User said: {user_input}\n"
        f"Saved: {'; '.join(new_facts)}"
    )
    try:
        reply = llm.invoke([SystemMessage(content=SYSTEM_PROMPT),
                            HumanMessage(content=prompt)]).content.strip()
        return reply or "Got it, I'll remember that!"
    except Exception:
        return "Got it, I'll remember that!"


printed_live = False


def _generate(prompt: str) -> str:
    """Call the LLM; stream the text to the screen as it is produced."""
    global printed_live
    messages = [HumanMessage(content=prompt)]

    if not STREAM_ANSWERS:
        return llm.invoke(messages).content.strip()

    print(f"\n{AGENT_NAME}: ", end="", flush=True)
    parts = []
    for chunk in llm.stream(messages):
        if chunk.content:
            print(chunk.content, end="", flush=True)
            parts.append(chunk.content)
    printed_live = True
    return "".join(parts).strip()


GROUNDED_TOOLS = {"search_university_knowledge", "search_student_memory"}

NOT_FOUND = "I could not find this information in the available documents."
MEMORY_NOT_FOUND = ("I don't know that about you yet - tell me and "
                    "I'll remember it.")


def _grounded_answer(user_input: str, tool_name: str, result: str) -> str:
    """Write the final answer for a retrieval tool using a strict prompt, so
    the small model cannot add outside knowledge. Sources are added in code."""
    global printed_live

    if tool_name == "search_university_knowledge":
        if result.startswith("No relevant information"):
            return NOT_FOUND

        prompt = (
            "Answer the question using ONLY the context below. Do not use any "
            "outside knowledge and do not add items that are not in the "
            "context. If the context does not answer the question, reply "
            f'exactly: "{NOT_FOUND}"\n'
            "Be concise. Use bullet points only for items the context "
            "actually lists.\n\n"
            f"CONTEXT:\n{result}\n\nQUESTION: {user_input}"
        )
    else:
        if result.startswith("No matching"):
            return MEMORY_NOT_FOUND

        prompt = (
            "Answer the question in ONE or TWO short sentences using ONLY the "
            "stored facts below, speaking directly to the user ('you'). If "
            "they do not contain the answer, say you do not know yet.\n\n"
            f"STORED FACTS:\n{result}\n\nQUESTION: {user_input}"
        )

    try:
        answer = _generate(prompt)
    except Exception as error:
        return f"Sorry, something went wrong: {error}"

    if not answer:
        printed_live = False
        answer = NOT_FOUND if tool_name == "search_university_knowledge" else (
            MEMORY_NOT_FOUND
        )

    if (
        tool_name == "search_university_knowledge"
        and last_sources
        and NOT_FOUND not in answer
    ):
        files = {}
        for name, page in last_sources:
            files.setdefault(name, []).append(str(page))
        lines = [f"- {n} (page {', '.join(p)})" for n, p in files.items()]
        suffix = "\n\nSources:\n" + "\n".join(lines)
        answer += suffix
        if printed_live:
            print(suffix, end="")

    return answer


# ---------------------------------------------------------------
# ROUTING HELPERS
# ---------------------------------------------------------------

IDENTITY_Q = re.compile(
    r"\b(your name|who are you|what are you|who am i (talking|speaking|chatting) to|"
    r"what should i call you|what do i call you|introduce yourself|"
    r"tell me about yourself|are you (an? )?(ai|bot|robot|human))\b",
    re.I,
)


def _identity_answer() -> str:
    return (
        f"I'm {AGENT_NAME}, your university AI assistant. I can do "
        "calculations, remember things you tell me about yourself, and "
        "search the university documents for you."
    )


UNI_HINTS = re.compile(
    r"\b(university|module|modules|course|courses|coursework|lab|labs|"
    r"assessment|brief|policy|policies|degree|programme|program|exam|exams|"
    r"syllabus|marking|rubric|handbook|deadline|submission)\b",
    re.I,
)
MATH_EXPR = re.compile(
    r"\d[\d\s\.\+\-\*/x×÷\^\(\)]*[\+\-\*/x×÷\^][\d\s\.\+\-\*/x×÷\^\(\)]*\d"
)
# Questions that are about the USER (answered straight from memory)
SELF_Q = re.compile(
    r"\b(my|myself)\b|\babout me\b|\b(do|did|am|have) i\b|\bwhat i\b|"
    r"\b(remember|know) me\b",
    re.I,
)


def _fast_route(text: str):
    """Pick a tool with simple rules. Returns (tool_name, args) or None."""
    match = MATH_EXPR.search(text)
    if match:
        return "calculator", {"expression": match.group(0).strip()}
    if UNI_HINTS.search(text):
        return "search_university_knowledge", {"query": text}
    if re.search(r"\b(my|me|myself)\b", text, re.I):
        return "search_student_memory", {"query": text}
    return None


# ---------------------------------------------------------------
# AGENT LOOP
# ---------------------------------------------------------------

def run_agent(user_input: str, max_steps: int = 5) -> str:

    # 0. Explicit memory commands (remember / forget / corrections)
    command_answer = handle_memory_commands(user_input)
    if command_answer is not None:
        update_short_term(user_input, command_answer)
        return command_answer

    # 1. Learn from the message (every statement sentence is processed)
    new_facts = update_long_term_memory(user_input)

    # Questions about the assistant itself
    if IDENTITY_Q.search(user_input):
        answer = _identity_answer()
        update_short_term(user_input, answer)
        return answer

    # Pure statement about the user (no question / command) -> acknowledge
    has_request = any(looks_like_request(s) for s in _split_sentences(user_input))
    if new_facts and not has_request:
        answer = _acknowledge_facts(user_input, new_facts)
        update_short_term(user_input, answer)
        return answer

    # Questions about the user -> answer straight from memory (reliable,
    # does not depend on the small model choosing the right tool)
    if (
        MEMORY_SHORTCUT
        and looks_like_request(user_input)
        and SELF_Q.search(user_input)
        and not UNI_HINTS.search(user_input)
        and not MATH_EXPR.search(user_input)
    ):
        result = _run_tool("search_student_memory", {"query": user_input})
        answer = _grounded_answer(user_input, "search_student_memory", result)
        update_short_term(user_input, answer)
        return answer

    # Fast path: rule-based tool choice
    if FAST_ROUTING and looks_like_request(user_input):
        routed = _fast_route(user_input)
        if routed:
            name, args = routed
            result = _run_tool(name, args)
            if name in GROUNDED_TOOLS:
                answer = _grounded_answer(user_input, name, result)
            else:
                value = result.split("=")[-1].strip() if "=" in result else result
                answer = f"The result is {value}."
            update_short_term(user_input, answer)
            return answer

    # 2. Working memory = system prompt + LONG-TERM MEMORY + recent chat
    working_memory = [
        SystemMessage(content=SYSTEM_PROMPT + build_memory_context(user_input))
    ]
    working_memory += short_term_memory
    working_memory.append(HumanMessage(content=user_input))

    answer = "Sorry, I could not finish the task."
    last_tool_result = None

    # 3. Execute the agent loop.
    for _ in range(max_steps):

        response = llm_with_tools.invoke(working_memory)
        working_memory.append(response)

        if not response.tool_calls:

            parsed = _parse_text_tool_call(response.content)

            if parsed is None:
                answer = (response.content or "").strip()
                if not answer and last_tool_result:
                    answer = last_tool_result
                elif not answer:
                    answer = "Sorry, I could not produce an answer."
                break

            name, args = parsed
            result = _run_tool(name, args)
            last_tool_result = result

            if name in GROUNDED_TOOLS:
                answer = _grounded_answer(user_input, name, result)
                break

            working_memory.pop()
            working_memory.append(
                HumanMessage(
                    content=(
                        f"Tool result from {name}:\n{result}\n\n"
                        "Now answer my original question using ONLY this "
                        "result. If it is not relevant, say you could not "
                        "find the information."
                    )
                )
            )
            continue

        grounded = None

        for call in response.tool_calls:
            result = _run_tool(call["name"], call["args"])
            last_tool_result = result

            working_memory.append(
                ToolMessage(content=result, tool_call_id=call["id"])
            )

            if call["name"] in GROUNDED_TOOLS:
                grounded = (call["name"], result)

        if grounded:
            answer = _grounded_answer(user_input, *grounded)
            break

    # 4. Update short-term memory.
    update_short_term(user_input, answer)

    return answer


# ---------------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------------

if __name__ == "__main__":

    init_db()
    consolidate_memories()

    print("\n" + "=" * 50)
    print(f"       {AGENT_NAME.upper()} - UNIVERSITY AI AGENT")
    print("=" * 50)

    print("SHORT-TERM MEMORY + ROLLING SUMMARY")
    print("LONG-TERM SEMANTIC MEMORY (SQLite)")
    print("WORKING MEMORY")
    print("RAG KNOWLEDGE BASE")

    print("=" * 50)

    print("\nAvailable Tools:")
    print("1. Calculator")
    print("2. Student Memory Search")
    print("3. University RAG Search")

    print("\nCommands: 'memories', 'forget', 'forget <something>', "
          "'remember that ...', 'exit'")

    try:
        while True:

            user_input = input("\nYou: ").strip()
            cmd = user_input.lower()

            if cmd in {"exit", "quit"}:
                end_session()
                print(f"\n{AGENT_NAME} closed.")
                break

            if not user_input:
                continue

            if cmd == "memories":
                rows = get_all_memories()
                if not rows:
                    print("\n[DB] No memories stored.")
                for r in sorted(rows, key=lambda r: (r["category"], r["id"])):
                    print(f"[DB] #{r['id']} [{r['category']}] "
                          f"(importance {r['importance']:.1f}, "
                          f"used {r['count']}x) {r['content']}")
                continue

            if cmd == "forget":
                sure = input("Erase ALL memories? (y/n): ").strip().lower()
                if sure in {"y", "yes"}:
                    clear_memories()
                    short_term_memory.clear()
                    conversation_summary = ""
                    print("\n[DB] All memories cleared.")
                else:
                    print("\n[DB] Cancelled.")
                continue

            printed_live = False
            answer = run_agent(user_input)

            if printed_live:
                print()
            else:
                print(f"\n{AGENT_NAME}: {answer}")

    except KeyboardInterrupt:
        print(f"\n\n{AGENT_NAME} interrupted.")