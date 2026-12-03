import ast
import json
import operator
import re
import sqlite3
from datetime import datetime

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

DB_PATH = "student_memory.db"
SHORT_TERM_LIMIT = 8  # number of recent messages to keep

# ---------------------------------------------------------------
# LLMs
# ---------------------------------------------------------------
llm = ChatOllama(model="llama3.2:3b", temperature=0)
# Separate JSON-mode model used only to extract facts from user messages
extractor_llm = ChatOllama(model="llama3.2:3b", temperature=0, format="json")


# ---------------------------------------------------------------
# LONG-TERM MEMORY (SQLite)
# ---------------------------------------------------------------
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS memories (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   content TEXT NOT NULL,
                   created_at TEXT NOT NULL
               )"""
        )


def save_memory(content: str) -> bool:
    """Save a fact unless it already exists. Returns True if saved."""
    content = content.strip()
    if not content:
        return False
    with sqlite3.connect(DB_PATH) as conn:
        exists = conn.execute(
            "SELECT 1 FROM memories WHERE lower(content) = lower(?)", (content,)
        ).fetchone()
        if exists:
            return False
        conn.execute(
            "INSERT INTO memories (content, created_at) VALUES (?, ?)",
            (content, datetime.now().isoformat(timespec="seconds")),
        )
    return True


def get_all_memories():
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute(
            "SELECT id, content, created_at FROM memories ORDER BY id"
        ).fetchall()


def clear_memories():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM memories")


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "i", "me", "my", "mine",
    "you", "your", "do", "does", "did", "what", "which", "who", "whom", "where",
    "when", "how", "to", "of", "in", "on", "at", "for", "and", "or", "it", "this",
    "that", "tell", "about", "know", "remember", "user", "users", "please", "can",
    "hi", "hello", "im",
}


def _keywords(text: str):
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


# ---------------------------------------------------------------
# Memory extraction (decides what is worth saving)
# ---------------------------------------------------------------
EXTRACT_PROMPT = """Extract facts that the USER states about THEMSELVES in the message
below (name, age, degree, university, interests, preferences, goals, etc).

Rules:
- Write each fact as a short third-person sentence starting with "User", for
  example "User's name is Alex." or "User studies Computer Science.".
- Only include facts explicitly stated. Never guess.
- Ignore questions, greetings, maths and general chat.
- If there is nothing to remember, return an empty list.

Return ONLY JSON in this exact form: {"facts": ["...", "..."]}

User message: """


def extract_memories(user_input: str):
    try:
        raw = extractor_llm.invoke(EXTRACT_PROMPT + user_input).content
        data = json.loads(raw)
        facts = data.get("facts", [])
        return [f.strip() for f in facts if isinstance(f, str) and f.strip()]
    except Exception:
        return []


def update_long_term_memory(user_input: str):
    # Questions never contain new facts - skip the LLM call
    if user_input.strip().endswith("?"):
        print("\n[MEMORY] No new information to save.")
        return

    facts = extract_memories(user_input)
    new_facts = [f for f in facts if save_memory(f)]
    if new_facts:
        print("\n[NEW MEMORIES DETECTED]")
        for f in new_facts:
            print(f"[SAVED] {f}")
    else:
        print("\n[MEMORY] No new information to save.")


# ---------------------------------------------------------------
# TOOLS
# ---------------------------------------------------------------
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
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Perform a mathematical calculation. Use for ANY maths.
    'expression' uses digits and + - * / only, for example '25*4'."""
    clean = (
        expression.replace("×", "*").replace("x", "*").replace("X", "*")
        .replace("÷", "/").replace("^", "**").replace(" ", "")
    )
    try:
        result = _safe_eval(ast.parse(clean, mode="eval"))
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return f"{clean} = {result}"
    except Exception:
        return f"Could not calculate: {expression}"


@tool
def search_student_memory(query: str) -> str:
    """Search long-term memory for information previously stored about the
    user (their name, degree, interests, preferences, etc). Use whenever the
    user asks about themselves or something they told you earlier."""
    query_words = _keywords(query)
    rows = get_all_memories()

    scored = []
    for _, content, _ in rows:
        score = len(query_words & _keywords(content))
        if score > 0:
            scored.append((score, content))

    # Nothing matched: if the question is generic about the user, return all
    if not scored and re.search(r"\b(me|my|myself|about)\b", query.lower()) and rows:
        return "Stored information about the user:\n" + "\n".join(
            f"- {c}" for _, c, _ in rows[-5:]
        )

    if not scored:
        return "No matching memories found."

    scored.sort(key=lambda x: -x[0])
    return "Matching memories:\n" + "\n".join(f"- {c}" for _, c in scored[:5])


tools = [calculator, search_student_memory]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are an intelligent student assistant with memory.

Tools:
- calculator: use for ANY calculation. Never calculate yourself.
- search_student_memory: use when the user asks about themselves or about
  something they told you before (e.g. "What is my name?").

Rules:
- Use the conversation history for context within this chat.
- If memory search returns nothing, say you don't know yet - never invent
  personal details.
- Keep answers short, friendly and clear."""


# ---------------------------------------------------------------
# SHORT-TERM MEMORY (conversation history in RAM)
# ---------------------------------------------------------------
short_term_memory = []


def update_short_term(user_input: str, answer: str):
    short_term_memory.append(HumanMessage(content=user_input))
    short_term_memory.append(AIMessage(content=answer))
    del short_term_memory[:-SHORT_TERM_LIMIT]
    print("\n[SHORT-TERM MEMORY] Conversation updated.")


# ---------------------------------------------------------------
# AGENT LOOP
# ---------------------------------------------------------------
def run_agent(user_input: str, max_steps: int = 5) -> str:
    # 1) Long-term memory: save any new facts
    update_long_term_memory(user_input)

    # 2) Working memory: system prompt + short-term history + this turn
    working_memory = [SystemMessage(content=SYSTEM_PROMPT)]
    working_memory += short_term_memory
    working_memory.append(HumanMessage(content=user_input))

    answer = "Sorry, I could not finish the task."
    for _ in range(max_steps):
        response = llm_with_tools.invoke(working_memory)
        working_memory.append(response)

        if not response.tool_calls:
            answer = response.content
            break

        for call in response.tool_calls:
            name, args = call["name"], call["args"]
            print(f"\n[TOOL SELECTED] {name}")
            print(f"[TOOL ARGUMENTS] {args}")
            if name in tool_map:
                try:
                    result = tool_map[name].invoke(args)
                except Exception as e:
                    result = f"Tool error: {e}"
            else:
                result = f"Unknown tool: {name}"
            print(f"[TOOL RESULT] {result}")
            working_memory.append(
                ToolMessage(content=str(result), tool_call_id=call["id"])
            )

    # 3) Short-term memory: remember this exchange
    update_short_term(user_input, answer)
    return answer


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
if __name__ == "__main__":
    init_db()
    print("=" * 40)
    print(" INTELLIGENT STUDENT AI AGENT")
    print(" SHORT-TERM MEMORY")
    print(" LONG-TERM SQLITE MEMORY")
    print(" WORKING MEMORY")
    print("=" * 40)
    print(" Commands: 'memories', 'forget', 'exit'")

    while True:
        user_input = input("\nYou: ").strip()
        cmd = user_input.lower()

        if cmd in {"exit", "quit"}:
            break
        if not user_input:
            continue
        if cmd == "memories":
            rows = get_all_memories()
            if not rows:
                print("\n[DB] No memories stored.")
            for i, content, ts in rows:
                print(f"[DB] #{i} ({ts}) {content}")
            continue
        if cmd == "forget":
            clear_memories()
            short_term_memory.clear()
            print("\n[DB] All memories cleared.")
            continue

        print(f"\nAgent: {run_agent(user_input)}")