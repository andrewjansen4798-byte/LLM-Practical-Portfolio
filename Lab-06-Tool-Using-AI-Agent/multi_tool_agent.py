import ast
import ctypes
import operator
import os
import platform
import subprocess
import time
from datetime import datetime

import pyautogui
import pygetwindow as gw
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

# ---------------------------------------------------------------
# LLM
# ---------------------------------------------------------------
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def _focus_window(title_part: str, retries: int = 6) -> bool:
    """Bring a window whose title contains `title_part` to the front."""
    for _ in range(retries):
        wins = gw.getWindowsWithTitle(title_part)
        if wins:
            win = wins[0]
            try:
                if win.isMinimized:
                    win.restore()
                win.activate()
            except Exception:
                pass
            time.sleep(0.5)
            return True
        time.sleep(0.5)
    return False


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


def _normalise(expr: str) -> str:
    return (
        expr.replace("×", "*").replace("x", "*").replace("X", "*")
        .replace("÷", "/").replace("^", "**").replace(" ", "")
    )


class _MemStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


# ---------------------------------------------------------------
# Tools
# ---------------------------------------------------------------
@tool
def open_calculator(expression: str) -> str:
    """Open the Windows Calculator and perform a calculation.
    Use for ANY maths. 'expression' uses digits and + - * / only,
    for example '25*4'."""
    print("[EXECUTING] Opening Windows Calculator...")
    clean = _normalise(expression)
    try:
        result = _safe_eval(ast.parse(clean, mode="eval"))
        if isinstance(result, float) and result.is_integer():
            result = int(result)
    except Exception:
        return f"Could not understand the expression: {expression}"

    try:
        subprocess.Popen("calc.exe")
        time.sleep(2)
        _focus_window("Calculator")
        pyautogui.press("esc")
        pyautogui.write(clean, interval=0.15)
        pyautogui.press("enter")
        print("[SUCCESS] Expression entered into Calculator.")
    except Exception as e:
        return f"Calculator UI failed ({e}). The answer is {result}."
    return f"Entered {clean} into Windows Calculator. The result is {result}."


@tool
def get_date_time() -> str:
    """Get the current date and time. Use when the user asks for today's
    date, the current time, or the day of the week."""
    print("[EXECUTING] Reading system clock...")
    now = datetime.now()
    return now.strftime("Today is %A, %d %B %Y. The time is %I:%M %p.")


@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the given text into it.
    'text' is exactly the content the user wants written."""
    print("[EXECUTING] Opening Notepad...")
    try:
        subprocess.Popen("notepad.exe")
        time.sleep(2)
        if not _focus_window("Notepad"):
            return "Notepad opened but I could not bring it to the front."
        pyautogui.write(text, interval=0.05)
        print("[SUCCESS] Text typed into Notepad.")
        return f"Opened Notepad and wrote: {text}"
    except Exception as e:
        return f"Failed to use Notepad: {e}"


@tool
def search_files(directory: str, pattern: str) -> str:
    """Search for files by name or extension inside a directory (including
    sub-folders). 'directory' is a folder path such as 'D:\\MSC AI'.
    'pattern' is a file extension like 'pdf' or '.pdf', or part of a file
    name like 'report'."""
    print(f"[EXECUTING] Searching '{directory}' for '{pattern}'...")
    if not os.path.isdir(directory):
        return f"Directory not found: {directory}"

    pat = pattern.strip().lower().lstrip("*")
    is_ext = pat.startswith(".") or ("." not in pat and len(pat) <= 5 and pat.isalnum())
    if is_ext and not pat.startswith("."):
        # could be an extension ('pdf') or a name fragment; match both
        match = lambda n: n.lower().endswith("." + pat) or pat in n.lower()
    elif pat.startswith("."):
        match = lambda n: n.lower().endswith(pat)
    else:
        match = lambda n: pat in n.lower()

    found = []
    for root, _, files in os.walk(directory):
        for f in files:
            if match(f):
                found.append(os.path.join(root, f))
                if len(found) >= 50:
                    break
        if len(found) >= 50:
            break

    if not found:
        return f"No files matching '{pattern}' found in {directory}."
    listing = "\n".join(found)
    return f"Found {len(found)} file(s) (max 50 shown):\n{listing}"


@tool
def create_text_file(directory: str, filename: str, content: str) -> str:
    """Create a text file with the given content.
    'directory' is the folder (e.g. 'D:\\MSC AI'), 'filename' is the file
    name (e.g. 'test.txt'), 'content' is the text to write inside."""
    print(f"[EXECUTING] Creating {filename} in {directory}...")
    try:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print("[SUCCESS] File created.")
        return f"Created file {path} with content: {content}"
    except Exception as e:
        return f"Failed to create file: {e}"


@tool
def get_system_info() -> str:
    """Get the computer's specifications: operating system, processor and
    memory (RAM). Use when the user asks about their computer, PC specs
    or system information."""
    print("[EXECUTING] Reading system information...")
    info = [
        f"OS: {platform.system()} {platform.release()} (version {platform.version()})",
        f"Machine: {platform.machine()}",
        f"Processor: {platform.processor()}",
        f"CPU cores (logical): {os.cpu_count()}",
    ]
    try:
        mem = _MemStatus()
        mem.dwLength = ctypes.sizeof(_MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
        gb = 1024 ** 3
        info.append(f"RAM total: {mem.ullTotalPhys / gb:.1f} GB")
        info.append(f"RAM available: {mem.ullAvailPhys / gb:.1f} GB")
    except Exception:
        info.append("RAM: unavailable on this platform")
    return "\n".join(info)


# ---------------------------------------------------------------
# Register tools
# ---------------------------------------------------------------
tools = [
    open_calculator,
    get_date_time,
    open_notepad,
    search_files,
    create_text_file,
    get_system_info,
]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are a helpful Windows assistant with these tools:
- open_calculator: ANY calculation (never calculate yourself)
- get_date_time: today's date / current time
- open_notepad: open Notepad and write text
- search_files: find files by name or extension in a directory
- create_text_file: create a text file with content
- get_system_info: computer specifications

Rules:
- Always use the matching tool for these tasks; never guess results.
- Pass exact values from the user (paths, filenames, text) to the tool.
- After the tool returns, summarise the result for the user clearly and briefly.
- For anything else, answer normally."""


# ---------------------------------------------------------------
# Agent execution loop
# ---------------------------------------------------------------
def run_agent(user_input: str, max_steps: int = 5) -> str:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_input),
    ]
    for _ in range(max_steps):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return response.content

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
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Sorry, I could not finish the task."


# ---------------------------------------------------------------
# Test queries from the lab sheet
# ---------------------------------------------------------------
TEST_QUERIES = [
    "Calculate 25 × 4",
    "What is the date today?",
    "Open Notepad and write Hello Students",
    "Find all PDF files in D:\\MSC AI",
    "Create a file called test.txt in D:\\MSC AI with Hello World",
    "Show my computer specifications",
]


def run_tests():
    for i, q in enumerate(TEST_QUERIES, 1):
        print("\n" + "-" * 50)
        print(f"TEST {i}: {q}")
        print("-" * 50)
        print(f"\nAgent: {run_agent(q)}")
        time.sleep(2)


if __name__ == "__main__":
    print("=" * 40)
    print(" MULTI-TOOL AI AGENT")
    print(" Type 'tests' to run the lab test queries")
    print(" Type 'exit' to quit")
    print("=" * 40)

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input.lower() == "tests":
            run_tests()
            continue
        if not user_input:
            continue
        print(f"\nAgent: {run_agent(user_input)}")