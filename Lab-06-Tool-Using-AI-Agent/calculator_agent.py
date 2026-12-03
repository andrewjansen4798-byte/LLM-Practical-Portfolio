import ast
import operator
import subprocess
import time

import pyautogui
import pygetwindow as gw
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

# ---------------------------------------------------------------
# 4. Initialize LLM
# ---------------------------------------------------------------
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0,  # deterministic -> more reliable tool calling
)

# ---------------------------------------------------------------
# Helper: safe maths evaluation (no eval())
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


def _normalise(expression: str) -> str:
    """Convert things like '25 x 4' or '25 × 4' into '25*4'."""
    return (
        expression.replace("×", "*")
        .replace("x", "*")
        .replace("X", "*")
        .replace("÷", "/")
        .replace("^", "**")
        .replace(" ", "")
    )


# ---------------------------------------------------------------
# 5. Create tool for calculator
# ---------------------------------------------------------------
@tool
def open_calculator(expression: str) -> str:
    """Open the Windows Calculator and perform a calculation.
    Use this tool for ANY mathematical calculation.
    The 'expression' must be a plain maths expression using digits and
    the operators + - * / (for example '7*4' or '(12+8)/5')."""
    print("[EXECUTING] Opening Windows Calculator...")

    clean = _normalise(expression)

    # Work out the answer ourselves so the LLM never has to do the maths
    try:
        result = _safe_eval(ast.parse(clean, mode="eval"))
        if isinstance(result, float) and result.is_integer():
            result = int(result)
    except Exception:
        return f"Could not understand the expression: {expression}"

    try:
        # Launch the calculator
        subprocess.Popen("calc.exe")
        time.sleep(2)  # give the app time to open

        # Bring the window to the front
        windows = gw.getWindowsWithTitle("Calculator")
        if windows:
            win = windows[0]
            try:
                if win.isMinimized:
                    win.restore()
                win.activate()
            except Exception:
                pass  # activation sometimes raises even when it works
            time.sleep(0.5)

        # Clear any previous value, type the expression, press Enter
        pyautogui.press("esc")
        pyautogui.write(clean, interval=0.15)
        pyautogui.press("enter")

        print("[SUCCESS] Expression entered into Calculator.")
    except Exception as e:
        return f"Calculator UI failed ({e}). The answer is {result}."

    return f"Entered {clean} into Windows Calculator. The result is {result}."


# ---------------------------------------------------------------
# 6. Register tool with LLM
# ---------------------------------------------------------------
tools = [open_calculator]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are a helpful assistant with access to a calculator tool.

Rules:
- For ANY calculation you MUST call the open_calculator tool.
- Never calculate the answer yourself.
- Pass only the maths expression to the tool (e.g. '25*4').
- After the tool returns, tell the user the final result in one short sentence.
- For anything that is not a calculation, answer normally."""


# ---------------------------------------------------------------
# 7. Implement the Agent execution loop
# ---------------------------------------------------------------
def run_agent(user_input: str, max_steps: int = 5) -> str:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_input),
    ]

    for _ in range(max_steps):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # No tool requested -> this is the final answer
        if not response.tool_calls:
            return response.content

        # Execute every tool the model asked for
        for call in response.tool_calls:
            name, args = call["name"], call["args"]
            print(f"\n[TOOL SELECTED] {name}")
            print(f"[TOOL ARGUMENTS] {args}")

            if name in tool_map:
                result = tool_map[name].invoke(args)
            else:
                result = f"Unknown tool: {name}"

            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Sorry, I could not finish the task."


# ---------------------------------------------------------------
# 8. Run and test
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 40)
    print(" CALCULATOR AI AGENT (type 'exit' to quit)")
    print("=" * 40)

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        answer = run_agent(user_input)
        print(f"\nAgent: {answer}")