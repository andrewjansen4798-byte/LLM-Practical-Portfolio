import re
from datetime import datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

AGENT_NAME = "Agent 47"
LLM_MODEL = "llama3.2:3b"

CREDENTIALS_FILE = BASE_DIR / "credentials.json"
TOKEN_FILE = BASE_DIR / "token.json"
SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
CALENDAR_ID = "primary"

# Sri Lanka time (UTC+05:30). A fixed offset avoids needing the tzdata package.
LOCAL_TZ = timezone(timedelta(hours=5, minutes=30))
TZ_NAME = "Asia/Colombo"

HISTORY_LIMIT = 6   # messages of conversation kept for context

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0,
    num_ctx=4096,
    num_predict=300,
    keep_alive="30m",
)


# ---------------------------------------------------------------
# GOOGLE AUTHENTICATION
# ---------------------------------------------------------------
_service = None


def get_service():
    """Return an authorised Google Calendar service (logs in if needed)."""
    global _service
    if _service is not None:
        return _service

    creds = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)

    if not (creds and creds.valid):
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception:
                creds = None  # token no longer valid -> log in again

        if not (creds and creds.valid):
            if not CREDENTIALS_FILE.exists():
                raise FileNotFoundError(
                    f"credentials.json not found in {BASE_DIR}. Download your "
                    "OAuth client file from Google Cloud Console and save it "
                    "there."
                )
            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_FILE), SCOPES
            )
            creds = flow.run_local_server(port=0)

        TOKEN_FILE.write_text(creds.to_json())

    _service = build("calendar", "v3", credentials=creds)
    return _service


# ---------------------------------------------------------------
# DATE / TIME HELPERS
# ---------------------------------------------------------------
def _now() -> datetime:
    return datetime.now(LOCAL_TZ)


def _parse_date(text: str):
    """'today', 'tomorrow', 'yesterday' or a date like 2026-12-05."""
    t = (text or "today").strip().lower()
    today = _now().date()

    if t in ("", "today"):
        return today
    if t == "tomorrow":
        return today + timedelta(days=1)
    if t == "yesterday":
        return today - timedelta(days=1)

    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%B %d %Y", "%d %B %Y"):
        try:
            return datetime.strptime(t.title() if "%B" in fmt else t, fmt).date()
        except ValueError:
            continue
    raise ValueError(
        f"I could not understand the date '{text}'. "
        "Use 'today', 'tomorrow' or YYYY-MM-DD."
    )


def _parse_time(text: str):
    """'15:30', '3pm', '3:30 PM' -> (hour, minute)."""
    t = (text or "").strip().lower().replace(".", "")
    match = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", t)
    if not match:
        raise ValueError(
            f"I could not understand the time '{text}'. "
            "Use 24-hour HH:MM, for example 15:30."
        )
    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    suffix = match.group(3)

    if suffix == "pm" and hour < 12:
        hour += 12
    if suffix == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        raise ValueError(f"'{text}' is not a valid time.")
    return hour, minute


def _label(day) -> str:
    return day.strftime("%A, %d %B %Y")


def _fmt_event_time(info: dict) -> str:
    raw = info.get("dateTime")
    if not raw:
        return "All day"
    return datetime.fromisoformat(raw).astimezone(LOCAL_TZ).strftime("%I:%M %p")


def _events_between(start: datetime, end: datetime):
    return (
        get_service()
        .events()
        .list(
            calendarId=CALENDAR_ID,
            timeMin=start.isoformat(),
            timeMax=end.isoformat(),
            singleEvents=True,
            orderBy="startTime",
            maxResults=25,
        )
        .execute()
        .get("items", [])
    )


# ---------------------------------------------------------------
# TOOLS
# ---------------------------------------------------------------
@tool
def get_schedule(date: str = "today") -> str:
    """Check the user's Google Calendar schedule for a day.
    'date' is 'today', 'tomorrow' or a date in YYYY-MM-DD format.
    Use whenever the user asks what is on their calendar, their schedule,
    meetings, or whether they are free."""
    print("[EXECUTING] Reading Google Calendar...")
    try:
        day = _parse_date(date)
    except ValueError as error:
        return str(error)

    start = datetime.combine(day, dtime.min, tzinfo=LOCAL_TZ)
    end = start + timedelta(days=1)

    try:
        events = _events_between(start, end)
    except HttpError as error:
        return f"Google Calendar error: {error}"
    except Exception as error:
        return f"Could not read the calendar: {error}"

    if not events:
        return f"You have no events on {_label(day)}."

    lines = [f"Your schedule for {_label(day)}:"]
    for event in events:
        when = _fmt_event_time(event.get("start", {}))
        lines.append(f"- {when}: {event.get('summary', '(no title)')}")
    return "\n".join(lines)


@tool
def create_calendar_event(
    title: str, date: str, start_time: str, end_time: str = ""
) -> str:
    """Create a new event in the user's Google Calendar.
    'title' is the event name. 'date' is 'today', 'tomorrow' or YYYY-MM-DD.
    'start_time' and 'end_time' are 24-hour HH:MM (for example 15:30).
    If no end time is given the event lasts one hour.
    The user is asked to approve before anything is created."""
    print("[EXECUTING] Preparing calendar event...")
    try:
        day = _parse_date(date)
        s_hour, s_min = _parse_time(start_time)
        start = datetime.combine(day, dtime(s_hour, s_min), tzinfo=LOCAL_TZ)

        if end_time.strip():
            e_hour, e_min = _parse_time(end_time)
            end = datetime.combine(day, dtime(e_hour, e_min), tzinfo=LOCAL_TZ)
        else:
            end = start + timedelta(hours=1)
    except ValueError as error:
        return str(error)

    if end <= start:
        return "The end time must be after the start time."

    # Look for clashes with existing events
    try:
        clashes = _events_between(start, end)
    except Exception as error:
        return f"Could not check the calendar: {error}"

    print("\n--- Event to create ---")
    print(f"Title : {title}")
    print(f"Date  : {_label(day)}")
    print(f"Time  : {start.strftime('%I:%M %p')} - {end.strftime('%I:%M %p')}")
    if clashes:
        print("WARNING: this overlaps with:")
        for event in clashes:
            print(
                f"  - {_fmt_event_time(event.get('start', {}))}: "
                f"{event.get('summary', '(no title)')}"
            )

    # Human approval step
    answer = input("Create this event? (yes/no): ").strip().lower()
    if answer not in {"y", "yes"}:
        return "Okay, I did not create the event."

    body = {
        "summary": title,
        "start": {"dateTime": start.isoformat(), "timeZone": TZ_NAME},
        "end": {"dateTime": end.isoformat(), "timeZone": TZ_NAME},
    }
    try:
        created = (
            get_service().events().insert(calendarId=CALENDAR_ID, body=body).execute()
        )
    except HttpError as error:
        return f"Google Calendar error: {error}"

    print("[SUCCESS] Event created.")
    return (
        f"Done! I created '{title}' on {_label(day)} from "
        f"{start.strftime('%I:%M %p')} to {end.strftime('%I:%M %p')}."
        + (f"\nLink: {created.get('htmlLink')}" if created.get("htmlLink") else "")
    )


tools = [get_schedule, create_calendar_event]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)


# ---------------------------------------------------------------
# SYSTEM PROMPT (includes today's date so the model can resolve dates)
# ---------------------------------------------------------------
def build_system_prompt() -> str:
    now = _now()
    return f"""You are {AGENT_NAME}, a helpful calendar assistant.
Today is {now.strftime('%A, %Y-%m-%d')} and the time zone is {TZ_NAME}.

Tools:
- get_schedule: check the calendar for 'today', 'tomorrow' or a YYYY-MM-DD date.
- create_calendar_event: create an event. Give title, date, start_time and
  end_time. Times must be 24-hour HH:MM (3pm = 15:00). Dates must be
  'today', 'tomorrow' or YYYY-MM-DD.

Rules:
- Use a tool for every calendar request; never invent events.
- If the user did not give a time for a new event, ask for it instead of guessing.
- Never write a tool call as text. Either call the tool properly or answer.
- For anything else, answer briefly and politely."""


# ---------------------------------------------------------------
# AGENT LOOP
# ---------------------------------------------------------------
history = []


def _parse_text_tool_call(content: str):
    """Small models sometimes print a tool call as JSON text. Detect it."""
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
    try:
        result = tool_map[name].invoke(args)
    except Exception as error:
        result = f"Tool error: {error}"
    print(f"[TOOL RESULT] {result}")
    return str(result)


def run_agent(user_input: str) -> str:
    messages = [SystemMessage(content=build_system_prompt())]
    messages += history
    messages.append(HumanMessage(content=user_input))

    try:
        response = llm_with_tools.invoke(messages)
    except Exception as error:
        return f"Sorry, the language model failed: {error}"

    answer = None

    if response.tool_calls:
        call = response.tool_calls[0]
        # The tools already return a clear message, so we show it directly
        answer = _run_tool(call["name"], call["args"])
    else:
        parsed = _parse_text_tool_call(response.content)
        if parsed:
            answer = _run_tool(*parsed)
        else:
            answer = (response.content or "").strip() or "Sorry, I have no answer."

    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=answer))
    del history[:-HISTORY_LIMIT]
    return answer


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 50)
    print(f"  {AGENT_NAME.upper()} - GOOGLE CALENDAR ASSISTANT")
    print("=" * 50)
    print("Tools: 1. Check schedule   2. Create event (with approval)")
    print("Commands: 'login' (authorise Google), 'exit'")

    while True:
        user_input = input("\nYou: ").strip()
        cmd = user_input.lower()

        if cmd in {"exit", "quit"}:
            print(f"\n{AGENT_NAME} closed.")
            break
        if not user_input:
            continue
        if cmd == "login":
            try:
                get_service()
                print("\n[AUTH] Google Calendar connected.")
            except Exception as error:
                print(f"\n[AUTH ERROR] {error}")
            continue

        print(f"\n{AGENT_NAME}: {run_agent(user_input)}")