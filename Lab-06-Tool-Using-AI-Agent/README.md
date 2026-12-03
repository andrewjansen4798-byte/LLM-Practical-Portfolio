# Lab 06 – Building a Tool-Using AI Agent with Ollama

**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Repository:** LLM Practical Portfolio  
**Lab:** 06 – Building a Tool-Using AI Agent with Ollama

## 1. Overview

This laboratory focuses on developing tool-using AI agents with Ollama and LangChain. The objective is to extend a language model beyond basic text generation by connecting it to external tools that allow it to perform calculations, interact with the computer, retrieve stored information, search a university knowledge base, and manage Google Calendar events.

The laboratory is divided into four main parts:

- **Part A:** Building a Calculator Agent
- **Part B:** Giving an AI Agent Memory
- **Part C:** Developing a RAG-Powered AI Agent
- **Part D:** Integrating Google Calendar Tools

Each part demonstrates how an AI agent can select and use appropriate tools to complete different tasks.

## 2. Technologies and Tools

The following technologies and libraries were used throughout the laboratory:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Ollama | Running the local language model |
| Llama 3.2 (3B) | Local language model |
| LangChain | Building and managing AI agents and tools |
| langchain-ollama | Connecting LangChain with Ollama |
| PyAutoGUI | Automating desktop interactions |
| PyGetWindow | Managing application windows |
| SQLite | Storing persistent agent memory |
| ChromaDB | Supporting retrieval-augmented generation |
| Google Calendar API | Accessing and managing calendar events |
| Google OAuth 2.0 | Authenticating access to Google services |
| Visual Studio Code | Development environment |

## 3. Laboratory Implementation

### Part A – Building a Calculator Agent

The first part involved creating an AI agent capable of performing mathematical calculations through an external calculator tool.

**Implementation:**
- Checked and used the locally available `llama3.2:3b` model through Ollama.
- Installed the required Python libraries.
- Initialized the language model using LangChain.
- Created a calculator tool.
- Registered the calculator tool with the agent.
- Implemented an agent execution loop.
- Used PyAutoGUI and PyGetWindow to interact with the desktop calculator application.
- Tested the agent with mathematical calculations.

**Main file:** `calculator_agent.py`

### Part B – Giving Your AI Agent Memory

The second part focused on providing the AI agent with memory so that it could retain and retrieve information from previous interactions.

SQLite was used to store information persistently.

**Tools implemented:**
- **Calculator Tool:** Performs mathematical calculations.
- **Memory Search Tool:** Retrieves previously stored user information.

**Implementation:**
- Created an SQLite-based memory system.
- Implemented memory storage and retrieval.
- Enabled the agent to save relevant information from conversations.
- Tested whether the agent could recall previously stored information.
- Integrated the calculator tool with the memory-enabled agent.

**Main file:** `memory_agent.py`

**Database:** `student_memory.db` (created locally when the agent runs; not included in the repository).

### Part C – RAG-Powered AI Agent

The third part extended the agent by integrating Retrieval-Augmented Generation (RAG).

The existing RAG implementation from Lab Sheet 5 was used to connect the agent to a university knowledge base.

**Tools implemented:**
- **Calculator Tool:** Performs mathematical calculations.
- **Memory Search Tool:** Retrieves previously stored user information.
- **RAG Search Tool:** Retrieves relevant information from the university knowledge base.

**Implementation:**
- Connected the agent to the university knowledge base.
- Integrated the existing ChromaDB-based RAG implementation.
- Enabled retrieval of relevant information from university documents.
- Tested knowledge-base searches and question answering.
- Combined RAG retrieval, memory retrieval, and calculation capabilities.

**Main file:** `rag_agent.py`

**Connection test:** `test_rag_connection.py`

**Note:** The RAG agent depends on the university knowledge base and ChromaDB resources created during Lab Sheet 5.

### Part D – Building an Agent with Google Calendar Tools

The final part involved extending the AI agent with Google Calendar integration.

Google Calendar API and Google OAuth 2.0 authentication were configured to allow the agent to access calendar information and create events.

**Tools implemented:**
- **Create Calendar Event:** Creates a new event in Google Calendar using the provided event details.
- **Check Today's Schedule:** Retrieves the user's calendar events for the current day.

**Implementation:**
- Configured Google Calendar API access.
- Set up Google OAuth 2.0 authentication.
- Connected the Python application to Google Calendar.
- Implemented calendar event creation.
- Implemented retrieval of today's schedule.
- Tested the agent by creating a calendar event and checking calendar information.

**Main file:** `calender_agent.py`

## 4. Project Structure

The repository is organized as follows:

```text
Lab-06-Tool-Using-AI-Agent/
│
├── Screenshots/
│   ├── Part A Ss/
│   ├── Part B Ss/
│   ├── Part C Ss/
│   └── Part D Ss/
│
├── calculator_agent.py
├── calender_agent.py
├── memory_agent.py
├── multi_tool_agent.py
├── rag_agent.py
├── test_rag_connection.py
├── .gitignore
└── README.md
```

**Additional local files:**

The following files and folders are used locally but are excluded from GitHub:

- `.venv/` – Python virtual environment.
- `credentials.json` – Google OAuth client credentials.
- `token.json` – Google authentication token generated during authentication.
- `student_memory.db` – Local SQLite memory database.
- `__pycache__/` – Python cache files.

## 5. Installation and Setup

### Prerequisites

Make sure the following software is installed:

- Python
- Visual Studio Code
- Ollama
- Git

The required Ollama model is:

```bash
ollama pull llama3.2:3b
```

### Step 1 – Clone the Repository

```bash
git clone https://github.com/andrewjansen4798-byte/LLM-Practical-Portfolio.git
```

Navigate to the Lab 6 folder:

```bash
cd LLM-Practical-Portfolio/Lab-06-Tool-Using-AI-Agent
```

### Step 2 – Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3 – Install Required Libraries

Install the libraries required for the calculator agent:

```bash
pip install langchain langchain-ollama pyautogui pygetwindow
```

Additional libraries are required for the memory, RAG, and Google Calendar implementations. Install the dependencies used by the corresponding Python files before running those agents.

### Step 4 – Configure Google Calendar Authentication

To use Part D:

1. Configure Google Calendar API access in Google Cloud.
2. Configure an OAuth 2.0 client.
3. Place the required OAuth client credentials file in the project folder as `credentials.json`.
4. Run the calendar agent and complete the Google authentication process when prompted.

**Security:** Never upload `credentials.json` or `token.json` to GitHub.

### Step 5 – Configure the RAG Knowledge Base

To use Part C, make sure the ChromaDB knowledge base created during Lab Sheet 5 is available and that the connection settings in `rag_agent.py` point to the correct knowledge-base location.

## 6. Running the Agents

Run the relevant Python file from the project directory after activating the virtual environment.

**Part A – Calculator Agent**

```bash
python calculator_agent.py
```

**Part B – Memory Agent**

```bash
python memory_agent.py
```

**Part C – RAG Agent**

```bash
python rag_agent.py
```

**Part C – RAG Connection Test**

```bash
python test_rag_connection.py
```

**Part D – Google Calendar Agent**

```bash
python calender_agent.py
```

**Additional Multi-Tool Exercise**

```bash
python multi_tool_agent.py
```

Make sure Ollama is running and the required external services and local resources are configured before starting the relevant agent.

## 7. Screenshots and Evidence

Screenshots demonstrating the implementation and testing of each laboratory part are available in the `Screenshots` directory.

| Section | Evidence |
|---|---|
| Part A | Ollama model, library installation, calculator agent and calculations |
| Part B | Agent startup, memory storage, memory retrieval and calculator tool |
| Part C | RAG agent startup, knowledge-base search, RAG answers and memory integration |
| Part D | Calendar agent startup, schedule retrieval, event creation and Google API/OAuth configuration |

The screenshots provide evidence of the development process, tool execution, authentication configuration and testing.

## 8. Learning Outcomes

Through this laboratory, the following practical concepts were explored:

- Building AI agents using a locally hosted language model.
- Integrating external tools with LangChain.
- Automating desktop applications using Python.
- Implementing persistent memory with SQLite.
- Integrating Retrieval-Augmented Generation with an AI agent.
- Connecting an AI agent to an existing university knowledge base.
- Integrating Google Calendar through an API.
- Implementing OAuth 2.0 authentication.
- Developing agents capable of selecting and executing tools based on user requests.

## 9. Conclusion

This laboratory demonstrated how a basic language model can be extended into a more capable tool-using AI agent. Through four implementation stages, the agent gained the ability to perform calculations, retain information, retrieve knowledge from university documents and interact with Google Calendar.

The practical work provided experience in combining local language models, agent frameworks, databases, retrieval systems, desktop automation and external APIs to build more functional AI applications.

---

**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Laboratory:** Lab Sheet 06 – Building a Tool-Using AI Agent with Ollama  
**Repository:** [LLM-Practical-Portfolio](https://github.com/andrewjansen4798-byte/LLM-Practical-Portfolio)