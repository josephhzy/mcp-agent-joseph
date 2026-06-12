# Personal Book Library — LangGraph + MCP Agent

A conversational reading assistant. A **LangGraph ReAct agent** talks to a **local MCP server** (built with `FastMCP`) that manages your personal book collection — cataloging books, tracking reading status, rating them, searching, and reporting statistics. Every tool call can be **approved or denied by you** (human-in-the-loop).

> Assignment 7 (AI AMC Batch 5.0) — *Build your own LangGraph + MCP agent*. Assigned use case: **Personal Book Library**.

## What it does

You chat in plain English. The agent decides which tool to call, pauses for your approval, runs it, and answers using the result. All data lives in one local JSON file (`data/library.json`) that survives restarts.

```
You ──▶ ReAct agent (LLM) ──▶ [Human approves?] ──▶ MCP tool ──▶ data/library.json
                  ▲                                      │
                  └──────────────  result  ◀─────────────┘
```

## MCP tools (6 — the assignment requires ≥4)

| Tool | What it does | Touches the data file |
|------|--------------|:--:|
| `add_book(title, author, genre, total_pages)` | Add a book (starts as *want-to-read*) | write |
| `update_status(title, status, current_page)` | Set *want-to-read* / *reading* / *completed* | write |
| `rate_book(title, rating)` | Rate a book 1–5 stars | write |
| `list_books(status, genre)` | List books, optionally filtered | read |
| `search_books(keyword)` | Find by title / author / genre | read |
| `reading_stats()` | Totals, pages read, favourite genre, average rating | read |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
copy .env.example .env              # then put your OpenAI key in .env
```

## Run

```powershell
# Interactive chat with human-in-the-loop approval
python -X utf8 agent.py

# One-shot query (no HITL) — handy for demos/tests
python -X utf8 agent.py --query "Give me my reading stats"
```

Inside the chat: `help` shows examples, `clear` resets the conversation, `quit` exits.

You can also run the MCP server on its own to confirm it starts cleanly:

```powershell
python mcp_servers/book_library_server.py
```

## Demo queries (verified)

**1. Reading stats**
```
> Give me my reading stats and tell me my favourite genre
Tool called: reading_stats({})
Agent: Total Books: 3 · Completed: 1 · Reading: 1 · Want to Read: 1
       Total Pages Read: 638 · Favourite Genre: history · Average Rating: 5.0
```

**2. Chaining two tools in one turn (bonus)**
```
> Add 'The Mom Test' by Rob Fitzpatrick, business, 136 pages, then mark it reading on page 20
Tool called: add_book({'title': 'The Mom Test', ...})
Tool called: update_status({'title': 'The Mom Test', 'status': 'reading', 'current_page': 20})
Agent: "The Mom Test" has been added and marked as reading — you're on page 20.
```

**3. Human-in-the-loop (approve one tool, deny another)**
```
> Search my library for Work
  [Human Review] Agent wants to call: search_books(keyword='Work')
  Approve? (y/n): y
Agent: I found one book related to "Work": Deep Work by Cal Newport (Productivity, reading).

> Add a book called Secret Diary by Nobody, fiction, 100 pages
  [Human Review] Agent wants to call: add_book(title='Secret Diary', ...)
  Approve? (y/n): n
Agent: Action blocked. You denied the `add_book` tool, so I won't change your library.
```

## How it works

- **`mcp_servers/book_library_server.py`** — a `FastMCP` server exposing the 6 tools over **stdio**. Each tool reads/writes `data/library.json`; helpers guard against a missing or corrupt file and validate inputs (unique titles, page bounds, valid statuses, 1–5 ratings).
- **`agent.py`** — connects to the server with `langchain-mcp-adapters` (`MultiServerMCPClient`), builds a LangGraph ReAct graph (`call_model` ⇄ `ToolNode`), and uses a `MemorySaver` checkpointer with `interrupt_before=["tools"]` to pause for HITL. Denied tool calls are satisfied with a `ToolMessage` and the agent replies that the action was blocked.

## Project structure

```
mcp-agent-joseph/
├── agent.py                       # LangGraph ReAct agent + HITL loop
├── mcp_servers/
│   └── book_library_server.py     # FastMCP server, 6 tools
├── data/
│   └── library.json               # the library (read/written by tools)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Notes

- Default model is `gpt-4o-mini` (override with `LLM_MODEL` in `.env`). Temperature is `0.3` — this is a precise cataloguing assistant, not a creative one.
- The real `.env` is git-ignored; never commit your API key.
