# agent.py
"""
LangGraph + MCP Agent: Personal Book Library
============================================
A ReAct agent built with LangGraph that connects to a local MCP server
(Book Library) via langchain-mcp-adapters. The agent can catalog books,
update their reading status, rate them, search the shelf, and report stats.

Human-in-the-Loop (HITL):
  In interactive mode the agent pauses before every tool call and asks for
  approval. Approve (y) runs the tool; deny (n) cancels it and the agent
  answers without it.

Usage:
    python -X utf8 agent.py                       # interactive chat with HITL
    python -X utf8 agent.py --query "..."         # single query, no HITL
"""

import os
import sys
import asyncio
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.resolve()
LIBRARY_SERVER = str(PROJECT_ROOT / "mcp_servers" / "book_library_server.py")

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = 0.3  # low: this is a precise cataloguing assistant, not creative

SYSTEM_PROMPT = """You are a friendly personal reading assistant. You manage the
user's book library through these tools:

  - add_book(title, author, genre, total_pages): add a book (starts as want-to-read)
  - update_status(title, status, current_page): set want-to-read / reading / completed
  - rate_book(title, rating): rate a finished book 1-5 stars
  - list_books(status, genre): list books, optionally filtered
  - search_books(keyword): find books by title, author, or genre
  - reading_stats(): totals, pages read, favourite genre, average rating

Guidelines:
- When the user mentions adding, finishing, rating, listing, searching, or asking
  about their reading progress, use the matching tool.
- You can chain tools: e.g. add a book, then mark it reading; or rate a book, then
  show updated stats.
- Map natural phrases to statuses: "finished"/"done" -> completed,
  "started"/"currently reading" -> reading, "want to read"/"on my list" -> want-to-read.
- If a tool returns an error, explain it plainly and suggest the fix.
- If a tool call was denied by the user, acknowledge it and answer with what you know.
- Answer general book trivia directly without tools.
Format responses clearly with markdown when helpful.
"""

MCP_CONFIG = {
    "library": {
        "command": sys.executable,
        "args": [LIBRARY_SERVER],
        "transport": "stdio",
    },
}


async def build_agent(client: MultiServerMCPClient, checkpointer=None):
    """Build the LangGraph ReAct graph.

    When a checkpointer is provided, interrupt_before=["tools"] pauses the graph
    before every tool execution so a human can approve or deny it.
    """
    tools = await client.get_tools()
    print(f"\nLoaded {len(tools)} tools from the Book Library MCP server:")
    for tool in tools:
        print(f"  - {tool.name}: {tool.description.splitlines()[0][:60]}")

    model = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)

    def call_model(state: MessagesState):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + state["messages"]
        response = model.bind_tools(tools).invoke(messages)
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["tools"] if checkpointer else [],
    )


async def handle_hitl_loop(graph, config: dict) -> tuple[list[str], list[str]]:
    """After each invocation, if the graph is paused before the tools node,
    show the pending tool calls and ask the user to approve or deny. Loop until
    the graph reaches END. Returns (approved_tools, denied_tools)."""
    approved: list[str] = []
    denied: list[str] = []

    while True:
        state = graph.get_state(config)
        if not state.next or "tools" not in state.next:
            break

        pending_calls = state.values["messages"][-1].tool_calls

        print("\n" + "-" * 50)
        print("  [Human Review] Agent wants to call:")
        for tc in pending_calls:
            args_str = (
                ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
                if tc["args"] else "no args"
            )
            print(f"    - {tc['name']}({args_str})")
        print("-" * 50)

        decision = input("  Approve? (y/n): ").strip().lower()

        if decision == "y":
            approved.extend(tc["name"] for tc in pending_calls)
            await graph.ainvoke(None, config=config)
        else:
            denied.extend(tc["name"] for tc in pending_calls)

            # Satisfy the graph: every pending tool_call_id needs a ToolMessage.
            await graph.aupdate_state(
                config,
                {"messages": [
                    ToolMessage(content="Denied by user.",
                                tool_call_id=tc["id"], name=tc["name"])
                    for tc in pending_calls
                ]},
                as_node="tools",
            )
            # Inject the final reply directly so the LLM cannot act anyway.
            tool_names = ", ".join(f"`{tc['name']}`" for tc in pending_calls)
            await graph.aupdate_state(
                config,
                {"messages": [AIMessage(content=(
                    f"Action blocked. You denied the {tool_names} tool(s), so I "
                    f"won't change or read your library. Ask again and approve the "
                    f"tool if you'd like me to proceed."
                ))]},
                as_node="call_model",
            )
            break

    return approved, denied


async def run_interactive_chat():
    print("=" * 60)
    print("  Personal Book Library Agent  |  Human-in-the-Loop enabled")
    print("=" * 60)
    print(f"\nLibrary file : {PROJECT_ROOT / 'data' / 'library.json'}")
    print(f"LLM Model    : {LLM_MODEL}")
    print("\nConnecting to the Book Library MCP server...")

    client = MultiServerMCPClient(MCP_CONFIG)
    checkpointer = MemorySaver()
    graph = await build_agent(client, checkpointer)

    print("\n" + "-" * 60)
    print("Agent ready! Type your questions below.")
    print("  help   - example questions")
    print("  clear  - reset conversation")
    print("  quit   - exit")
    print("-" * 60)

    session_id = 0
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! Happy reading.")
            break
        if user_input.lower() == "help":
            print_help()
            continue
        if user_input.lower() == "clear":
            session_id += 1
            print("Conversation cleared.")
            continue

        config = {"configurable": {"thread_id": f"session-{session_id}"}}
        try:
            await graph.ainvoke(
                {"messages": [{"role": "user", "content": user_input}]},
                config=config,
            )
            approved, denied = await handle_hitl_loop(graph, config)

            final_msg = graph.get_state(config).values["messages"][-1]
            print(f"\nAgent: {final_msg.content}")
            if approved:
                print(f"\n  Approved : {', '.join(approved)}")
            if denied:
                print(f"  Denied   : {', '.join(denied)}")
        except Exception as e:
            print(f"\nError: {e}")


def print_help():
    print("""
Example Questions
-----------------
Cataloguing:
  "Add 'Atomic Habits' by James Clear, self-help, 320 pages"
  "Add Sapiens by Yuval Noah Harari, history, 498 pages"

Status & rating:
  "I finished reading Sapiens - mark it complete"
  "I'm on page 120 of Atomic Habits"
  "Rate Sapiens 5 stars"

Browsing:
  "Show me all books I want to read"
  "List my self-help books"
  "Search my library for Clear"

Stats:
  "Give me my reading stats"
  "What's my favourite genre?"

Chained (bonus):
  "Add 'Deep Work' by Cal Newport, productivity, 304 pages, then mark it reading"
  "Rate Atomic Habits 5 stars and then show my stats"

HITL demo:
  "Add 'Dune' by Frank Herbert, sci-fi, 412 pages"  -> approve add_book
  "Delete everything"                                -> deny and watch it adapt

Commands: help | clear | quit
""")


async def run_single_query(query: str):
    """Single-query mode — no HITL, no checkpointer (handy for demos/tests)."""
    print(f"\nQuery: {query}\n")
    client = MultiServerMCPClient(MCP_CONFIG)
    graph = await build_agent(client)

    result = await graph.ainvoke({"messages": [{"role": "user", "content": query}]})
    print(f"\nResponse:\n{result['messages'][-1].content}")

    for msg in result["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"\nTool called: {tc['name']}({tc['args']})")


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
        sys.exit(1)

    if "--query" in sys.argv:
        idx = sys.argv.index("--query")
        if idx + 1 < len(sys.argv):
            asyncio.run(run_single_query(sys.argv[idx + 1]))
        else:
            print('Usage: python agent.py --query "your question here"')
    else:
        asyncio.run(run_interactive_chat())
