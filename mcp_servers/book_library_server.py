# mcp_servers/book_library_server.py
"""
MCP Server: Personal Book Library
=================================
A local MCP server that manages a personal reading collection. It lets an AI
agent catalog books, change their reading status, rate them, search the shelf,
and compute reading statistics.

Everything is persisted to a single local JSON file (data/library.json), so the
library survives restarts. This is the "tool reads/writes a local data file"
requirement for the assignment.

Tools Exposed (6 — the assignment asks for a minimum of 4):
  - add_book        : add a book to the library
  - update_status   : set a book to want-to-read / reading / completed
  - rate_book       : give a finished book a 1-5 star rating
  - list_books      : list books, optionally filtered by status or genre
  - search_books    : find books by title, author, or genre keyword
  - reading_stats   : totals, pages read, favourite genre, average rating

Transport: stdio (the agent launches this file as a subprocess).
"""

import sys
import json
from pathlib import Path
from datetime import datetime

from mcp.server.fastmcp import FastMCP

# --- Initialise MCP server --------------------------------------------------
mcp = FastMCP("BookLibrary")

# --- Storage ----------------------------------------------------------------
# library.json lives in data/ next to this server (project_root/data/).
DATA_DIR = Path(__file__).parent.parent / "data"
LIBRARY_FILE = DATA_DIR / "library.json"

VALID_STATUSES = ("want-to-read", "reading", "completed")


def _load_library() -> list[dict]:
    """Read the whole library from disk. Returns [] if the file is missing or
    unreadable, so a corrupt/empty file never crashes a tool call."""
    if not LIBRARY_FILE.exists():
        return []
    try:
        with LIBRARY_FILE.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_library(books: list[dict]) -> None:
    """Write the whole library back to disk as pretty UTF-8 JSON."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with LIBRARY_FILE.open("w", encoding="utf-8") as fh:
        json.dump(books, fh, indent=2, ensure_ascii=False)


def _find(books: list[dict], title: str) -> dict | None:
    """Case-insensitive lookup of a book by title."""
    title_lower = title.strip().lower()
    for book in books:
        if book.get("title", "").lower() == title_lower:
            return book
    return None


# --- Tool: add_book ---------------------------------------------------------
@mcp.tool()
def add_book(title: str, author: str, genre: str, total_pages: int) -> str:
    """Add a book to your personal library.

    The book starts with status 'want-to-read', current_page 0 and no rating.

    Args:
        title: Book title (must be unique in the library).
        author: Author name.
        genre: Genre, e.g. 'self-help', 'fiction', 'history'.
        total_pages: Total number of pages in the book.

    Returns:
        A confirmation message, or an error if the title already exists.
    """
    title = title.strip()
    if not title:
        return "Error: a book title is required."
    if total_pages <= 0:
        return "Error: total_pages must be a positive number."

    books = _load_library()
    if _find(books, title):
        return f"'{title}' is already in your library."

    books.append({
        "title": title,
        "author": author.strip(),
        "genre": genre.strip().lower(),
        "total_pages": int(total_pages),
        "status": "want-to-read",
        "current_page": 0,
        "rating": None,
        "added_at": datetime.now().isoformat(timespec="seconds"),
    })
    _save_library(books)
    return f"Added '{title}' by {author} ({genre}, {total_pages} pages) as want-to-read."


# --- Tool: update_status ----------------------------------------------------
@mcp.tool()
def update_status(title: str, status: str, current_page: int | None = None) -> str:
    """Update a book's reading status.

    Args:
        title: The title of the book to update.
        status: One of 'want-to-read', 'reading', or 'completed'.
        current_page: Optional page you are on. Ignored for 'want-to-read'.
                      For 'completed' the page is auto-set to total_pages.

    Returns:
        A confirmation message, or an error if the book or status is invalid.
    """
    status = status.strip().lower()
    if status not in VALID_STATUSES:
        return f"Error: status must be one of {', '.join(VALID_STATUSES)}."

    books = _load_library()
    book = _find(books, title)
    if not book:
        return f"'{title}' is not in your library. Add it first."

    book["status"] = status
    if status == "completed":
        book["current_page"] = book["total_pages"]
    elif status == "reading" and current_page is not None:
        book["current_page"] = max(0, min(int(current_page), book["total_pages"]))
    elif status == "want-to-read":
        book["current_page"] = 0

    _save_library(books)
    return f"'{book['title']}' is now '{status}' (page {book['current_page']}/{book['total_pages']})."


# --- Tool: rate_book --------------------------------------------------------
@mcp.tool()
def rate_book(title: str, rating: int) -> str:
    """Give a book a star rating from 1 to 5.

    Args:
        title: The title of the book to rate.
        rating: An integer from 1 (worst) to 5 (best).

    Returns:
        A confirmation message, or an error if the book or rating is invalid.
    """
    if not 1 <= rating <= 5:
        return "Error: rating must be an integer from 1 to 5."

    books = _load_library()
    book = _find(books, title)
    if not book:
        return f"'{title}' is not in your library."

    book["rating"] = int(rating)
    _save_library(books)
    return f"Rated '{book['title']}' {rating}/5 stars."


# --- Tool: list_books -------------------------------------------------------
@mcp.tool()
def list_books(status: str | None = None, genre: str | None = None) -> list[dict]:
    """List books in your library, optionally filtered.

    Args:
        status: Optional filter — 'want-to-read', 'reading', or 'completed'.
        genre: Optional genre filter (case-insensitive).

    Returns:
        A list of matching books (title, author, genre, status, progress, rating).
    """
    books = _load_library()
    if status:
        books = [b for b in books if b.get("status") == status.strip().lower()]
    if genre:
        books = [b for b in books if b.get("genre") == genre.strip().lower()]

    return [{
        "title": b["title"],
        "author": b["author"],
        "genre": b["genre"],
        "status": b["status"],
        "progress": f"{b['current_page']}/{b['total_pages']}",
        "rating": b["rating"],
    } for b in books]


# --- Tool: search_books -----------------------------------------------------
@mcp.tool()
def search_books(keyword: str) -> list[dict]:
    """Search the library by keyword across title, author, and genre.

    Args:
        keyword: The text to look for (case-insensitive substring match).

    Returns:
        A list of matching books.
    """
    kw = keyword.strip().lower()
    books = _load_library()
    matches = [
        b for b in books
        if kw in b.get("title", "").lower()
        or kw in b.get("author", "").lower()
        or kw in b.get("genre", "").lower()
    ]
    return [{
        "title": b["title"],
        "author": b["author"],
        "genre": b["genre"],
        "status": b["status"],
    } for b in matches]


# --- Tool: reading_stats ----------------------------------------------------
@mcp.tool()
def reading_stats() -> dict:
    """Compute reading statistics across the whole library.

    Returns:
        A dict with total books, counts per status, total pages read,
        favourite genre (most-read by completed count), and average rating.
    """
    books = _load_library()
    if not books:
        return {"message": "Your library is empty. Add some books first."}

    completed = [b for b in books if b["status"] == "completed"]
    reading = [b for b in books if b["status"] == "reading"]

    pages_read = sum(b["current_page"] for b in books)

    # Favourite genre = genre with the most completed books.
    genre_counts: dict[str, int] = {}
    for b in completed:
        genre_counts[b["genre"]] = genre_counts.get(b["genre"], 0) + 1
    favourite_genre = max(genre_counts, key=genre_counts.get) if genre_counts else None

    ratings = [b["rating"] for b in books if b["rating"] is not None]
    avg_rating = round(sum(ratings) / len(ratings), 2) if ratings else None

    return {
        "total_books": len(books),
        "completed": len(completed),
        "reading": len(reading),
        "want_to_read": len(books) - len(completed) - len(reading),
        "total_pages_read": pages_read,
        "favourite_genre": favourite_genre,
        "average_rating": avg_rating,
    }


# --- Entry point ------------------------------------------------------------
if __name__ == "__main__":
    print("Starting Book Library MCP Server...", file=sys.stderr, flush=True)
    mcp.run(transport="stdio")
