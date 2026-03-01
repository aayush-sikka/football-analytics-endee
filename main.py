"""
main.py
Entry point for the Smart Football Analytics Search system.
Supports both interactive chat and one-shot query modes.

Usage:
    python main.py                          # Interactive chat mode
    python main.py -q "who had most key passes?"   # Single query
    python main.py --demo                   # Run preset demo queries
"""

import sys
import json
import asyncio
import argparse
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai.types import Content, Part
from agents.football_agent import football_agent

console = Console()

SESSION_SERVICE = InMemorySessionService()
APP_NAME = "football_analytics"
USER_ID = "analyst_01"
SESSION_ID = "session_01"


async def setup_session():
    await SESSION_SERVICE.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )


async def ask_agent(query: str) -> str:
    """Send a query to the football analytics agent and return the response."""
    runner = Runner(
        agent=football_agent,
        app_name=APP_NAME,
        session_service=SESSION_SERVICE,
    )

    message = Content(role="user", parts=[Part(text=query)])

    full_response = ""
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=SESSION_ID,
        new_message=message,
    ):
        if event.is_final_response():
            if event.content and event.content.parts:
                full_response = event.content.parts[0].text
            break

    return full_response


DEMO_QUERIES = [
    "Show matches where a midfielder had more than 3 key passes",
    "Find games similar to Barcelona vs Real Madrid — high intensity, tactical battles",
    "Which matches had dominant pressing with high possession?",
    "Analyze match M007 — Liverpool vs Chelsea",
    "Who are the best creative midfielders based on key passes across all matches?",
    "Find World Cup qualifier matches with star individual performances",
]


def print_banner():
    console.print(
        Panel.fit(
            "[bold yellow]⚽ Smart Football Analytics Search[/bold yellow]\n"
            "[dim]Powered by Google ADK + Endee Vector Database[/dim]\n"
            "[dim]World Cup 2026 Edition[/dim]",
            border_style="green",
        )
    )


async def interactive_mode():
    print_banner()
    console.print("[cyan]Type your football query below. Type 'quit' to exit.[/cyan]\n")
    await setup_session()

    while True:
        try:
            query = console.input("[bold green]You:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Goodbye![/yellow]")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            console.print("[yellow]Goodbye![/yellow]")
            break

        console.print("[dim]Searching Endee vector database...[/dim]")
        response = await ask_agent(query)
        console.print(Panel(Markdown(response), title="[bold blue]🤖 Agent", border_style="blue"))
        console.print()


async def demo_mode():
    print_banner()
    console.print("[cyan]Running preset demo queries...[/cyan]\n")
    await setup_session()

    for i, query in enumerate(DEMO_QUERIES, 1):
        console.print(f"\n[bold yellow]Demo Query {i}/{len(DEMO_QUERIES)}:[/bold yellow]")
        console.print(Panel(query, border_style="yellow"))
        response = await ask_agent(query)
        console.print(Panel(Markdown(response), title="[bold blue]🤖 Agent Response", border_style="blue"))


async def single_query_mode(query: str):
    await setup_session()
    response = await ask_agent(query)
    console.print(Panel(Markdown(response), title="[bold blue]🤖 Agent", border_style="blue"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Football Analytics Search")
    parser.add_argument("-q", "--query", help="Single query mode")
    parser.add_argument("--demo", action="store_true", help="Run demo queries")
    args = parser.parse_args()

    if args.demo:
        asyncio.run(demo_mode())
    elif args.query:
        asyncio.run(single_query_mode(args.query))
    else:
        asyncio.run(interactive_mode())
