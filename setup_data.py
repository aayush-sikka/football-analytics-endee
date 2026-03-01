"""
setup_data.py
One-command setup: fetch real data → ingest into Endee → verify.

Usage:
    python setup_data.py              # fetch real data + ingest
    python setup_data.py --sample     # skip fetch, use bundled sample data
    python setup_data.py --reset      # wipe Endee index first
"""

import sys
import argparse
import subprocess
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

console = Console()

REAL_DATA = Path("sample_data/real_matches.json")


def step(title: str):
    console.rule(f"[bold cyan]{title}")


def run(cmd: list[str]) -> bool:
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true", help="Skip API fetch, use bundled mock data")
    parser.add_argument("--reset",  action="store_true", help="Wipe Endee index before ingesting")
    args = parser.parse_args()

    console.print(Panel.fit(
        "[bold yellow]⚽ Football Analytics — Data Setup[/bold yellow]\n"
        "[dim]Fetch → Embed → Store in Endee[/dim]",
        border_style="green",
    ))

    # ── Step 1: Fetch real data (unless --sample) ──────────────────────
    if not args.sample:
        step("Step 1 — Fetching real match data")
        ok = run([sys.executable, "scripts/fetch_real_data.py"])
        if not ok:
            console.print("[yellow]⚠ Real data fetch failed or no API keys set.[/yellow]")
            console.print("[dim]  Falling back to bundled sample data.[/dim]")
    else:
        step("Step 1 — Skipped (--sample flag)")
        console.print("[dim]Using bundled sample_data/matches.json[/dim]")

    # ── Step 2: Ingest into Endee ──────────────────────────────────────
    step("Step 2 — Ingesting into Endee")
    ingest_cmd = [sys.executable, "scripts/ingest.py"]
    if args.reset:
        ingest_cmd.append("--reset")
    ok = run(ingest_cmd)
    if not ok:
        console.print("[red]✗ Ingestion failed. Is Endee running?[/red]")
        console.print("[dim]  docker-compose up endee -d[/dim]")
        sys.exit(1)

    # ── Step 3: Done ───────────────────────────────────────────────────
    step("✅ Setup Complete")
    console.print("\n[bold green]Everything is ready! Run the agent:[/bold green]")
    console.print("  [cyan]python main.py[/cyan]          — interactive chat")
    console.print("  [cyan]python main.py --demo[/cyan]   — preset demo queries")
    console.print("  [cyan]uvicorn api:app --reload[/cyan] — REST API on :8000\n")


if __name__ == "__main__":
    main()