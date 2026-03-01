"""
ingest.py
Unified ingestion script — always prefers real data over sample data.

Priority:
  1. sample_data/real_matches.json   (fetched from football-data.org / API-Football)
  2. sample_data/matches.json        (bundled mock data — fallback only)

Usage:
    python scripts/ingest.py                          # auto-pick best data
    python scripts/ingest.py --file sample_data/real_matches.json
    python scripts/ingest.py --file sample_data/matches.json
    python scripts/ingest.py --reset                  # wipe index then re-ingest
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from embeddings.embedder import MatchEmbedder, load_matches
from embeddings.endee_client import EndeeClient
from rich.console import Console
from rich.progress import track
from rich.table import Table

console = Console()

REAL_DATA_PATH   = Path("sample_data/real_matches.json")
SAMPLE_DATA_PATH = Path("sample_data/matches.json")


def pick_data_file(override: str | None = None) -> Path:
    """Return the best available data file."""
    if override:
        p = Path(override)
        if not p.exists():
            console.print(f"[red]File not found: {p}[/red]")
            sys.exit(1)
        return p

    if REAL_DATA_PATH.exists():
        console.print(f"[green]✓ Using REAL data:[/green] {REAL_DATA_PATH}")
        return REAL_DATA_PATH

    console.print(f"[yellow]⚠ Real data not found — falling back to sample data[/yellow]")
    console.print(f"[dim]  Run: python scripts/fetch_real_data.py  to get live data[/dim]")
    return SAMPLE_DATA_PATH


def ingest_matches(data_path: Path, reset: bool = False):
    console.rule("[bold blue]⚽ Football Analytics — Endee Ingestion Pipeline")

    matches = load_matches(data_path)
    console.print(f"[green]✓[/green] Loaded {len(matches)} matches from {data_path}")

    embedder = MatchEmbedder()
    db = EndeeClient()

    if reset:
        console.print("[yellow]⚠ Resetting Endee index...[/yellow]")
        db.delete_index()

    db.create_index(dimension=embedder.dimension)

    documents = []
    for match in track(matches, description="Embedding matches..."):
        doc_id, vector, text = embedder.embed_match(match)

        metadata = {
            "match_id":    match["match_id"],
            "home_team":   match["home_team"],
            "away_team":   match["away_team"],
            "date":        match["date"],
            "competition": match["competition"],
            "score":       match["score"],
            "venue":       match.get("venue", ""),
            "tags":        match.get("tags", []),
            "source":      match.get("source", "sample"),
            "commentary":  match.get("commentary", "")[:600],
            "stats_summary": {
                "possession_home":   match["stats"]["possession"].get("home"),
                "possession_away":   match["stats"]["possession"].get("away"),
                "shots_home":        match["stats"]["shots"].get("home"),
                "shots_away":        match["stats"]["shots"].get("away"),
                "key_passes_home":   match["stats"]["key_passes"].get("home"),
                "key_passes_away":   match["stats"]["key_passes"].get("away"),
                "player_highlights": match["stats"].get("player_highlights", []),
            },
            "embedded_text": text,
        }
        documents.append({"id": doc_id, "vector": vector, "metadata": metadata})

    db.upsert_batch(documents)
    console.print(f"[bold green]✓ Indexed {len(documents)} matches into Endee![/bold green]")

    # Summary table
    table = Table(title=f"Indexed Matches ({data_path.name})", show_lines=True)
    table.add_column("ID",          style="cyan")
    table.add_column("Match",       style="white")
    table.add_column("Competition", style="yellow")
    table.add_column("Score",       style="green")
    table.add_column("Source",      style="dim")

    for match in matches[:20]:
        table.add_row(
            match["match_id"],
            f"{match['home_team']} vs {match['away_team']}",
            match["competition"],
            match["score"],
            match.get("source", "sample"),
        )
    if len(matches) > 20:
        table.add_row("...", f"({len(matches)-20} more)", "", "", "")

    console.print(table)
    db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest match data into Endee")
    parser.add_argument("--file",  default=None, help="Path to match JSON file (auto-detected if not set)")
    parser.add_argument("--reset", action="store_true", help="Delete index before ingesting")
    args = parser.parse_args()

    data_path = pick_data_file(args.file)
    ingest_matches(data_path, reset=args.reset)