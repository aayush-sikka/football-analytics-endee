"""
fetch_real_data.py
Fetches REAL football match data from two free APIs:

  1. football-data.org  (free tier — top competitions: PL, UCL, BL1, SA, PD, WC)
     Sign up: https://www.football-data.org/client/register
     Header : X-Auth-Token

  2. API-Football v3 via api-sports.io  (free tier — 100 req/day)
     Sign up: https://dashboard.api-football.com/register
     Header : x-apisports-key

The fetcher:
  - Pulls recent FINISHED matches from target competitions
  - Enriches each match with fixture-level player statistics
  - Normalises both sources into the project's unified schema
  - Feeds directly into Endee (embed + upsert) via the ingestion pipeline

Usage:
    python scripts/fetch_real_data.py                        # fetch + ingest all
    python scripts/fetch_real_data.py --source football-data # only football-data.org
    python scripts/fetch_real_data.py --source api-football  # only API-Football
    python scripts/fetch_real_data.py --save-only            # save JSON, skip Endee
    python scripts/fetch_real_data.py --dry-run              # print without saving
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import httpx
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.progress import track

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))
from embeddings.embedder import MatchEmbedder
from embeddings.endee_client import EndeeClient

load_dotenv()
console = Console()

# ── API Keys (from .env) ────────────────────────────────────────────────
FOOTBALL_DATA_KEY = os.getenv("FOOTBALL_DATA_API_KEY", "")   # football-data.org
API_FOOTBALL_KEY  = os.getenv("API_FOOTBALL_KEY", "")        # api-sports.io / rapidapi

# ── Competition codes ───────────────────────────────────────────────────
# football-data.org competition codes (free tier)
FD_COMPETITIONS = {
    "PL":  "Premier League",
    "CL":  "UEFA Champions League",
    "BL1": "Bundesliga",
    "SA":  "Serie A",
    "PD":  "La Liga",
    "FL1": "Ligue 1",
    "WC":  "FIFA World Cup",
}

# API-Football league IDs (free tier includes current season)
AF_LEAGUES = {
    39:   "Premier League",
    140:  "La Liga",
    135:  "Serie A",
    78:   "Bundesliga",
    2:    "UEFA Champions League",
    1:    "World Cup",
}


# ════════════════════════════════════════════════════════════════════════
#  SOURCE 1 — football-data.org
# ════════════════════════════════════════════════════════════════════════

class FootballDataOrg:
    """
    Fetches matches from football-data.org free API v4.
    Free tier gives: PL, UCL, BL1, SA, PD, FL1, WC (+ more)
    Rate limit    : 10 requests/minute
    """

    BASE = "https://api.football-data.org/v4"

    def __init__(self, api_key: str):
        self.headers = {"X-Auth-Token": api_key}
        self.client = httpx.Client(timeout=30, headers=self.headers)

    def _get(self, path: str, params: dict = None) -> dict:
        url = f"{self.BASE}{path}"
        resp = self.client.get(url, params=params or {})
        resp.raise_for_status()
        time.sleep(6)  # respect 10 req/min rate limit
        return resp.json()

    def fetch_recent_matches(self, competition: str, days_back: int = 30) -> list[dict]:
        """Fetch finished matches for a competition from the last N days."""
        date_from = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        date_to   = datetime.utcnow().strftime("%Y-%m-%d")

        try:
            data = self._get(
                f"/competitions/{competition}/matches",
                params={"status": "FINISHED", "dateFrom": date_from, "dateTo": date_to},
            )
        except httpx.HTTPStatusError as e:
            console.print(f"[red]football-data.org error for {competition}: {e}[/red]")
            return []

        matches = data.get("matches", [])
        console.print(f"  [green]✓[/green] {competition}: {len(matches)} matches fetched")
        return matches

    def fetch_match_detail(self, match_id: int) -> dict:
        """
        Fetch full details for a single match including goals[] and bookings[].
        The bulk /competitions/{code}/matches endpoint returns goals=[] on the
        free tier — this individual endpoint fills that gap.

        Args:
            match_id: The numeric football-data.org match ID (e.g. 538017)

        Returns:
            Raw match detail dict, or {} on error.
        """
        try:
            data = self._get(f"/matches/{match_id}")
            return data
        except httpx.HTTPStatusError as e:
            console.print(f"[yellow]  ⚠ Could not fetch detail for match {match_id}: {e}[/yellow]")
            return {}

    def _extract_scorers(self, goals: list[dict]) -> tuple[list[str], list[str], dict[str, int]]:
        """
        Parse the goals[] array from a match detail response.

        Returns:
            scorers       - list of scorer names (with duplicates for multi-goal players)
            goal_minutes  - matching list of minute strings
            scorer_counts - dict mapping name → total goals in this match
        """
        scorers = []
        goal_minutes = []
        scorer_counts: dict[str, int] = {}

        for g in goals:
            # Skip own goals — attribute to the scoring team's player
            name = None
            if g.get("scorer"):
                name = g["scorer"].get("name")
            if not name:
                continue
            minute = str(g.get("minute", "?"))
            if g.get("injuryTime"):
                minute = f"{minute}+{g['injuryTime']}"
            scorers.append(name)
            goal_minutes.append(minute)
            scorer_counts[name] = scorer_counts.get(name, 0) + 1

        return scorers, goal_minutes, scorer_counts

    def normalise(self, raw: dict, competition_name: str) -> dict | None:
        """Convert football-data.org match format → unified project schema."""
        try:
            home = raw["homeTeam"]["name"]
            away = raw["awayTeam"]["name"]
            score_home = raw["score"]["fullTime"]["home"]
            score_away = raw["score"]["fullTime"]["away"]

            if score_home is None or score_away is None:
                return None  # not fully recorded yet

            # goals[] is populated when fetched via /v4/matches/{id} (detail endpoint)
            # but is always [] from the bulk /competitions/{code}/matches endpoint.
            # enrich_with_detail() can be called afterwards to fill this in.
            goals    = raw.get("goals", [])
            bookings = raw.get("bookings", [])

            scorers, goal_minutes, scorer_counts = self._extract_scorers(goals)

            bookings_text = ""
            if bookings:
                booked = [
                    f"{b['player']['name']} ({b['card']})"
                    for b in bookings
                    if b.get("player") and b.get("card")
                ]
                if booked:
                    bookings_text = f"Bookings: {', '.join(booked)}. "

            scorers_text = ""
            if scorers:
                # Show "Saka (23', 67')" style for multi-goal players
                seen: dict[str, list[str]] = {}
                for name, minute in zip(scorers, goal_minutes):
                    seen.setdefault(name, []).append(minute + "'")
                scorer_parts = [f"{name} ({', '.join(mins)})" for name, mins in seen.items()]
                scorers_text = f"Goalscorers: {', '.join(scorer_parts)}. "

            commentary = (
                f"{home} hosted {away} in the {competition_name}. "
                f"The match finished {score_home}-{score_away}. "
                f"{scorers_text}"
                f"{bookings_text}"
                f"Matchday {raw.get('matchday', '?')} of the "
                f"{raw.get('season', {}).get('startDate', '')[:4]} season."
            )

            # Build player_highlights from scorer_counts so player stat tools work
            player_highlights = [
                {
                    "name":     name,
                    "position": "forward",   # position unknown from this source
                    "goals":    goals_count,
                }
                for name, goals_count in scorer_counts.items()
            ]

            # Determine result tags
            tags = [competition_name.lower().replace(" ", "-")]
            if score_home > score_away:
                tags.append("home-win")
            elif score_away > score_home:
                tags.append("away-win")
            else:
                tags.append("draw")
            total_goals = score_home + score_away
            if total_goals >= 4:
                tags.append("high-scoring")
            if total_goals == 0:
                tags.append("goalless")
            if score_home >= 3 or score_away >= 3:
                tags.append("big-win")

            return {
                "match_id":    f"FD_{raw['id']}",
                "date":        raw["utcDate"][:10],
                "competition": competition_name,
                "home_team":   home,
                "away_team":   away,
                "score":       f"{score_home}-{score_away}",
                "venue":       raw.get("venue", "Unknown"),
                "commentary":  commentary,
                "stats": {
                    "possession":       {"home": None, "away": None},  # not in free tier
                    "shots":            {"home": None, "away": None},
                    "key_passes":       {"home": None, "away": None},
                    "player_highlights": player_highlights,
                },
                "tags":   list(set(tags)),
                "source": "football-data.org",
            }
        except (KeyError, TypeError) as e:
            console.print(f"[yellow]  ⚠ Skipping match (normalise error): {e}[/yellow]")
            return None

    def enrich_with_detail(self, match: dict) -> dict:
        """
        Re-fetch a single already-normalised match using the detail endpoint
        to fill in goalscorers and bookings that the bulk endpoint missed.

        Args:
            match: A normalised match dict (must have match_id like "FD_538017")

        Returns:
            The same match dict, updated with scorer data and richer commentary.
            Returns the original unchanged if the fetch fails.
        """
        match_id_str = match.get("match_id", "")
        if not match_id_str.startswith("FD_"):
            return match  # only applies to football-data.org matches

        try:
            numeric_id = int(match_id_str.replace("FD_", ""))
        except ValueError:
            return match

        detail = self.fetch_match_detail(numeric_id)
        if not detail:
            return match

        goals    = detail.get("goals", [])
        bookings = detail.get("bookings", [])

        if not goals and not bookings:
            return match  # nothing new to add

        scorers, goal_minutes, scorer_counts = self._extract_scorers(goals)

        if not scorer_counts:
            return match

        # Rebuild commentary with scorer info
        home = match["home_team"]
        away = match["away_team"]
        comp = match["competition"]
        score = match["score"]

        seen: dict[str, list[str]] = {}
        for name, minute in zip(scorers, goal_minutes):
            seen.setdefault(name, []).append(minute + "'")
        scorer_parts = [f"{name} ({', '.join(mins)})" for name, mins in seen.items()]
        scorers_text = f"Goalscorers: {', '.join(scorer_parts)}. "

        bookings_text = ""
        if bookings:
            booked = [
                f"{b['player']['name']} ({b['card']})"
                for b in bookings
                if b.get("player") and b.get("card")
            ]
            if booked:
                bookings_text = f"Bookings: {', '.join(booked)}. "

        match["commentary"] = (
            f"{home} hosted {away} in the {comp}. "
            f"The match finished {score}. "
            f"{scorers_text}"
            f"{bookings_text}"
        )
        match["stats"]["player_highlights"] = [
            {"name": name, "position": "forward", "goals": g}
            for name, g in scorer_counts.items()
        ]

        # Add scorer tag
        tags = set(match.get("tags", []))
        if scorer_counts:
            tags.add("scorer-data-available")
        match["tags"] = list(tags)

        return match

    def close(self):
        self.client.close()


# ════════════════════════════════════════════════════════════════════════
#  SOURCE 2 — API-Football v3 (api-sports.io)
# ════════════════════════════════════════════════════════════════════════

class APIFootball:
    """
    Fetches RICH match + player stats from API-Football v3.
    Provides: shots, possession, key passes, player ratings, dribbles, tackles, etc.
    Free tier: 100 requests/day
    Rate limit: 30 requests/minute
    """

    BASE = "https://v3.football.api-sports.io"

    def __init__(self, api_key: str):
        self.headers = {
            "x-apisports-key": api_key,
            "x-apisports-host": "v3.football.api-sports.io",
        }
        self.client = httpx.Client(timeout=30, headers=self.headers)

    def _get(self, path: str, params: dict = None) -> dict:
        url = f"{self.BASE}{path}"
        resp = self.client.get(url, params=params or {})
        resp.raise_for_status()
        time.sleep(2)  # stay well under 30 req/min
        return resp.json()

    def fetch_recent_fixtures(self, league_id: int, season: int, last: int = 10) -> list[dict]:
        """Fetch last N finished fixtures for a league."""
        try:
            data = self._get(
                "/fixtures",
                params={"league": league_id, "season": season, "last": last, "status": "FT"},
            )
        except httpx.HTTPStatusError as e:
            console.print(f"[red]API-Football error for league {league_id}: {e}[/red]")
            return []

        fixtures = data.get("response", [])
        console.print(f"  [green]✓[/green] League {league_id}: {len(fixtures)} fixtures fetched")
        return fixtures

    def fetch_fixture_stats(self, fixture_id: int) -> dict:
        """Fetch team-level match statistics for a fixture."""
        try:
            data = self._get("/fixtures/statistics", params={"fixture": fixture_id})
            return {item["team"]["name"]: item["statistics"] for item in data.get("response", [])}
        except Exception:
            return {}

    def fetch_player_stats(self, fixture_id: int) -> list[dict]:
        """Fetch per-player statistics for a fixture (key passes, dribbles, etc.)."""
        try:
            data = self._get("/fixtures/players", params={"fixture": fixture_id})
            players = []
            for team_block in data.get("response", []):
                for p in team_block.get("players", []):
                    info  = p.get("player", {})
                    stats = p.get("statistics", [{}])[0]
                    players.append({
                        "name":          info.get("name", "Unknown"),
                        "position":      stats.get("games", {}).get("position", "unknown").lower(),
                        "rating":        stats.get("games", {}).get("rating"),
                        "minutes":       stats.get("games", {}).get("minutes"),
                        "goals":         stats.get("goals", {}).get("total") or 0,
                        "assists":       stats.get("goals", {}).get("assists") or 0,
                        "key_passes":    stats.get("passes", {}).get("key") or 0,
                        "pass_accuracy": stats.get("passes", {}).get("accuracy"),
                        "shots":         stats.get("shots", {}).get("total") or 0,
                        "dribbles":      stats.get("dribbles", {}).get("attempts") or 0,
                        "tackles":       stats.get("tackles", {}).get("total") or 0,
                        "duels_won":     stats.get("duels", {}).get("won") or 0,
                    })
            return players
        except Exception:
            return []

    def _extract_stat(self, team_stats: list[dict], stat_type: str) -> int | None:
        """Pull a specific stat value from the team statistics array."""
        for item in team_stats:
            if item.get("type") == stat_type:
                val = item.get("value")
                if val is None:
                    return None
                if isinstance(val, str) and val.endswith("%"):
                    return int(val.rstrip("%"))
                try:
                    return int(val)
                except (ValueError, TypeError):
                    return None
        return None

    def normalise(self, fixture: dict, team_stats: dict, players: list[dict]) -> dict | None:
        """Convert API-Football fixture → unified project schema."""
        try:
            f      = fixture["fixture"]
            home   = fixture["teams"]["home"]["name"]
            away   = fixture["teams"]["away"]["name"]
            goals  = fixture["goals"]
            league = fixture["league"]["name"]

            score_home = goals.get("home")
            score_away = goals.get("away")
            if score_home is None or score_away is None:
                return None

            # ── Possession & shots from team stats ──────────────────────
            home_stats_raw = team_stats.get(home, [])
            away_stats_raw = team_stats.get(away, [])

            possession_home = self._extract_stat(home_stats_raw, "Ball Possession")
            possession_away = self._extract_stat(away_stats_raw, "Ball Possession")
            shots_home      = self._extract_stat(home_stats_raw, "Total Shots")
            shots_away      = self._extract_stat(away_stats_raw, "Total Shots")
            kp_home         = self._extract_stat(home_stats_raw, "Key Passes")
            kp_away         = self._extract_stat(away_stats_raw, "Key Passes")

            # ── Filter meaningful player highlights ─────────────────────
            position_map = {"g": "goalkeeper", "d": "defender", "m": "midfielder", "f": "forward", "unknown": "unknown"}

            highlights = []
            for p in players:
                pos_key = p.get("position", "unknown")[:1].lower()
                position = position_map.get(pos_key, p.get("position", "unknown"))
                p["position"] = position

                # Only include players with notable contributions
                if (
                    p.get("key_passes", 0) >= 1
                    or p.get("goals", 0) >= 1
                    or p.get("assists", 0) >= 1
                    or p.get("dribbles", 0) >= 3
                    or p.get("tackles", 0) >= 3
                ):
                    highlights.append(p)

            # ── Build natural language commentary ───────────────────────
            top_players = sorted(highlights, key=lambda x: x.get("key_passes", 0) + x.get("goals", 0) * 2, reverse=True)[:5]

            player_sentences = []
            for p in top_players:
                parts = [f"{p['name']} ({p['position']})"]
                if p.get("goals"):       parts.append(f"scored {p['goals']} goal(s)")
                if p.get("assists"):     parts.append(f"{p['assists']} assist(s)")
                if p.get("key_passes"): parts.append(f"{p['key_passes']} key passes")
                if p.get("dribbles"):   parts.append(f"{p['dribbles']} dribbles")
                if p.get("tackles"):    parts.append(f"{p['tackles']} tackles")
                if p.get("rating"):     parts.append(f"rated {p['rating']}/10")
                player_sentences.append(", ".join(parts))

            commentary = (
                f"{home} vs {away} in {league}. "
                f"Final score: {score_home}-{score_away}. "
            )
            if possession_home:
                commentary += f"Possession: {home} {possession_home}% - {away} {possession_away}%. "
            if shots_home is not None:
                commentary += f"Shots: {home} {shots_home} - {away} {shots_away}. "
            if player_sentences:
                commentary += "Key performances: " + "; ".join(player_sentences) + "."

            # ── Tags ────────────────────────────────────────────────────
            tags = [league.lower().replace(" ", "-")]
            if score_home > score_away:   tags.append("home-win")
            elif score_away > score_home: tags.append("away-win")
            else:                          tags.append("draw")
            if score_home + score_away >= 4: tags.append("high-scoring")
            if score_home + score_away == 0: tags.append("goalless")
            if any(p.get("key_passes", 0) >= 4 for p in players if "midfielder" in p.get("position","")): 
                tags.append("creative-midfield")
            if possession_home and possession_home >= 60:
                tags.append("dominant-possession-home")
            if possession_away and possession_away >= 60:
                tags.append("dominant-possession-away")

            return {
                "match_id":    f"AF_{f['id']}",
                "date":        f["date"][:10],
                "competition": league,
                "home_team":   home,
                "away_team":   away,
                "score":       f"{score_home}-{score_away}",
                "venue":       f.get("venue", {}).get("name", "Unknown"),
                "commentary":  commentary,
                "stats": {
                    "possession":       {"home": possession_home, "away": possession_away},
                    "shots":            {"home": shots_home,      "away": shots_away},
                    "key_passes":       {"home": kp_home,         "away": kp_away},
                    "player_highlights": highlights,
                },
                "tags": list(set(tags)),
                "source": "api-football",
            }
        except (KeyError, TypeError) as e:
            console.print(f"[yellow]  ⚠ Skipping fixture (normalise error): {e}[/yellow]")
            return None

    def close(self):
        self.client.close()


# ════════════════════════════════════════════════════════════════════════
#  INGEST INTO ENDEE
# ════════════════════════════════════════════════════════════════════════

def ingest_into_endee(matches: list[dict]):
    """Embed all matches and upsert into Endee vector database."""
    console.rule("[bold blue]Ingesting into Endee")

    embedder = MatchEmbedder()
    db = EndeeClient()

    # Ensure index exists (EndeeClient uses create_index, not create_collection)
    db.create_index(dimension=embedder.dimension)

    documents = []
    for match in track(matches, description="Embedding & indexing..."):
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
            "source":      match.get("source", "unknown"),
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

    if documents:
        db.upsert_batch(documents)
        console.print(f"[bold green]✓ Indexed {len(documents)} real matches into Endee![/bold green]")
    else:
        console.print("[yellow]⚠ No documents to index.[/yellow]")

    db.close()
    return documents


# ════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Fetch real football data and ingest into Endee")
    parser.add_argument("--source",    choices=["football-data", "api-football", "both"], default="both")
    parser.add_argument("--save-only", action="store_true", help="Save JSON but don't ingest into Endee")
    parser.add_argument("--dry-run",   action="store_true", help="Print matches, don't save or ingest")
    parser.add_argument("--days",      type=int, default=30,   help="Days back to fetch (football-data.org)")
    parser.add_argument("--last",      type=int, default=5,    help="Last N fixtures per league (API-Football)")
    parser.add_argument("--season",    type=int, default=2024, help="Season year (API-Football)")
    parser.add_argument(
        "--enrich",
        action="store_true",
        help=(
            "Re-fetch individual match details from football-data.org to add "
            "goalscorer data to already-saved matches in sample_data/real_matches.json. "
            "Uses 1 API call per match (rate limited to 10/min). "
            "Usage: python scripts/fetch_real_data.py --enrich --save-only"
        ),
    )
    args = parser.parse_args()

    all_matches: list[dict] = []

    # ── MODE: Enrich existing saved matches with scorer detail ───────────
    if args.enrich:
        if not FOOTBALL_DATA_KEY:
            console.print("[red]✗ FOOTBALL_DATA_API_KEY not set in .env — cannot enrich.[/red]")
            return

        out_path = Path("sample_data/real_matches.json")
        if not out_path.exists():
            console.print(f"[red]✗ {out_path} not found. Run without --enrich first.[/red]")
            return

        console.rule("[bold cyan]Enriching existing matches with goalscorer data")
        with open(out_path) as f:
            existing = json.load(f)

        fd = FootballDataOrg(FOOTBALL_DATA_KEY)
        fd_matches = [m for m in existing if m.get("match_id", "").startswith("FD_")]
        console.print(f"Found {len(fd_matches)} football-data.org matches to enrich")
        console.print(f"[dim]Rate limit: 10 req/min → ~{len(fd_matches) // 10} minutes total[/dim]")

        enriched_count = 0
        for match in track(fd_matches, description="Enriching with scorer data..."):
            before = len(match["stats"]["player_highlights"])
            enriched = fd.enrich_with_detail(match)
            after = len(enriched["stats"]["player_highlights"])
            if after > before:
                enriched_count += 1

        fd.close()
        console.print(f"[green]✓ Added scorer data to {enriched_count} / {len(fd_matches)} matches[/green]")

        if args.dry_run:
            console.print("[yellow]Dry run — not saving.[/yellow]")
            return

        with open(out_path, "w") as f:
            json.dump(existing, f, indent=2)
        console.print(f"[green]✓ Saved enriched data → {out_path}[/green]")

        if not args.save_only:
            ingest_into_endee(existing)
        return

    # ── SOURCE 1: football-data.org ──────────────────────────────────────
    if args.source in ("football-data", "both"):
        if not FOOTBALL_DATA_KEY:
            console.print("[yellow]⚠ FOOTBALL_DATA_API_KEY not set in .env — skipping football-data.org[/yellow]")
        else:
            console.rule("[bold cyan]football-data.org")
            fd = FootballDataOrg(FOOTBALL_DATA_KEY)

            for code, name in FD_COMPETITIONS.items():
                console.print(f"Fetching {name} ({code})...")
                raw_matches = fd.fetch_recent_matches(code, days_back=args.days)
                for raw in raw_matches:
                    normalised = fd.normalise(raw, name)
                    if normalised:
                        all_matches.append(normalised)

            fd.close()
            console.print(f"[green]football-data.org total: {len(all_matches)} matches[/green]")

    # ── SOURCE 2: API-Football ───────────────────────────────────────────
    if args.source in ("api-football", "both"):
        if not API_FOOTBALL_KEY:
            console.print("[yellow]⚠ API_FOOTBALL_KEY not set in .env — skipping API-Football[/yellow]")
        else:
            console.rule("[bold cyan]API-Football v3")
            af = APIFootball(API_FOOTBALL_KEY)
            af_matches = []

            for league_id, league_name in AF_LEAGUES.items():
                console.print(f"Fetching {league_name} (league {league_id}, season {args.season})...")
                fixtures = af.fetch_recent_fixtures(league_id, args.season, last=args.last)

                for fixture in track(fixtures, description=f"  Enriching {league_name}..."):
                    fixture_id = fixture["fixture"]["id"]

                    # Fetch detailed stats and player data
                    team_stats_data = af.fetch_fixture_stats(fixture_id)
                    players         = af.fetch_player_stats(fixture_id)

                    normalised = af.normalise(fixture, team_stats_data, players)
                    if normalised:
                        af_matches.append(normalised)

            af.close()
            console.print(f"[green]API-Football total: {len(af_matches)} matches[/green]")
            all_matches.extend(af_matches)

    # ── De-duplicate by match_id ─────────────────────────────────────────
    seen = set()
    unique_matches = []
    for m in all_matches:
        if m["match_id"] not in seen:
            seen.add(m["match_id"])
            unique_matches.append(m)

    console.print(f"\n[bold]Total unique matches fetched: {len(unique_matches)}[/bold]")

    if not unique_matches:
        console.print("[red]No matches fetched. Check your API keys in .env[/red]")
        return

    # ── Summary table ────────────────────────────────────────────────────
    table = Table(title="Fetched Matches", show_lines=True)
    table.add_column("ID",          style="cyan",   max_width=15)
    table.add_column("Match",       style="white",  max_width=35)
    table.add_column("Competition", style="yellow", max_width=25)
    table.add_column("Score",       style="green",  max_width=8)
    table.add_column("Source",      style="dim",    max_width=15)

    for m in unique_matches[:20]:
        table.add_row(
            m["match_id"],
            f"{m['home_team']} vs {m['away_team']}",
            m["competition"],
            m["score"],
            m.get("source", "?"),
        )
    if len(unique_matches) > 20:
        table.add_row("...", f"({len(unique_matches) - 20} more)", "", "", "")

    console.print(table)

    if args.dry_run:
        console.print("[yellow]Dry run — not saving.[/yellow]")
        return

    # ── Save to JSON ─────────────────────────────────────────────────────
    out_path = Path("sample_data/real_matches.json")
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(unique_matches, f, indent=2)
    console.print(f"[green]✓ Saved {len(unique_matches)} matches → {out_path}[/green]")

    # ── Ingest into Endee ─────────────────────────────────────────────────
    if not args.save_only:
        ingest_into_endee(unique_matches)


if __name__ == "__main__":
    main()