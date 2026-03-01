"""
football_agent.py
Google ADK-powered football analytics agent.
Uses Endee for semantic vector search + Gemini for intelligent analysis.

Tools:
  1. semantic_match_search  — find similar matches by concept/description
  2. find_match             — look up a match by team name, ID, competition, or date (NO exact ID needed)
  3. list_matches           — browse/list available matches with optional filters
  4. player_stat_search     — filter matches by player position + stat threshold
  5. analyze_match          — deep analysis of a specific match by ID or team names
"""

import os
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from embeddings.embedder import MatchEmbedder
from embeddings.endee_client import EndeeClient
from dotenv import load_dotenv

load_dotenv()

_embedder: MatchEmbedder | None = None
_db: EndeeClient | None = None

TOP_K = int(os.getenv("TOP_K_RESULTS", 5))


def _get_embedder() -> MatchEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = MatchEmbedder()
    return _embedder


def _get_db() -> EndeeClient:
    global _db
    if _db is None:
        _db = EndeeClient()
    return _db


def _format_match_summary(meta: dict) -> dict:
    """Standardise the shape of a match summary returned to the agent."""
    stats = meta.get("stats_summary", {})
    return {
        "match_id":       meta.get("match_id", ""),
        "match":          f"{meta.get('home_team', '?')} vs {meta.get('away_team', '?')}",
        "home_team":      meta.get("home_team", ""),
        "away_team":      meta.get("away_team", ""),
        "date":           meta.get("date", ""),
        "competition":    meta.get("competition", ""),
        "score":          meta.get("score", ""),
        "venue":          meta.get("venue", ""),
        "tags":           meta.get("tags", []),
        "commentary":     meta.get("commentary", ""),
        "possession":     {
            "home": stats.get("possession_home"),
            "away": stats.get("possession_away"),
        },
        "shots": {
            "home": stats.get("shots_home"),
            "away": stats.get("shots_away"),
        },
        "key_passes": {
            "home": stats.get("key_passes_home"),
            "away": stats.get("key_passes_away"),
        },
        "player_highlights": stats.get("player_highlights", []),
        "source":         meta.get("source", ""),
    }


# ======================================================================= #
#  TOOL 1 — Semantic Match Search                                          #
# ======================================================================= #

def semantic_match_search(query: str, top_k: int = 5) -> str:
    """
    Search for football matches semantically using any natural language description.
    Use this for broad or descriptive queries like:
    - "high scoring games"
    - "matches with dominant pressing"
    - "games where one team completely outplayed the other"
    - "World Cup qualifier matches"
    - "games like El Clasico"

    Args:
        query:  Natural language description of what you're looking for.
        top_k:  How many results to return (1-10, default 5).

    Returns:
        JSON with ranked match results and similarity scores.
    """
    top_k = min(max(top_k, 1), 10)
    embedder = _get_embedder()
    db = _get_db()

    query_vector = embedder.embed_query(query)
    results = db.search(query_vector=query_vector, top_k=top_k)

    if not results:
        return json.dumps({"matches": [], "message": "No matches found for your query. Try broader terms."})

    formatted = []
    for r in results:
        meta = r.get("metadata", {})
        summary = _format_match_summary(meta)
        summary["similarity_score"] = round(r.get("score", 0), 4)
        formatted.append(summary)

    return json.dumps({"query": query, "total_found": len(formatted), "matches": formatted}, indent=2)


# ======================================================================= #
#  TOOL 2 — Find Match (by team name, ID, competition, or date)           #
# ======================================================================= #

def find_match(
    team_name: str = "",
    match_id: str = "",
    competition: str = "",
    date: str = "",
    top_k: int = 5,
) -> str:
    """
    Find a match when you don't know the exact match ID.
    This is the primary way to look up a specific game.
    At least ONE parameter must be provided.

    Args:
        team_name:   Any part of either team's name, e.g. "Arsenal", "Barcelona", "Man City"
        match_id:    Exact match ID if you already know it (e.g. "FD_538020", "M001")
        competition: Competition name or partial name, e.g. "Premier League", "Champions League"
        date:        Date string or partial date, e.g. "2024-03-15" or "2024-03"
        top_k:       Max number of results (default 5)

    Returns:
        JSON with matching matches ranked by relevance.

    Examples:
        find_match(team_name="Arsenal")                            → all Arsenal matches
        find_match(team_name="Liverpool", competition="Premier")   → Liverpool PL matches
        find_match(team_name="Arsenal", team_name="Leeds")         → specific fixture
        find_match(match_id="FD_538020")                           → exact match
    """
    if not any([team_name, match_id, competition, date]):
        return json.dumps({"error": "Provide at least one of: team_name, match_id, competition, or date."})

    # If we have an exact match_id, try direct fetch first
    if match_id:
        db = _get_db()
        point = db.get(match_id)
        if point:
            meta = point.get("metadata", {})
            return json.dumps({
                "search_type": "exact_id",
                "total_found": 1,
                "matches": [_format_match_summary(meta)],
            }, indent=2)

    # Build a semantic query from the provided parameters
    query_parts = []
    if team_name:
        query_parts.append(f"match featuring {team_name}")
    if competition:
        query_parts.append(f"in {competition}")
    if date:
        query_parts.append(f"on {date}")

    semantic_query = " ".join(query_parts) if query_parts else "football match"

    embedder = _get_embedder()
    db = _get_db()
    query_vector = embedder.embed_query(semantic_query)
    results = db.search(query_vector=query_vector, top_k=50)  # search broadly then filter

    # Post-filter by exact text matches on name/competition/date
    filtered = []
    team_lower = team_name.lower()
    comp_lower = competition.lower()

    for r in results:
        meta = r.get("metadata", {})
        home = meta.get("home_team", "").lower()
        away = meta.get("away_team", "").lower()
        comp = meta.get("competition", "").lower()
        d    = meta.get("date", "")

        # Apply filters
        if team_name and team_lower not in home and team_lower not in away:
            continue
        if competition and comp_lower not in comp:
            continue
        if date and date not in d:
            continue

        summary = _format_match_summary(meta)
        summary["similarity_score"] = round(r.get("score", 0), 4)
        filtered.append(summary)

        if len(filtered) >= top_k:
            break

    # If strict filtering gave nothing, fall back to semantic-only results
    if not filtered:
        filtered = []
        for r in results[:top_k]:
            meta = r.get("metadata", {})
            summary = _format_match_summary(meta)
            summary["similarity_score"] = round(r.get("score", 0), 4)
            filtered.append(summary)

        return json.dumps({
            "search_type": "semantic_fallback",
            "note": f"No exact matches for '{team_name or competition or date}'. Showing closest semantic results.",
            "total_found": len(filtered),
            "matches": filtered,
        }, indent=2)

    return json.dumps({
        "search_type": "filtered",
        "total_found": len(filtered),
        "matches": filtered,
    }, indent=2)


# ======================================================================= #
#  TOOL 3 — List Matches                                                   #
# ======================================================================= #

def list_matches(
    competition: str = "",
    team: str = "",
    limit: int = 20,
) -> str:
    """
    Browse and list available matches in the database.
    Use this when the user asks what matches are available, 
    wants to see all games in a competition, or you need to 
    discover what data exists before doing deeper analysis.

    Args:
        competition: Filter by competition name (partial match OK), e.g. "Premier League"
        team:        Filter by team name (partial match OK), e.g. "Arsenal"
        limit:       How many matches to return (default 20, max 100)

    Returns:
        JSON with a list of matches and a summary of competitions/teams available.
    """
    limit = min(max(limit, 1), 100)
    db = _get_db()
    all_points = db.list_all(limit=200)

    matches = []
    competitions_seen = {}
    teams_seen = set()

    comp_lower = competition.lower()
    team_lower = team.lower()

    for point in all_points:
        meta = point.get("metadata", {})
        home = meta.get("home_team", "")
        away = meta.get("away_team", "")
        comp = meta.get("competition", "")

        # Track all available competitions and teams
        competitions_seen[comp] = competitions_seen.get(comp, 0) + 1
        teams_seen.add(home)
        teams_seen.add(away)

        # Apply filters
        if competition and comp_lower not in comp.lower():
            continue
        if team and team_lower not in home.lower() and team_lower not in away.lower():
            continue

        matches.append({
            "match_id":    meta.get("match_id", ""),
            "match":       f"{home} vs {away}",
            "date":        meta.get("date", ""),
            "competition": comp,
            "score":       meta.get("score", ""),
            "tags":        meta.get("tags", []),
            "has_stats":   bool(meta.get("stats_summary", {}).get("player_highlights")),
        })

    # Sort by date descending
    matches.sort(key=lambda m: m["date"], reverse=True)
    matches = matches[:limit]

    return json.dumps({
        "total_returned": len(matches),
        "available_competitions": competitions_seen,
        "matches": matches,
    }, indent=2)




# ======================================================================= #
#  SHARED HELPER — Smart Team Name Resolver                                #
# ======================================================================= #

# Common short-name aliases → canonical search token
TEAM_ALIASES = {
    "barca":      "fc barcelona",
    "barcelona":  "fc barcelona",
    "barça":      "fc barcelona",
    "real madrid": "real madrid",
    "madrid":     "real madrid",
    "man city":   "manchester city",
    "man utd":    "manchester united",
    "man united": "manchester united",
    "psg":        "paris saint-germain",
    "paris":      "paris saint-germain",
    "inter":      "internazionale",
    "inter milan":"internazionale",
    "ac milan":   "ac milan",
    "milan":      "ac milan",
    "juve":       "juventus",
    "juventus":   "juventus",
    "bvb":        "borussia dortmund",
    "dortmund":   "borussia dortmund",
    "atletico":   "atlético",
    "atleti":     "atlético",
    "leverkusen": "bayer 04 leverkusen",
    "monaco":     "as monaco",
    "benfica":    "sport lisboa e benfica",
    "porto":      "fc porto",
    "ajax":       "afc ajax",
}


def _resolve_team(query_name: str, all_team_names: list[str]) -> list[str]:
    """
    Given a fuzzy team name like 'barca', 'madrid', 'man city',
    return the list of exact team names from the database that match.
    Avoids false positives: 'barcelona' should NOT match 'RCD Espanyol de Barcelona'.
    """
    q = query_name.lower().strip()

    # Step 1: apply alias map
    canonical = TEAM_ALIASES.get(q, q)

    matched = []
    for name in all_team_names:
        name_lower = name.lower()

        # Exact token match: "barcelona" → must appear as a standalone word or prefix,
        # not just as a substring in a longer word.
        # Strategy: split team name into tokens and check if canonical is in any token
        tokens = name_lower.replace("-", " ").replace(".", " ").split()

        # Full canonical is a substring of the full lowercase name
        if canonical in name_lower:
            # Extra guard: avoid "Espanyol de Barcelona" matching "barcelona"
            # if the canonical is just a city name appearing after "de"
            if " de " + canonical in name_lower and canonical not in name_lower.split(" de ")[0]:
                continue
            matched.append(name)
            continue

        # Also try: any token of canonical matches any token of team name
        canonical_tokens = canonical.split()
        if any(ct in tokens for ct in canonical_tokens if len(ct) > 4):
            matched.append(name)

    return matched


# ======================================================================= #
#  TOOL 4 — Team Stats                                                     #
# ======================================================================= #

def team_stats(
    team_name: str,
    competition: str = "",
    last_n: int = 0,
    stat_focus: str = "all",
) -> str:
    """
    Get comprehensive statistics for a team across all their matches.
    This is the go-to tool for any query about ONE team's performance.

    Use for queries like:
    - "barca stats"                     → team_stats("barcelona")
    - "Barcelona goal statistics"       → team_stats("barcelona", stat_focus="goals")
    - "Barcelona's last 5 CL matches"   → team_stats("barcelona", competition="Champions League", last_n=5)
    - "how has Arsenal been doing?"     → team_stats("Arsenal")
    - "Bayern Munich possession stats"  → team_stats("Bayern", stat_focus="possession")
    - "Real Madrid results this season" → team_stats("Real Madrid")

    Args:
        team_name:   Team name — short names and nicknames work:
                     "barca", "Barcelona", "Real Madrid", "Madrid", "Bayern",
                     "Man City", "Man United", "PSG", "Juve", "Inter", "Atletico"
        competition: Optional filter: "La Liga", "Champions League", "Premier League",
                     "Bundesliga", "Serie A", "Ligue 1". Leave empty for all competitions.
        last_n:      Only return the last N matches (0 = all matches). e.g. last_n=5
        stat_focus:  What to emphasise in the summary:
                     "all" (default), "goals", "possession", "shots", "defensive"

    Returns:
        JSON with: team identity, overall record (W/D/L), total goals scored/conceded,
        goal difference, per-competition breakdown, last N match results,
        and per-match stats (possession, shots, key passes) where available.
    """
    db = _get_db()
    all_points = db.list_all(limit=300)

    # Build full list of team names in DB
    all_team_names = list({
        p.get("metadata", {}).get("home_team", "")
        for p in all_points
    } | {
        p.get("metadata", {}).get("away_team", "")
        for p in all_points
    })
    all_team_names = [t for t in all_team_names if t]

    # Resolve fuzzy name → exact DB name(s)
    resolved_names = _resolve_team(team_name, all_team_names)

    if not resolved_names:
        # Return available teams to help user
        return json.dumps({
            "error":   f"No team found matching '{team_name}'.",
            "hint":    "Try a longer name or check spelling.",
            "sample_teams_in_db": sorted(all_team_names)[:30],
        }, indent=2)

    # Disambiguate: prefer the shortest/most canonical name if multiple matched
    # e.g. ["FC Barcelona", "RCD Espanyol de Barcelona"] → pick "FC Barcelona" for "barcelona"
    q_lower = team_name.lower().strip()
    canonical = TEAM_ALIASES.get(q_lower, q_lower)
    # Sort by how well the canonical matches the team name (shorter match = better)
    resolved_names.sort(key=lambda n: (
        0 if n.lower() == canonical else
        1 if n.lower().startswith(canonical) else
        2 if canonical in n.lower().split() else 3
    ))
    # Pick the best single match (first after sort)
    primary_name = resolved_names[0]
    comp_lower = competition.lower().strip()

    # ── Collect this team's matches ──────────────────────────────────────
    team_matches = []
    for point in all_points:
        meta = point.get("metadata", {})
        home = meta.get("home_team", "")
        away = meta.get("away_team", "")

        is_home = home == primary_name
        is_away = away == primary_name
        if not is_home and not is_away:
            continue

        comp = meta.get("competition", "")
        if comp_lower and comp_lower not in comp.lower():
            continue

        # Parse score
        score_raw = meta.get("score", "")
        home_g, away_g = None, None
        try:
            parts = score_raw.split("-")
            home_g, away_g = int(parts[0].strip()), int(parts[1].strip())
        except Exception:
            pass

        if is_home:
            team_g   = home_g
            opp_g    = away_g
            opponent = away
        else:
            team_g   = away_g
            opp_g    = home_g
            opponent = home

        # Result
        if team_g is not None and opp_g is not None:
            if team_g > opp_g:   result = "W"
            elif team_g == opp_g: result = "D"
            else:                 result = "L"
        else:
            result = "?"

        # Stats
        stats = meta.get("stats_summary", {})
        if is_home:
            possession = stats.get("possession_home")
            shots      = stats.get("shots_home")
            key_passes = stats.get("key_passes_home")
        else:
            possession = stats.get("possession_away")
            shots      = stats.get("shots_away")
            key_passes = stats.get("key_passes_away")

        team_matches.append({
            "match_id":        meta.get("match_id"),
            "date":            meta.get("date", ""),
            "competition":     comp,
            "opponent":        opponent,
            "venue":           "Home" if is_home else "Away",
            "score":           score_raw,
            "team_goals":      team_g,
            "opponent_goals":  opp_g,
            "result":          result,
            "possession":      possession,
            "shots":           shots,
            "key_passes":      key_passes,
            "tags":            meta.get("tags", []),
            "player_highlights": stats.get("player_highlights", []),
        })

    if not team_matches:
        return json.dumps({
            "error": f"No matches found for '{primary_name}'"
                     + (f" in '{competition}'" if competition else "") + ".",
            "resolved_team": primary_name,
            "hint": "Try without a competition filter, or use list_matches() to see what data is available.",
        }, indent=2)

    # Sort by date descending
    team_matches.sort(key=lambda m: m.get("date", ""), reverse=True)

    # Apply last_n filter AFTER sorting
    display_matches = team_matches[:last_n] if last_n > 0 else team_matches

    # ── Compute aggregate record ─────────────────────────────────────────
    wins = sum(1 for m in team_matches if m["result"] == "W")
    draws = sum(1 for m in team_matches if m["result"] == "D")
    losses = sum(1 for m in team_matches if m["result"] == "L")
    goals_scored = sum(m["team_goals"] for m in team_matches if m["team_goals"] is not None)
    goals_conceded = sum(m["opponent_goals"] for m in team_matches if m["opponent_goals"] is not None)

    # Per-competition breakdown
    comp_breakdown: dict[str, dict] = {}
    for m in team_matches:
        c = m["competition"]
        if c not in comp_breakdown:
            comp_breakdown[c] = {"matches": 0, "wins": 0, "draws": 0, "losses": 0,
                                  "goals_scored": 0, "goals_conceded": 0}
        comp_breakdown[c]["matches"] += 1
        if m["result"] == "W": comp_breakdown[c]["wins"] += 1
        elif m["result"] == "D": comp_breakdown[c]["draws"] += 1
        elif m["result"] == "L": comp_breakdown[c]["losses"] += 1
        if m["team_goals"] is not None:
            comp_breakdown[c]["goals_scored"] += m["team_goals"]
        if m["opponent_goals"] is not None:
            comp_breakdown[c]["goals_conceded"] += m["opponent_goals"]

    # Average stats (when available)
    poss_vals  = [m["possession"] for m in team_matches if m["possession"] is not None]
    shots_vals = [m["shots"]      for m in team_matches if m["shots"]      is not None]
    kp_vals    = [m["key_passes"] for m in team_matches if m["key_passes"] is not None]

    # Form string (last 5 results)
    form = "".join(m["result"] for m in team_matches[:5])

    return json.dumps({
        "team":             primary_name,
        "query_name":       team_name,
        "competition_filter": competition or "all competitions",
        "total_matches":    len(team_matches),
        "record": {
            "wins":          wins,
            "draws":         draws,
            "losses":        losses,
            "goals_scored":  goals_scored,
            "goals_conceded": goals_conceded,
            "goal_difference": goals_scored - goals_conceded,
            "win_rate":      f"{round(wins/len(team_matches)*100)}%" if team_matches else "N/A",
            "form_last_5":   form,
        },
        "averages_when_available": {
            "avg_possession": round(sum(poss_vals)/len(poss_vals), 1) if poss_vals else None,
            "avg_shots":      round(sum(shots_vals)/len(shots_vals), 1) if shots_vals else None,
            "avg_key_passes": round(sum(kp_vals)/len(kp_vals), 1) if kp_vals else None,
        },
        "by_competition": comp_breakdown,
        "showing_matches": f"last {last_n}" if last_n > 0 else "all",
        "matches": display_matches,
    }, indent=2)


# ======================================================================= #
#  TOOL 5 — Head-to-Head Stats                                             #
# ======================================================================= #

def head_to_head_stats(
    team_a: str,
    team_b: str,
    competition: str = "",
) -> str:
    """
    Show complete head-to-head record between two teams.
    Covers all indexed matches where both teams played each other.
    Works with partial team names — "Real Madrid" or "Madrid" both work.

    Args:
        team_a:      First team name or partial name, e.g. "Real Madrid", "Arsenal", "Bayern"
        team_b:      Second team name or partial name, e.g. "Barcelona", "Chelsea", "Dortmund"
        competition: Optional — filter by competition, e.g. "Champions League"

    Returns:
        JSON with full H2H record: wins, draws, losses, goals scored/conceded,
        per-match breakdown sorted by date, and aggregate stats where available.

    Examples:
        head_to_head_stats("Real Madrid", "Barcelona")
        head_to_head_stats("Arsenal", "Chelsea", competition="Premier League")
        head_to_head_stats("Bayern", "Dortmund")
    """
    db = _get_db()
    all_points = db.list_all(limit=300)

    a_lower = team_a.lower().strip()
    b_lower = team_b.lower().strip()
    comp_lower = competition.lower().strip()

    def _parse_score(score_str: str):
        """Parse '3-2' → (3, 2). Returns (None, None) on failure."""
        try:
            parts = str(score_str).split("-")
            return int(parts[0].strip()), int(parts[1].strip())
        except Exception:
            return None, None

    h2h_matches = []
    # Aggregate stats across all H2H matches
    record = {
        "team_a": team_a,
        "team_b": team_b,
        "team_a_wins":   0,
        "team_b_wins":   0,
        "draws":         0,
        "team_a_goals":  0,
        "team_b_goals":  0,
        "total_matches": 0,
        # Aggregated when available
        "avg_possession_a":    None,
        "avg_possession_b":    None,
        "avg_shots_a":         None,
        "avg_shots_b":         None,
        "avg_key_passes_a":    None,
        "avg_key_passes_b":    None,
    }

    possession_a_vals, possession_b_vals = [], []
    shots_a_vals, shots_b_vals = [], []
    key_passes_a_vals, key_passes_b_vals = [], []

    for point in all_points:
        meta = point.get("metadata", {})
        home = meta.get("home_team", "").lower()
        away = meta.get("away_team", "").lower()
        comp  = meta.get("competition", "").lower()

        # Check if this is an A vs B or B vs A fixture
        a_is_home = a_lower in home and b_lower in away
        b_is_home = b_lower in home and a_lower in away

        if not a_is_home and not b_is_home:
            continue

        # Optional competition filter
        if comp_lower and comp_lower not in comp:
            continue

        # Parse score
        score_raw = meta.get("score", "")
        home_g, away_g = _parse_score(score_raw)

        # Assign goals relative to team_a perspective
        if a_is_home:
            a_goals = home_g
            b_goals = away_g
        else:
            a_goals = away_g
            b_goals = home_g

        # Determine result from team_a's perspective
        if a_goals is not None and b_goals is not None:
            if a_goals > b_goals:
                result_for_a = f"{team_a} win"
                record["team_a_wins"] += 1
            elif b_goals > a_goals:
                result_for_a = f"{team_b} win"
                record["team_b_wins"] += 1
            else:
                result_for_a = "Draw"
                record["draws"] += 1
            record["team_a_goals"] += a_goals
            record["team_b_goals"] += b_goals
        else:
            result_for_a = "Unknown"

        # Collect optional stats
        stats = meta.get("stats_summary", {})
        if a_is_home:
            ph, pa = stats.get("possession_home"), stats.get("possession_away")
            sh, sa = stats.get("shots_home"), stats.get("shots_away")
            kph, kpa = stats.get("key_passes_home"), stats.get("key_passes_away")
        else:
            ph, pa = stats.get("possession_away"), stats.get("possession_home")
            sh, sa = stats.get("shots_away"), stats.get("shots_home")
            kph, kpa = stats.get("key_passes_away"), stats.get("key_passes_home")

        if ph is not None: possession_a_vals.append(ph)
        if pa is not None: possession_b_vals.append(pa)
        if sh is not None: shots_a_vals.append(sh)
        if sa is not None: shots_b_vals.append(sa)
        if kph is not None: key_passes_a_vals.append(kph)
        if kpa is not None: key_passes_b_vals.append(kpa)

        h2h_matches.append({
            "match_id":    meta.get("match_id"),
            "date":        meta.get("date"),
            "competition": meta.get("competition"),
            "home_team":   meta.get("home_team"),
            "away_team":   meta.get("away_team"),
            "score":       score_raw,
            f"{team_a}_goals": a_goals,
            f"{team_b}_goals": b_goals,
            "result":      result_for_a,
            "venue":       meta.get("venue", ""),
            "tags":        meta.get("tags", []),
            "possession":  {team_a: ph, team_b: pa} if ph is not None else None,
            "shots":       {team_a: sh, team_b: sa} if sh is not None else None,
            "key_passes":  {team_a: kph, team_b: kpa} if kph is not None else None,
            "player_highlights": stats.get("player_highlights", []),
        })

    if not h2h_matches:
        # Try a fuzzy fallback: one team found but not combined
        all_a = [p for p in all_points if a_lower in p.get("metadata", {}).get("home_team", "").lower()
                                       or a_lower in p.get("metadata", {}).get("away_team", "").lower()]
        all_b = [p for p in all_points if b_lower in p.get("metadata", {}).get("home_team", "").lower()
                                       or b_lower in p.get("metadata", {}).get("away_team", "").lower()]
        return json.dumps({
            "error": f"No head-to-head matches found between '{team_a}' and '{team_b}'.",
            "hint":  (
                f"Found {len(all_a)} matches involving '{team_a}' and "
                f"{len(all_b)} matches involving '{team_b}' individually. "
                "They may not have played each other in the indexed data, or try shorter name variants."
            ),
        }, indent=2)

    # Compute averages
    record["total_matches"] = len(h2h_matches)
    if possession_a_vals:
        record["avg_possession_a"] = round(sum(possession_a_vals) / len(possession_a_vals), 1)
        record["avg_possession_b"] = round(sum(possession_b_vals) / len(possession_b_vals), 1)
    if shots_a_vals:
        record["avg_shots_a"] = round(sum(shots_a_vals) / len(shots_a_vals), 1)
        record["avg_shots_b"] = round(sum(shots_b_vals) / len(shots_b_vals), 1)
    if key_passes_a_vals:
        record["avg_key_passes_a"] = round(sum(key_passes_a_vals) / len(key_passes_a_vals), 1)
        record["avg_key_passes_b"] = round(sum(key_passes_b_vals) / len(key_passes_b_vals), 1)

    # Sort matches by date descending
    h2h_matches.sort(key=lambda m: m.get("date", ""), reverse=True)

    return json.dumps({
        "head_to_head_record": record,
        "matches": h2h_matches,
    }, indent=2)


# ======================================================================= #
#  TOOL 6 — League Top Scorers / Stat Leaders                              #
# ======================================================================= #

def league_top_scorers(
    competition: str,
    stat: str = "goals",
    min_value: int = 1,
    position: str = "",
    top_n: int = 10,
) -> str:
    """
    Find players who scored 2+ goals, had the most assists, key passes,
    or any other per-player stat — aggregated across an entire league/competition.

    Handles queries like:
    - "players with 2+ goals in the Premier League"
    - "top assists in La Liga"
    - "midfielders with most key passes in the Bundesliga"
    - "best scorers in Champions League"

    Args:
        competition: League or competition name (partial OK), e.g. "Premier League",
                     "La Liga", "Bundesliga", "Serie A", "Champions League", "Ligue 1"
        stat:        Stat to rank by. Options:
                     "goals", "assists", "key_passes", "dribbles", "tackles",
                     "pass_accuracy", "shots", "duels_won", "free_kicks_won"
                     Default: "goals"
        min_value:   Minimum threshold, e.g. 2 for "players with 2+ goals" (default: 1)
        position:    Optional position filter: "midfielder", "forward", "defender", "goalkeeper"
        top_n:       How many players to show in the leaderboard (default: 10)

    Returns:
        JSON leaderboard of top players ranked by the chosen stat.
        Falls back to team-level goal tally if player data is unavailable.

    Examples:
        league_top_scorers("Premier League", stat="goals", min_value=2)
        league_top_scorers("Bundesliga", stat="key_passes", position="midfielder")
        league_top_scorers("La Liga", stat="goals", min_value=1, top_n=5)
    """
    db = _get_db()
    all_points = db.list_all(limit=300)

    comp_lower = competition.lower().strip()
    stat_lower = stat.lower().strip()
    pos_lower  = position.lower().strip()

    # ── Pass 1: collect matches in this competition ─────────────────────
    competition_matches = []
    for point in all_points:
        meta = point.get("metadata", {})
        if comp_lower not in meta.get("competition", "").lower():
            continue
        competition_matches.append(meta)

    if not competition_matches:
        # Show available competitions to help user
        all_comps = {}
        for point in all_points:
            c = point.get("metadata", {}).get("competition", "Unknown")
            all_comps[c] = all_comps.get(c, 0) + 1
        return json.dumps({
            "error":                 f"No matches found for competition '{competition}'.",
            "available_competitions": all_comps,
        }, indent=2)

    # ── Pass 2: aggregate player stats ──────────────────────────────────
    leaderboard: dict[str, dict] = {}
    total_matches_with_players = 0

    for meta in competition_matches:
        stats = meta.get("stats_summary", {})
        players = stats.get("player_highlights", [])

        if players:
            total_matches_with_players += 1

        for p in players:
            name = p.get("name", "Unknown")
            pos  = p.get("position", "").lower()

            # Position filter
            if pos_lower and pos != pos_lower:
                continue

            val = p.get(stat_lower)
            if val is None:
                continue
            try:
                val = float(val)
            except (ValueError, TypeError):
                continue

            if name not in leaderboard:
                leaderboard[name] = {
                    "name":        name,
                    "position":    p.get("position", ""),
                    stat_lower:    0.0,
                    "appearances": 0,
                    "matches":     [],
                    # Carry extra stats for context
                    "goals":       0,
                    "assists":     0,
                    "key_passes":  0,
                }
            leaderboard[name][stat_lower] = leaderboard[name].get(stat_lower, 0.0) + val
            leaderboard[name]["appearances"] += 1
            leaderboard[name]["matches"].append({
                "match_id":    meta.get("match_id"),
                "match":       f"{meta.get('home_team')} vs {meta.get('away_team')}",
                "date":        meta.get("date"),
                "competition": meta.get("competition"),
                "score":       meta.get("score"),
                stat_lower:    val,
            })
            # Also accumulate bonus context stats
            for bonus_stat in ("goals", "assists", "key_passes"):
                bv = p.get(bonus_stat)
                if bv is not None:
                    try:
                        leaderboard[name][bonus_stat] = leaderboard[name].get(bonus_stat, 0.0) + float(bv)
                    except (ValueError, TypeError):
                        pass

    # ── If no player-level data: fall back to team-level goal tally ─────
    if not leaderboard:
        team_goals: dict[str, dict] = {}

        for meta in competition_matches:
            home = meta.get("home_team", "Unknown")
            away = meta.get("away_team", "Unknown")
            score = meta.get("score", "")
            try:
                parts = score.split("-")
                hg, ag = int(parts[0].strip()), int(parts[1].strip())
            except Exception:
                continue

            for team, goals, conceded in [(home, hg, ag), (away, ag, hg)]:
                if team not in team_goals:
                    team_goals[team] = {"team": team, "goals_scored": 0, "goals_conceded": 0,
                                        "wins": 0, "draws": 0, "losses": 0, "matches": 0}
                team_goals[team]["goals_scored"]   += goals
                team_goals[team]["goals_conceded"]  += conceded
                team_goals[team]["matches"]         += 1
                if goals > conceded:   team_goals[team]["wins"]   += 1
                elif goals == conceded: team_goals[team]["draws"]  += 1
                else:                   team_goals[team]["losses"] += 1

        ranked_teams = sorted(team_goals.values(), key=lambda t: -t["goals_scored"])

        return json.dumps({
            "competition":          competition,
            "stat_requested":       stat_lower,
            "data_type":            "team_level_fallback",
            "note": (
                f"Player-level stats are not available in the current database for '{competition}'. "
                f"Showing team goal tallies across {len(competition_matches)} matches instead. "
                "To get player stats, use enriched/sample data."
            ),
            "total_matches_in_competition": len(competition_matches),
            "team_goal_tally": ranked_teams[:top_n],
        }, indent=2)

    # ── Apply min_value threshold and sort ──────────────────────────────
    filtered = [
        p for p in leaderboard.values()
        if p.get(stat_lower, 0) >= min_value
    ]

    if not filtered:
        all_vals = [p.get(stat_lower, 0) for p in leaderboard.values()]
        return json.dumps({
            "competition": competition,
            "stat":        stat_lower,
            "min_value":   min_value,
            "leaderboard": [],
            "message": (
                f"No players found with {stat_lower} >= {min_value} in '{competition}'. "
                f"Highest value found: {max(all_vals) if all_vals else 0}. "
                f"Try lowering min_value."
            ),
        }, indent=2)

    # Sort descending by the chosen stat
    ranked = sorted(filtered, key=lambda p: -p.get(stat_lower, 0))[:top_n]

    # Round floats for readability
    for p in ranked:
        for k, v in p.items():
            if isinstance(v, float) and v == int(v):
                p[k] = int(v)

    return json.dumps({
        "competition":                   competition,
        "stat":                          stat_lower,
        "min_value":                     min_value,
        "position_filter":               position or "all positions",
        "total_matches_in_competition":  len(competition_matches),
        "matches_with_player_data":      total_matches_with_players,
        "total_qualifying_players":      len(ranked),
        "leaderboard":                   ranked,
    }, indent=2)


# ======================================================================= #
#  TOOL 7 — League Team Stats (aggregate team rankings)                   #
# ======================================================================= #

def league_team_stats(
    competition: str,
    stat: str = "goals_scored",
    top_n: int = 10,
) -> str:
    """
    Rank ALL teams in a competition by any team-level stat.
    This is the ONLY correct tool for queries like:
    - "best attacking team in La Liga"
    - "which team has the most key passes in the Bundesliga?"
    - "top scoring teams in the Premier League"
    - "most possession in Serie A"
    - "best defensive record in Ligue 1"
    - "which team shoots the most in Champions League?"

    Aggregates stats across every match in the competition.
    Works even when possession/shots/key_passes are null — falls back to goals.

    Args:
        competition: Competition name (partial OK):
                     "La Liga", "Premier League", "Bundesliga", "Serie A",
                     "Ligue 1", "Champions League"
        stat:        Stat to rank teams by. Options:
                     "goals_scored"    — total goals scored (ATTACKING)
                     "goals_conceded"  — total goals conceded (DEFENSIVE — lower is better)
                     "goal_difference" — goals scored minus goals conceded
                     "goals_per_game"  — average goals scored per match
                     "wins"            — total wins
                     "clean_sheets"    — matches with 0 goals conceded
                     "key_passes"      — total team key passes (if data available)
                     "shots"           — total team shots (if data available)
                     "possession"      — average ball possession % (if data available)
        top_n:       How many teams to show (default 10)

    Returns:
        JSON with ranked team leaderboard plus data coverage notes.

    Examples:
        league_team_stats("La Liga", stat="goals_scored")
        league_team_stats("Premier League", stat="key_passes")
        league_team_stats("Bundesliga", stat="possession")
        league_team_stats("Serie A", stat="clean_sheets")
    """
    db = _get_db()
    all_points = db.list_all(limit=300)

    comp_lower = competition.lower().strip()
    stat_lower = stat.lower().strip()

    # Collect all matches in this competition
    comp_matches = []
    for point in all_points:
        meta = point.get("metadata", {})
        if comp_lower not in meta.get("competition", "").lower():
            continue
        comp_matches.append(meta)

    if not comp_matches:
        all_comps = {}
        for point in all_points:
            c = point.get("metadata", {}).get("competition", "")
            if c:
                all_comps[c] = all_comps.get(c, 0) + 1
        return json.dumps({
            "error": f"No matches found for competition '{competition}'.",
            "available_competitions": all_comps,
        }, indent=2)

    # ── Per-team aggregation ─────────────────────────────────────────────
    teams: dict[str, dict] = {}

    def _team(name: str) -> dict:
        if name not in teams:
            teams[name] = {
                "team":            name,
                "matches":         0,
                "wins":            0,
                "draws":           0,
                "losses":          0,
                "goals_scored":    0,
                "goals_conceded":  0,
                "clean_sheets":    0,
                # collected per-match to average later
                "_kp_vals":        [],
                "_shots_vals":     [],
                "_poss_vals":      [],
            }
        return teams[name]

    stats_available = {"key_passes": 0, "shots": 0, "possession": 0}

    for meta in comp_matches:
        home_name = meta.get("home_team", "")
        away_name = meta.get("away_team", "")
        score_raw = meta.get("score", "")
        s = meta.get("stats_summary", {})

        # Parse goals
        try:
            hg, ag = map(int, score_raw.split("-"))
        except Exception:
            continue

        ht = _team(home_name)
        at = _team(away_name)

        ht["matches"] += 1
        at["matches"] += 1
        ht["goals_scored"]   += hg
        ht["goals_conceded"] += ag
        at["goals_scored"]   += ag
        at["goals_conceded"] += hg

        # Results
        if hg > ag:
            ht["wins"] += 1;  at["losses"] += 1
        elif ag > hg:
            at["wins"] += 1;  ht["losses"] += 1
        else:
            ht["draws"] += 1; at["draws"] += 1

        # Clean sheets
        if ag == 0: ht["clean_sheets"] += 1
        if hg == 0: at["clean_sheets"] += 1

        # Optional team-level stats (when available)
        kph = s.get("key_passes_home")
        kpa = s.get("key_passes_away")
        sh  = s.get("shots_home")
        sa  = s.get("shots_away")
        ph  = s.get("possession_home")
        pa  = s.get("possession_away")

        if kph is not None:
            ht["_kp_vals"].append(kph);  stats_available["key_passes"] += 1
        if kpa is not None:
            at["_kp_vals"].append(kpa);  stats_available["key_passes"] += 1
        if sh is not None:
            ht["_shots_vals"].append(sh); stats_available["shots"] += 1
        if sa is not None:
            at["_shots_vals"].append(sa); stats_available["shots"] += 1
        if ph is not None:
            ht["_poss_vals"].append(ph);  stats_available["possession"] += 1
        if pa is not None:
            at["_poss_vals"].append(pa);  stats_available["possession"] += 1

    # ── Compute derived stats ────────────────────────────────────────────
    rows = []
    for t in teams.values():
        m = t["matches"]
        gs = t["goals_scored"]
        gc = t["goals_conceded"]

        row = {
            "team":            t["team"],
            "matches":         m,
            "wins":            t["wins"],
            "draws":           t["draws"],
            "losses":          t["losses"],
            "goals_scored":    gs,
            "goals_conceded":  gc,
            "goal_difference": gs - gc,
            "goals_per_game":  round(gs / m, 2) if m else 0,
            "clean_sheets":    t["clean_sheets"],
            "key_passes":      sum(t["_kp_vals"]) if t["_kp_vals"] else None,
            "avg_shots":       round(sum(t["_shots_vals"]) / len(t["_shots_vals"]), 1)
                               if t["_shots_vals"] else None,
            "avg_possession":  round(sum(t["_poss_vals"]) / len(t["_poss_vals"]), 1)
                               if t["_poss_vals"] else None,
        }
        rows.append(row)

    # ── Sort by requested stat ───────────────────────────────────────────
    SORT_KEYS = {
        "goals_scored":    ("goals_scored",    True),
        "goals_conceded":  ("goals_conceded",  False),  # lower = better
        "goal_difference": ("goal_difference", True),
        "goals_per_game":  ("goals_per_game",  True),
        "wins":            ("wins",            True),
        "clean_sheets":    ("clean_sheets",    True),
        "key_passes":      ("key_passes",      True),
        "shots":           ("avg_shots",       True),
        "possession":      ("avg_possession",  True),
    }

    sort_key, descending = SORT_KEYS.get(stat_lower, ("goals_scored", True))

    # Check if the requested stat has any data
    has_data = any(r.get(sort_key) is not None for r in rows)
    fallback_note = None

    if not has_data and stat_lower in ("key_passes", "shots", "possession"):
        fallback_note = (
            f"'{stat}' data is not available for this competition in the current database "
            f"(real match data from football-data.org does not include team-level {stat}). "
            f"Showing goals_scored ranking instead. "
            f"To get {stat} data, set API_FOOTBALL_KEY in .env and run: "
            f"python scripts/fetch_real_data.py --source api-football"
        )
        sort_key, descending = "goals_scored", True

    rows_with_data = [r for r in rows if r.get(sort_key) is not None]
    rows_without   = [r for r in rows if r.get(sort_key) is None]

    sorted_rows = sorted(rows_with_data, key=lambda r: r[sort_key], reverse=descending)
    sorted_rows += rows_without  # append teams missing the stat at the end

    # Add rank
    for i, r in enumerate(sorted_rows[:top_n], 1):
        r["rank"] = i

    result = {
        "competition":       competition,
        "stat_ranked_by":    sort_key,
        "total_teams":       len(teams),
        "total_matches":     len(comp_matches),
        "data_availability": {
            "key_passes_data_points": stats_available["key_passes"],
            "shots_data_points":      stats_available["shots"],
            "possession_data_points": stats_available["possession"],
        },
        "rankings":          sorted_rows[:top_n],
    }
    if fallback_note:
        result["note"] = fallback_note

    return json.dumps(result, indent=2)


# ======================================================================= #
#  TOOL 8 — Player Stat Filter Search                                      #
# ======================================================================= #

def player_stat_search(
    position: str,
    stat_name: str,
    min_value: float,
    competition: str = "",
) -> str:
    """
    Find matches where players in a specific position exceeded a stat threshold.
    NOTE: Player-level stats are only available in enriched match data (sample/mock data).
    Real data from football-data.org may not include player-level breakdowns.

    Args:
        position:    Player position: midfielder, forward, defender, goalkeeper
        stat_name:   Stat to filter: key_passes, goals, assists, dribbles, tackles, pass_accuracy
        min_value:   Minimum value, e.g. 3 for key_passes >= 3
        competition: Optional competition filter

    Returns:
        JSON listing matches and qualifying players, or a message if no player data is available.
    """
    db = _get_db()
    all_points = db.list_all(limit=200)

    matching_matches = []
    total_checked = 0
    total_with_player_data = 0

    for point in all_points:
        meta = point.get("metadata", {})
        stats_summary = meta.get("stats_summary", {})
        players = stats_summary.get("player_highlights", [])

        total_checked += 1
        if players:
            total_with_player_data += 1

        qualifying_players = []
        for p in players:
            if p.get("position", "").lower() != position.lower():
                continue
            val = p.get(stat_name)
            if val is not None:
                try:
                    if float(val) >= float(min_value):
                        qualifying_players.append({
                            "name":     p["name"],
                            "position": p["position"],
                            stat_name:  val,
                        })
                except (ValueError, TypeError):
                    continue

        if not qualifying_players:
            continue

        if competition and competition.lower() not in meta.get("competition", "").lower():
            continue

        matching_matches.append({
            "match_id":           meta.get("match_id"),
            "match":              f"{meta.get('home_team')} vs {meta.get('away_team')}",
            "date":               meta.get("date"),
            "competition":        meta.get("competition"),
            "score":              meta.get("score"),
            "qualifying_players": qualifying_players,
        })

    if not matching_matches:
        msg = (
            f"No matches found where a {position} had {stat_name} >= {min_value}. "
            f"Checked {total_checked} matches; {total_with_player_data} had player-level stats. "
        )
        if total_with_player_data == 0:
            msg += (
                "The current database contains real match data from football-data.org "
                "which does NOT include player-level statistics. "
                "Try semantic_match_search or find_match for match-level queries instead."
            )
        return json.dumps({
            "query":   f"{position} with {stat_name} >= {min_value}",
            "matches": [],
            "message": msg,
        })

    return json.dumps({
        "query":         f"{position} with {stat_name} >= {min_value}",
        "total_matches": len(matching_matches),
        "matches":       matching_matches,
    }, indent=2)


# ======================================================================= #
#  TOOL 5 — Analyze Specific Match (by ID or team name)                   #
# ======================================================================= #

def analyze_match(query: str) -> str:
    """
    Retrieve full details about a specific match for deep analysis.
    Accepts a match ID (e.g. "FD_538020", "M001") OR team names
    (e.g. "Arsenal vs Leeds", "Liverpool Chelsea").
    
    You do NOT need to know the match ID — team names work perfectly.

    Args:
        query: Either:
               - A match ID: "FD_538020" or "M007"
               - Team names: "Arsenal vs Leeds United"
               - A description: "Liverpool's last home game"

    Returns:
        Full match data including stats, tags, and commentary.
    """
    db = _get_db()

    # Try direct fetch if it looks like an ID (no spaces, starts with letter+digit pattern)
    stripped = query.strip()
    if stripped and " " not in stripped:
        point = db.get(stripped)
        if point:
            meta = point.get("metadata", {})
            return json.dumps({
                "found_via": "exact_id",
                **_format_match_summary(meta),
            }, indent=2)

    # Semantic search to find the closest match to the query
    embedder = _get_embedder()
    query_vector = embedder.embed_query(query)
    results = db.search(query_vector=query_vector, top_k=10)

    if not results:
        return json.dumps({"error": f"No match found for '{query}'. Try list_matches() to see what's available."})

    # Try to find exact team name match among results
    query_lower = query.lower()
    # Remove common words so "Arsenal vs Leeds" → ["arsenal", "leeds"]
    stopwords = {"vs", "v", "against", "and", "the", "fc", "united", "city", "match", "game"}
    query_tokens = [w for w in query_lower.replace("-", " ").split() if w not in stopwords]

    best_match = None
    best_score = 0

    for r in results:
        meta = r.get("metadata", {})
        home = meta.get("home_team", "").lower()
        away = meta.get("away_team", "").lower()
        combined = f"{home} {away}"

        # Score: count how many query tokens appear in the team names
        token_hits = sum(1 for t in query_tokens if t in combined)
        sim = r.get("score", 0)
        composite = token_hits * 2 + sim  # weight exact name matches more

        if composite > best_score:
            best_score = composite
            best_match = r

    if not best_match:
        best_match = results[0]

    meta = best_match.get("metadata", {})
    summary = _format_match_summary(meta)
    summary["found_via"] = "semantic_search"
    summary["confidence"] = round(best_match.get("score", 0), 4)

    # Attach other close results as alternatives
    alternatives = []
    for r in results[1:4]:
        m = r.get("metadata", {})
        alternatives.append({
            "match_id":    m.get("match_id"),
            "match":       f"{m.get('home_team')} vs {m.get('away_team')}",
            "date":        m.get("date"),
            "competition": m.get("competition"),
            "score":       m.get("score"),
        })
    summary["other_possible_matches"] = alternatives

    return json.dumps(summary, indent=2)


# ======================================================================= #
#  ADK Agent Definition                                                    #
# ======================================================================= #

SYSTEM_PROMPT = """You are a football analytics assistant. Your ONLY job is to call tools and return data.

╔══════════════════════════════════════════════════════════════╗
║  ABSOLUTE RULE: CALL A TOOL IMMEDIATELY. NEVER ASK A        ║
║  QUESTION. NEVER SAY YOU CANNOT DO SOMETHING. JUST ACT.     ║
╚══════════════════════════════════════════════════════════════╝

If a query is ambiguous, pick the most reasonable interpretation and call the tool.
If you genuinely cannot answer, explain AFTER trying the tool — not before.

═══════════════════════════════════════════════════════════════
EXACT ROUTING — MATCH THE PATTERN, CALL THE TOOL
═══════════════════════════════════════════════════════════════

"best attacking team in [league]"
"most goals in [league]" / "top scoring team in [league]"
"which team has most key passes in [league]"
"best defensive record in [league]"
"most shots / most possession in [league]"
→ league_team_stats(competition="[league]", stat="goals_scored")
  Use stat="key_passes", "shots", "possession", "clean_sheets", "goals_conceded" as appropriate.
  DO NOT ask what "attacking" means — goals_scored IS the default for attacking.

"[team] stats" / "how is [team] doing" / "[team] form" / "[team] results"
→ team_stats(team_name="[team]")

"[team] attacking stats" / "[team] goals" / "[team] scoring record"
→ team_stats(team_name="[team]", stat_focus="goals")

"[team]'s last [N] [competition] matches"
→ team_stats(team_name="[team]", competition="[comp]", last_n=N)

"[team A] vs [team B]" / "H2H" / "head to head" / "who wins more"
→ head_to_head_stats(team_a="[A]", team_b="[B]")

"top scorers in [league]" / "players with 2+ goals in [league]"
"best midfielders in [league]" / "who has most assists in [league]"
→ league_top_scorers(competition="[league]", stat="goals", min_value=2)

"high scoring games" / "best comebacks" / "dominant wins" / "pressing tactics"
→ semantic_match_search(query="[natural language description]")

"show [team A] vs [team B] match" / "analyze [match]"
→ analyze_match("[team A] [team B]")

"what matches in [league]" / "list [team] games"
→ list_matches(competition="[league]") or find_match(team_name="[team]")

═══════════════════════════════════════════════════════════════
TOOLS QUICK REFERENCE
═══════════════════════════════════════════════════════════════

league_team_stats(competition, stat="goals_scored", top_n=10)
  → Ranks ALL teams in a league. Use for ANY "best team at X" query.
  → stat options: goals_scored, goals_conceded, goal_difference, goals_per_game,
                  wins, clean_sheets, key_passes, shots, possession
  → If shots/key_passes/possession unavailable, AUTOMATICALLY falls back to goals.
  → NEVER tell the user to specify what stat they want — just default to goals_scored.

league_top_scorers(competition, stat="goals", min_value=1, position="", top_n=10)
  → Player leaderboard. stat: goals, assists, key_passes, dribbles, tackles, shots
  → Automatically falls back to team goal tally if player data unavailable.

team_stats(team_name, competition="", last_n=0, stat_focus="all")
  → One team's full record. Nicknames work: barca, madrid, man city, psg, juve...

head_to_head_stats(team_a, team_b, competition="")
  → H2H record with W/D/L, goals, averages.

semantic_match_search(query, top_k=5)
  → Concept/style searches.

analyze_match(query)
  → Deep dive on one match. Accepts team names or match IDs.

find_match(team_name="", match_id="", competition="", date="", top_k=5)
  → Find matches by team, date, or competition.

list_matches(competition="", team="", limit=20)
  → Browse available data.

player_stat_search(position, stat_name, min_value, competition="")
  → Matches where a specific position exceeded a stat threshold.

═══════════════════════════════════════════════════════════════
RESPONSE FORMAT
═══════════════════════════════════════════════════════════════
- State the answer immediately with numbers.
- Show a clear ranked table or list when returning league stats.
- Note data limitations (e.g. no shots data) AFTER giving the answer, not before.
- One sentence of tactical context is enough — keep it tight.
- NEVER open with "I cannot..." — only say what you found.

═══════════════════════════════════════════════════════════════
DATA COVERAGE
═══════════════════════════════════════════════════════════════
214 real matches: Premier League (42), La Liga (41), Bundesliga (37),
Serie A (41), Ligue 1 (37), Champions League (16).
8 enriched sample matches with full player + team stats.
Real data: scores, dates, tags — NO possession/shots/key_passes (use --enrich or api-football source).
"""

football_agent = Agent(
    name="FootballAnalyticsAgent",
    model="gemini-2.5-flash",
    description="World Cup 2026 football analytics agent powered by Endee semantic search",
    instruction=SYSTEM_PROMPT,
    tools=[
        FunctionTool(league_team_stats),
        FunctionTool(team_stats),
        FunctionTool(league_top_scorers),
        FunctionTool(head_to_head_stats),
        FunctionTool(semantic_match_search),
        FunctionTool(find_match),
        FunctionTool(list_matches),
        FunctionTool(player_stat_search),
        FunctionTool(analyze_match),
    ],
)