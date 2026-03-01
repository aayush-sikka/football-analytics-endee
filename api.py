"""
api.py
FastAPI REST API for the Football Analytics Search system.
Exposes endpoints for ingestion, semantic search, and agent queries.

Run with: uvicorn api:app --reload --port 8000
"""

import sys
import json
import asyncio
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from embeddings.embedder import MatchEmbedder, load_matches
from embeddings.endee_client import EndeeClient
from agents.football_agent import (
    semantic_match_search,
    player_stat_search,
    analyze_match,
)

app = FastAPI(
    title="Smart Football Analytics API",
    description="Semantic football match search powered by Endee + Google ADK",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singletons
_embedder: MatchEmbedder | None = None
_db: EndeeClient | None = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = MatchEmbedder()
    return _embedder


def get_db():
    global _db
    if _db is None:
        _db = EndeeClient()
    return _db


# ------------------------------------------------------------------ #
#  Request / Response models                                           #
# ------------------------------------------------------------------ #

class SemanticSearchRequest(BaseModel):
    query: str
    top_k: int = 5


class StatFilterRequest(BaseModel):
    position: str              # midfielder | forward | defender
    stat_name: str             # key_passes | goals | assists | dribbles
    min_value: float
    competition: Optional[str] = ""


class AgentQueryRequest(BaseModel):
    question: str


# ------------------------------------------------------------------ #
#  Endpoints                                                           #
# ------------------------------------------------------------------ #

@app.get("/")
def root():
    return {
        "service": "Smart Football Analytics Search",
        "version": "1.0.0",
        "powered_by": ["Google ADK", "Endee Vector DB", "Gemini"],
        "endpoints": ["/search", "/filter", "/match/{match_id}", "/ingest", "/health"],
    }


@app.get("/health")
def health():
    try:
        db = get_db()
        info = db.collection_info()
        return {"status": "healthy", "endee": info}
    except Exception as e:
        return {"status": "degraded", "error": str(e)}


@app.post("/search")
def semantic_search(req: SemanticSearchRequest):
    """Semantic similarity search — find matches by natural language query."""
    result = semantic_match_search(query=req.query, top_k=req.top_k)
    return json.loads(result)


@app.post("/filter")
def stat_filter(req: StatFilterRequest):
    """Filter matches by player position + stat threshold."""
    result = player_stat_search(
        position=req.position,
        stat_name=req.stat_name,
        min_value=req.min_value,
        competition=req.competition or "",
    )
    return json.loads(result)


@app.get("/match/{match_id}")
def get_match(match_id: str):
    """Get full details of a specific match."""
    result = analyze_match(match_id=match_id)
    data = json.loads(result)
    if "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return data


@app.get("/matches")
def list_matches(limit: int = 50):
    """List all indexed matches."""
    db = get_db()
    points = db.list_all(limit=limit)
    matches = []
    for p in points:
        meta = p.get("metadata", {})
        matches.append({
            "match_id": meta.get("match_id"),
            "match": f"{meta.get('home_team')} vs {meta.get('away_team')}",
            "date": meta.get("date"),
            "competition": meta.get("competition"),
            "score": meta.get("score"),
        })
    return {"total": len(matches), "matches": matches}


@app.post("/ingest")
async def ingest_matches(file: UploadFile = File(...)):
    """
    Ingest new match data from an uploaded JSON file.
    The JSON should be an array of match objects matching the sample_data schema.
    """
    content = await file.read()
    try:
        matches = json.loads(content)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON file")

    embedder = get_embedder()
    db = get_db()

    documents = []
    for match in matches:
        doc_id, vector, text = embedder.embed_match(match)
        metadata = {
            "match_id": match["match_id"],
            "home_team": match["home_team"],
            "away_team": match["away_team"],
            "date": match["date"],
            "competition": match["competition"],
            "score": match["score"],
            "venue": match.get("venue", ""),
            "tags": match.get("tags", []),
            "commentary": match.get("commentary", "")[:500],
            "stats_summary": {
                "possession_home": match["stats"]["possession"].get("home"),
                "possession_away": match["stats"]["possession"].get("away"),
                "key_passes_home": match["stats"]["key_passes"].get("home"),
                "key_passes_away": match["stats"]["key_passes"].get("away"),
                "player_highlights": match["stats"].get("player_highlights", []),
            },
            "embedded_text": text,
        }
        documents.append({"id": doc_id, "vector": vector, "metadata": metadata})

    db.upsert_batch(documents)
    return {"status": "success", "indexed": len(documents)}
