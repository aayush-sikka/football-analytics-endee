"""
embedder.py
Converts football match data into dense vector embeddings for storage in Endee.
Uses sentence-transformers for local embedding generation.
"""

import json
import os
from pathlib import Path
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


class MatchEmbedder:
    """
    Turns raw match data (stats + commentary) into a rich text document
    and encodes it as a vector embedding.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        print(f"[Embedder] Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"[Embedder] Embedding dimension: {self.dimension}")

    # ------------------------------------------------------------------ #
    #  Text serialisation                                                  #
    # ------------------------------------------------------------------ #

    def match_to_text(self, match: dict) -> str:
        """
        Serialise a match dict into a rich natural-language document.
        The richer the text, the better the semantic search quality.
        """
        stats = match.get("stats", {})
        players = stats.get("player_highlights", [])

        # Build player narrative
        player_lines = []
        for p in players:
            parts = [f"{p['name']} ({p['position']})"]
            if "key_passes" in p:
                parts.append(f"{p['key_passes']} key passes")
            if "goals" in p:
                parts.append(f"{p['goals']} goals")
            if "assists" in p:
                parts.append(f"{p['assists']} assists")
            if "dribbles" in p:
                parts.append(f"{p['dribbles']} dribbles")
            if "tackles" in p:
                parts.append(f"{p['tackles']} tackles")
            if "pass_accuracy" in p:
                parts.append(f"{p['pass_accuracy']}% pass accuracy")
            player_lines.append(", ".join(parts))

        tags = " ".join(match.get("tags", []))
        possession = stats.get("possession", {})
        shots = stats.get("shots", {})

        doc = f"""
Match: {match['home_team']} vs {match['away_team']}
Date: {match['date']}
Competition: {match['competition']}
Score: {match['score']}
Venue: {match.get('venue', 'Unknown')}

Match Commentary:
{match.get('commentary', '')}

Key Statistics:
Possession: {match['home_team']} {possession.get('home', '?')}% - {match['away_team']} {possession.get('away', '?')}%
Shots: {match['home_team']} {shots.get('home', '?')} - {match['away_team']} {shots.get('away', '?')}
Total Key Passes: {match['home_team']} {stats.get('key_passes', {}).get('home', '?')} - {match['away_team']} {stats.get('key_passes', {}).get('away', '?')}

Player Performances:
{chr(10).join('- ' + line for line in player_lines)}

Tags: {tags}
        """.strip()

        return doc

    # ------------------------------------------------------------------ #
    #  Embedding                                                           #
    # ------------------------------------------------------------------ #

    def embed_text(self, text: str) -> list[float]:
        """Encode a text string into a vector."""
        vector = self.model.encode(text, normalize_embeddings=True)
        return vector.tolist()

    def embed_match(self, match: dict) -> tuple[str, list[float], str]:
        """
        Full pipeline: match dict → (doc_id, vector, text)
        Returns the document ID, embedding vector, and serialised text.
        """
        text = self.match_to_text(match)
        vector = self.embed_text(text)
        return match["match_id"], vector, text

    def embed_query(self, query: str) -> list[float]:
        """Embed a natural-language search query."""
        return self.embed_text(query)


def load_matches(filepath: str | Path) -> list[dict]:
    """Load match data from a JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)
