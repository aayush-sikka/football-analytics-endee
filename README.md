# ⚽ Smart Football Analytics Search

> **World Cup 2026 Edition** — Semantic match intelligence for clubs, analysts, and national teams.
> Powered by **Google ADK (Gemini)** + **Endee Vector Database**.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Google ADK](https://img.shields.io/badge/Google-ADK-orange.svg)](https://google.github.io/adk-docs/)
[![Endee](https://img.shields.io/badge/VectorDB-Endee-green.svg)](https://github.com/endee-io/endee)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Problem Statement

As the **2026 FIFA World Cup** approaches, clubs and national teams are flooded with match data — stats sheets, commentary, scouting reports — but lack a way to **query that knowledge naturally**.

Traditional databases answer questions like:
> "Show me matches from 2024 in La Liga"

But coaches and analysts need to ask:
> "Find matches similar to El Clasico 2017 — high-tempo tactical battles with creative midfielders"
> "Show all matches where a midfielder had more than 3 key passes"
> "Which games had dominant high-press tactics like Bayern Munich?"

**Smart Football Analytics Search** solves this by converting match data into semantic vector embeddings, storing them in **Endee**, and letting analysts ask natural-language questions through a **Google ADK-powered AI agent**.

---

## 🏗️ System Design

```
┌─────────────────────────────────────────────────────────────────┐
│                    User / Analyst                                │
│          "Show matches where midfielder had >3 key passes"      │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Google ADK Agent (Gemini)                      │
│                                                                  │
│   ┌──────────────────┐  ┌────────────────┐  ┌───────────────┐  │
│   │ semantic_match_  │  │ player_stat_   │  │ analyze_match │  │
│   │ search()         │  │ search()       │  │ ()            │  │
│   └────────┬─────────┘  └───────┬────────┘  └───────┬───────┘  │
└────────────┼────────────────────┼───────────────────┼───────────┘
             │                    │                   │
             ▼                    ▼                   ▼
┌─────────────────────────────────────────────────────────────────┐
│              Endee Vector Database                               │
│                                                                  │
│   Vector Similarity Search  │  Metadata Filtering               │
│   (cosine distance)         │  (position, stat, competition)     │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│              Embedding Pipeline (SentenceTransformers)           │
│                                                                  │
│   Match Data JSON → Rich Text Document → 384-d Vector           │
│   (commentary + stats + player data + tags)                     │
└─────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│              Match Data Sources                                  │
│   • Match commentary    • Player stats    • Competition data     │
│   • Team formations     • Tactical tags   • Historical records  │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow

1. **Ingest** — Match JSON (stats + commentary) is loaded and converted to rich text documents
2. **Embed** — Each document is encoded into a 384-dimensional vector using `sentence-transformers`
3. **Store** — Vectors + metadata are upserted into **Endee** vector collections
4. **Query** — Natural language questions are embedded and compared against stored vectors via cosine similarity
5. **Respond** — The **Google ADK agent** (Gemini) receives search results and generates insightful analysis

---

## 🔧 How Endee Is Used

[Endee](https://github.com/endee-io/endee) is the **core vector database** powering all semantic search in this project.

### Why Endee?

| Feature | How It's Used |
|---|---|
| **Vector Collections** | One collection per sport/competition (`football_matches`) |
| **Cosine Similarity** | Finds semantically similar matches — "find games like El Clasico" |
| **Metadata Storage** | Stores full match stats alongside each vector for hybrid retrieval |
| **Batch Upsert** | Efficient bulk indexing of entire match datasets |
| **Point Retrieval** | Fetch specific matches by ID for detailed analysis |

### Endee Integration Points

```python
# 1. Create collection with embedding dimension
db.create_collection(dimension=384)

# 2. Store match embeddings
db.upsert_batch([{
    "id": "M001",
    "vector": [0.12, 0.87, ...],  # 384-d embedding
    "metadata": {"home_team": "Barcelona", "score": "3-2", ...}
}])

# 3. Semantic search — find similar matches
results = db.search(
    query_vector=embed("matches with dominant midfield pressing"),
    top_k=5
)

# 4. Fetch specific match by ID
match = db.get("M001")
```

The `EndeeClient` (`embeddings/endee_client.py`) wraps all Endee HTTP API calls with a clean Python interface.

---

## 🤖 Google ADK Agent

The **Google ADK** (Agent Development Kit) powers the conversational AI layer.

The agent (`agents/football_agent.py`) is built with Gemini and has **3 tools**:

| Tool | Description | Example Query |
|---|---|---|
| `semantic_match_search` | Find matches by natural language | "Games like Barcelona vs Real Madrid" |
| `player_stat_search` | Filter by position + stat threshold | "Midfielder with >3 key passes" |
| `analyze_match` | Deep dive into a specific match | "Analyze match M007" |

The agent decides which tool(s) to call based on the user's question, interprets the Endee results, and generates actionable football insights.

---

## 📁 Project Structure

```
football-analytics/
├── agents/
│   └── football_agent.py      # Google ADK agent + tool definitions
├── embeddings/
│   ├── embedder.py             # Match → text → vector pipeline
│   └── endee_client.py         # Endee HTTP API wrapper
├── scripts/
│   └── ingest.py               # CLI ingestion script
├── sample_data/
│   └── matches.json            # 8 sample matches across top competitions
├── main.py                     # Interactive CLI chat interface
├── api.py                      # FastAPI REST API
├── docker-compose.yml          # Endee + API orchestration
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## 🚀 Setup & Execution

### Prerequisites

- Python 3.11+
- Docker & Docker Compose (for Endee)
- Google API Key ([get one here](https://aistudio.google.com/))

### Step 1 — Fork & Clone

> ⭐ **Star the Endee repo** first: https://github.com/endee-io/endee
> 
> **Fork it** to your GitHub account, then:

```bash
# Clone YOUR fork of Endee (as the base)
git clone https://github.com/YOUR_USERNAME/endee.git

# Clone this project
git clone https://github.com/YOUR_USERNAME/smart-football-analytics.git
cd smart-football-analytics
```

### Step 2 — Environment Setup

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY
```

### Step 3 — Start Endee Vector Database

```bash
# Start Endee using Docker Compose
docker-compose up endee -d

# Verify Endee is running
curl http://localhost:8080/health
```

> **Without Docker?** Follow [Endee's local setup guide](https://github.com/endee-io/endee#installation)

### Step 4 — Ingest Match Data

```bash
# Index all sample matches into Endee
python scripts/ingest.py

# Or reset and re-index
python scripts/ingest.py --reset

# Use custom data file
python scripts/ingest.py --data path/to/your/matches.json
```

Expected output:
```
⚽ Football Analytics - Endee Ingestion Pipeline
✓ Loaded 8 matches
✓ Endee collection ready
Embedding matches... ████████████████████ 100%
✓ Successfully indexed 8 matches into Endee!
```

### Step 5 — Run the Agent

#### Interactive Chat Mode
```bash
python main.py
```

```
⚽ Smart Football Analytics Search
Powered by Google ADK + Endee Vector Database

You: Show matches where a midfielder had more than 3 key passes
Searching Endee vector database...
🤖 Based on the semantic search results, here are matches where midfielders 
   excelled with key passes: ...
```

#### Single Query Mode
```bash
python main.py -q "Find games similar to Barcelona vs Real Madrid 2017"
python main.py -q "Which teams used high-press tactics most effectively?"
```

#### Demo Mode (preset queries)
```bash
python main.py --demo
```

#### REST API Mode
```bash
uvicorn api:app --reload --port 8000
```

Then open http://localhost:8000/docs for the Swagger UI.

**Example API calls:**

```bash
# Semantic search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "high press dominant midfield games", "top_k": 5}'

# Stat filter search
curl -X POST http://localhost:8000/filter \
  -H "Content-Type: application/json" \
  -d '{"position": "midfielder", "stat_name": "key_passes", "min_value": 4}'

# Get specific match
curl http://localhost:8000/match/M001

# List all indexed matches
curl http://localhost:8000/matches
```

---

## 💡 Example Queries

| Query | What Endee Does |
|---|---|
| "Show matches where a midfielder had >3 key passes" | Metadata filter on player stats |
| "Find games similar to Barcelona vs Real Madrid 2017" | Vector similarity search |
| "Matches with dominant high-press tactics" | Semantic embedding match |
| "Who are the best creative midfielders?" | Aggregation across all match embeddings |
| "World Cup qualifier games with star performances" | Tag + semantic hybrid filter |
| "Analyze match M007" | Direct point retrieval by ID |

---

## 📊 Sample Data

The project ships with 8 real-world-inspired matches:

| ID | Match | Competition |
|---|---|---|
| M001 | Barcelona vs Real Madrid | UCL |
| M002 | Manchester City vs Arsenal | Premier League |
| M003 | Brazil vs Argentina | WC Qualifier |
| M004 | Bayern Munich vs Borussia Dortmund | Bundesliga |
| M005 | Inter Milan vs AC Milan | Serie A |
| M006 | Atletico Madrid vs Sevilla | La Liga |
| M007 | Liverpool vs Chelsea | Premier League |
| M008 | France vs Germany | WC Qualifier |

### Adding Your Own Data

Create a JSON file matching this schema:

```json
[
  {
    "match_id": "M009",
    "date": "2024-06-01",
    "competition": "Premier League",
    "home_team": "Team A",
    "away_team": "Team B",
    "score": "2-1",
    "venue": "Stadium Name",
    "commentary": "Match description and key moments...",
    "stats": {
      "possession": {"home": 55, "away": 45},
      "shots": {"home": 14, "away": 8},
      "key_passes": {"home": 12, "away": 7},
      "player_highlights": [
        {
          "name": "Player Name",
          "position": "midfielder",
          "key_passes": 5,
          "goals": 1
        }
      ]
    },
    "tags": ["tag1", "tag2"]
  }
]
```

Then ingest: `python scripts/ingest.py --data your_matches.json`

---

## 🏆 World Cup 2026 Use Cases

This system is designed to help with real World Cup preparation:

- **Scouting** — Find opponents who played similar tactical setups
- **Opposition Analysis** — "Which teams play like Brazil in qualifiers?"
- **Player Assessment** — Identify midfielders with consistent key pass rates
- **Tactical Patterns** — Cluster matches by playing style using vector similarity
- **Historical Reference** — "Find matches similar to the 2018 France vs Croatia final"

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Vector Database | [Endee](https://github.com/endee-io/endee) |
| AI Agent Framework | [Google ADK](https://google.github.io/adk-docs/) |
| LLM | Gemini 2.0 Flash |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |
| API Framework | FastAPI |
| Containerisation | Docker Compose |

---

## 📄 License

MIT License — see [LICENSE](LICENSE)

---

<p align="center">
  Built with ⚽ for the <strong>2026 FIFA World Cup</strong><br>
  Powered by <a href="https://github.com/endee-io/endee">Endee</a> + <a href="https://google.github.io/adk-docs/">Google ADK</a>
</p>
