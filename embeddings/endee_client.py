"""
endee_client.py
Wrapper around the official Endee Python SDK for football match storage and retrieval.

Uses:  pip install endee
Docs:  https://docs.endee.io/python-sdk/usage
Repo:  https://github.com/endee-io/endee
"""

import os
from dotenv import load_dotenv
from endee import Endee

load_dotenv()

ENDEE_API_URL    = os.getenv("ENDEE_API_URL", "http://localhost:8080")
INDEX_NAME       = os.getenv("ENDEE_COLLECTION_NAME", "football_matches")
ENDEE_AUTH_TOKEN = os.getenv("ENDEE_AUTH_TOKEN", "")   # leave blank for no-auth dev mode


class EndeeClient:
    """
    Client for interacting with Endee vector database via the official Python SDK.

    Endee stores embeddings as vectors and allows cosine similarity search,
    making it ideal for semantic football match retrieval.
    """

    def __init__(
        self,
        api_url: str = ENDEE_API_URL,
        index_name: str = INDEX_NAME,
        auth_token: str = ENDEE_AUTH_TOKEN,
    ):
        self.index_name = index_name
        # Initialise the official Endee client
        self._client = Endee(auth_token)
        self._client.set_base_url(f"{api_url.rstrip('/')}/api/v1")
        self._index = None   # lazy-loaded

    # ------------------------------------------------------------------ #
    #  Index management                                                    #
    # ------------------------------------------------------------------ #

    def create_index(self, dimension: int = 384) -> dict:
        """Create (or silently skip if already exists) the football index."""
        try:
            self._client.create_index(
                name=self.index_name,
                dimension=dimension,
                space_type="cosine",
                precision="float32",
            )
            print(f"[Endee] Index '{self.index_name}' created (dim={dimension})")
        except Exception as e:
            if "already exists" in str(e).lower() or "409" in str(e):
                print(f"[Endee] Index '{self.index_name}' already exists — skipping create")
            else:
                raise
        self._index = None   # reset lazy cache
        return {"status": "ok", "index": self.index_name}

    def delete_index(self) -> dict:
        """Drop the index (useful for full re-indexing)."""
        try:
            self._client.delete_index(self.index_name)
            print(f"[Endee] Index '{self.index_name}' deleted")
            self._index = None
            return {"status": "deleted"}
        except Exception as e:
            print(f"[Endee] Delete warning: {e}")
            return {"status": "not_found"}

    def _get_index(self):
        """Lazy-load the Endee Index object."""
        if self._index is None:
            self._index = self._client.get_index(self.index_name)
        return self._index

    # ------------------------------------------------------------------ #
    #  Upsert / index                                                      #
    # ------------------------------------------------------------------ #

    def upsert(self, doc_id: str, vector: list[float], metadata: dict) -> dict:
        """
        Insert or update a single match document in Endee.

        Parameters
        ----------
        doc_id   : Unique identifier (e.g. "M001" or "AF_1234567")
        vector   : Dense embedding of the match text
        metadata : Arbitrary JSON payload stored alongside the vector
        """
        idx = self._get_index()
        idx.upsert([{"id": doc_id, "vector": vector, "meta": metadata}])
        return {"status": "ok", "id": doc_id}

    def upsert_batch(self, documents: list[dict]) -> dict:
        """
        Batch upsert multiple match documents.

        Each document must have: id, vector, metadata
        Internally converts 'metadata' key → 'meta' for Endee SDK.
        """
        idx = self._get_index()
        sdk_docs = [
            {
                "id":     doc["id"],
                "vector": doc["vector"],
                "meta":   doc.get("metadata", doc.get("meta", {})),
            }
            for doc in documents
        ]
        idx.upsert(sdk_docs)
        return {"status": "ok", "count": len(sdk_docs)}

    # ------------------------------------------------------------------ #
    #  Search                                                              #
    # ------------------------------------------------------------------ #

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filters: dict | None = None,
    ) -> list[dict]:
        """
        Semantic similarity search against stored match embeddings.

        Parameters
        ----------
        query_vector : Embedding of the natural-language question
        top_k        : Number of results to return
        filters      : Optional metadata filters (not yet used — handled in Python layer)

        Returns
        -------
        List of {id, score, metadata} dicts ranked by cosine similarity
        """
        idx = self._get_index()
        raw = idx.query(vector=query_vector, top_k=top_k)

        results = []
        for item in raw:
            if isinstance(item, dict):
                results.append({
                    "id":       item.get("id", ""),
                    "score":    item.get("similarity", item.get("score", 0)),
                    "metadata": item.get("meta", item.get("metadata", {})) or {},
                })
            else:
                results.append({
                    "id":       item.id,
                    "score":    item.similarity,
                    "metadata": item.meta or {},
                })
        return results

    # ------------------------------------------------------------------ #
    #  Fetch by ID                                                         #
    # ------------------------------------------------------------------ #

    def get(self, doc_id: str) -> dict | None:
        """Fetch a specific match by its ID."""
        try:
            idx = self._get_index()
            item = idx.fetch(doc_id)
            if item is None:
                return None
            if isinstance(item, dict):
                return {"id": item.get("id",""), "metadata": item.get("meta", item.get("metadata",{})) or {}}
            return {
                "id":       item.id,
                "metadata": item.meta or {},
            }
        except Exception:
            return None

    def list_all(self, limit: int = 100) -> list[dict]:
        """
        List all indexed matches.
        Uses a broad zero-vector query as a workaround since Endee
        doesn't have a dedicated list endpoint in the Python SDK.
        """
        try:
            idx = self._get_index()
            # Query with a zero vector to get all items ranked by proximity
            dim = 384
            zero_vec = [0.0] * dim
            raw = idx.query(vector=zero_vec, top_k=limit)
            result = []
            for item in raw:
                if isinstance(item, dict):
                    result.append({"id": item.get("id",""), "metadata": item.get("meta", item.get("metadata",{})) or {}})
                else:
                    result.append({"id": item.id, "metadata": item.meta or {}})
            return result
        except Exception as e:
            print(f"[Endee] list_all warning: {e}")
            return []

    def collection_info(self) -> dict:
        """Get basic info about the index (for health checks)."""
        try:
            idx = self._get_index()
            return {"index": self.index_name, "status": "ok"}
        except Exception as e:
            return {"index": self.index_name, "status": "error", "detail": str(e)}

    # ------------------------------------------------------------------ #
    #  Context manager                                                     #
    # ------------------------------------------------------------------ #

    def close(self):
        pass  # SDK manages connections internally

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()