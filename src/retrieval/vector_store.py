"""Vector store implementation using Qdrant."""
from typing import Optional
from dataclasses import dataclass
import numpy as np
from loguru import logger

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models
    from qdrant_client.http.models import Distance, VectorParams, PointStruct
    HAS_QDRANT = True
except ImportError:
    HAS_QDRANT = False
    logger.warning("qdrant-client not installed")

from src.embeddings.embedder import EmbeddingResult


@dataclass
class VectorStoreConfig:
    """Configuration for vector store."""

    host: str = "localhost"
    port: int = 6333
    collection_name: str = "iraqi_laws"
    embedding_dimension: int = 1024
    distance_metric: str = "cosine"  # cosine, euclid, dot


class VectorStore:
    """Vector store using Qdrant for document embeddings."""

    def __init__(self, config: Optional[VectorStoreConfig] = None):
        """Initialize vector store connection.

        Args:
            config: Vector store configuration
        """
        if not HAS_QDRANT:
            raise ImportError(
                "qdrant-client is required. Install with: pip install qdrant-client"
            )

        self.config = config or VectorStoreConfig()

        logger.info(
            f"Connecting to Qdrant at {self.config.host}:{self.config.port}"
        )

        self.client = QdrantClient(
            host=self.config.host,
            port=self.config.port,
        )

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Ensure the collection exists, create if not."""
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.config.collection_name not in collection_names:
            logger.info(f"Creating collection: {self.config.collection_name}")

            distance = {
                "cosine": Distance.COSINE,
                "euclid": Distance.EUCLID,
                "dot": Distance.DOT,
            }.get(self.config.distance_metric, Distance.COSINE)

            self.client.create_collection(
                collection_name=self.config.collection_name,
                vectors_config=VectorParams(
                    size=self.config.embedding_dimension,
                    distance=distance,
                ),
            )

            # Create payload indexes for filtering
            self.client.create_payload_index(
                collection_name=self.config.collection_name,
                field_name="document_type",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            self.client.create_payload_index(
                collection_name=self.config.collection_name,
                field_name="document_number",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            self.client.create_payload_index(
                collection_name=self.config.collection_name,
                field_name="article_number",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

            logger.info(f"Collection {self.config.collection_name} created")
        else:
            logger.info(f"Collection {self.config.collection_name} already exists")

    def add_embeddings(
        self,
        embeddings: list[EmbeddingResult],
        batch_size: int = 100,
    ) -> int:
        """Add embeddings to the vector store.

        Args:
            embeddings: List of EmbeddingResult objects
            batch_size: Batch size for upsert operations

        Returns:
            Number of embeddings added
        """
        logger.info(f"Adding {len(embeddings)} embeddings to vector store")

        points = []
        for i, emb in enumerate(embeddings):
            point = PointStruct(
                id=hash(emb.chunk_id) % (2**63),  # Convert UUID to int
                vector=emb.embedding.tolist(),
                payload={
                    "chunk_id": emb.chunk_id,
                    "text": emb.text,
                    **emb.metadata,
                },
            )
            points.append(point)

            # Batch upsert
            if len(points) >= batch_size:
                self.client.upsert(
                    collection_name=self.config.collection_name,
                    points=points,
                )
                points = []

        # Upsert remaining
        if points:
            self.client.upsert(
                collection_name=self.config.collection_name,
                points=points,
            )

        logger.info(f"Added {len(embeddings)} embeddings")
        return len(embeddings)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        score_threshold: Optional[float] = None,
        filters: Optional[dict] = None,
    ) -> list[dict]:
        """Search for similar documents.

        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            score_threshold: Minimum similarity score
            filters: Payload filters (e.g., {"document_type": "law"})

        Returns:
            List of search results with scores and payloads
        """
        # Build filter if provided
        query_filter = None
        if filters:
            conditions = []
            for key, value in filters.items():
                if value is not None:
                    conditions.append(
                        models.FieldCondition(
                            key=key,
                            match=models.MatchValue(value=value),
                        )
                    )
            if conditions:
                query_filter = models.Filter(must=conditions)

        results = self.client.search(
            collection_name=self.config.collection_name,
            query_vector=query_vector.tolist(),
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=query_filter,
        )

        return [
            {
                "id": hit.id,
                "score": hit.score,
                **hit.payload,
            }
            for hit in results
        ]

    def delete_collection(self) -> None:
        """Delete the collection."""
        logger.warning(f"Deleting collection: {self.config.collection_name}")
        self.client.delete_collection(collection_name=self.config.collection_name)

    def get_collection_info(self) -> dict:
        """Get information about the collection.

        Returns:
            Collection info dictionary
        """
        info = self.client.get_collection(self.config.collection_name)
        return {
            "name": info.config.params.vectors.size,
            "points_count": info.points_count,
            "indexed_vectors_count": info.indexed_vectors_count,
            "status": info.status,
        }

    def count(self) -> int:
        """Get the number of vectors in the collection.

        Returns:
            Number of vectors
        """
        info = self.client.get_collection(self.config.collection_name)
        return info.points_count


class InMemoryVectorStore:
    """In-memory vector store for development/testing."""

    def __init__(self, embedding_dimension: int = 1024):
        """Initialize in-memory store.

        Args:
            embedding_dimension: Dimension of embedding vectors
        """
        self.embedding_dimension = embedding_dimension
        self.embeddings: list[np.ndarray] = []
        self.payloads: list[dict] = []

    def add_embeddings(self, embeddings: list[EmbeddingResult]) -> int:
        """Add embeddings to the store.

        Args:
            embeddings: List of EmbeddingResult objects

        Returns:
            Number of embeddings added
        """
        for emb in embeddings:
            self.embeddings.append(emb.embedding)
            self.payloads.append({
                "chunk_id": emb.chunk_id,
                "text": emb.text,
                **emb.metadata,
            })

        return len(embeddings)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        score_threshold: Optional[float] = None,
        filters: Optional[dict] = None,
    ) -> list[dict]:
        """Search for similar documents using brute-force.

        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            score_threshold: Minimum similarity score
            filters: Payload filters

        Returns:
            List of search results
        """
        if not self.embeddings:
            return []

        # Compute similarities
        embeddings_matrix = np.array(self.embeddings)
        query_norm = query_vector / np.linalg.norm(query_vector)
        doc_norms = embeddings_matrix / np.linalg.norm(
            embeddings_matrix, axis=1, keepdims=True
        )
        similarities = np.dot(doc_norms, query_norm)

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(similarities[idx])

            if score_threshold and score < score_threshold:
                continue

            payload = self.payloads[idx]

            # Apply filters
            if filters:
                skip = False
                for key, value in filters.items():
                    if payload.get(key) != value:
                        skip = True
                        break
                if skip:
                    continue

            results.append({
                "id": idx,
                "score": score,
                **payload,
            })

        return results

    def count(self) -> int:
        """Get number of vectors."""
        return len(self.embeddings)
