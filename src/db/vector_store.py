from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL, COLLECTION_NAME, QDRANT_HOST, QDRANT_PORT
import uuid
import os

class VectorDBManager:
    def __init__(self, in_memory=False):
        """
        Initializes the Vector Database manager. 
        Connects to a local Docker Qdrant instance.
        """
        if in_memory:
            # Runs completely in memory - great for testing Phase 3/4
            self.client = QdrantClient(":memory:")
        else:
            # Connects to a running Qdrant docker container or local instance
            self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
            
        print(f"Loading embedding model: {EMBEDDING_MODEL}...")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        
        self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        """Creates the Qdrant collection if it doesn't already exist."""
        collections = self.client.get_collections().collections
        exists = any(c.name == COLLECTION_NAME for c in collections)
        
        if not exists:
            print(f"Creating new Qdrant collection: {COLLECTION_NAME}")
            # Dynamically get the dimension of the loaded embedding model
            embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
            )
        else:
            print(f"Collection '{COLLECTION_NAME}' already exists.")

    def embed_and_store(self, chunks: list[dict]):
        """
        Takes the chunks from document_parser.py, generates embeddings,
        and uploads them into Qdrant.
        """
        if not chunks:
            print("No chunks provided to store.")
            return

        print(f"Generating embeddings for {len(chunks)} chunks...")
        
        texts = [chunk["text"] for chunk in chunks]
        # Generate dense embeddings (Phase 3)
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        
        points = []
        for i, chunk in enumerate(chunks):
            point_id = str(uuid.uuid4()) # Generate unique ID for each chunk
            points.append(PointStruct(
                id=point_id,
                vector=embeddings[i].tolist(),
                payload={
                    "text": chunk["text"],
                    "source": chunk.get("metadata", {}).get("source", "unknown"),
                    "metadata": chunk.get("metadata", {})
                }
            ))
            
        print(f"Uploading {len(points)} points to Qdrant...")
        # Upload in batches (Phase 4)
        self.client.upload_points(
            collection_name=COLLECTION_NAME,
            points=points
        )
        print("Upload complete!")
    
    def delete_by_source(self, source_name: str):
        """
        Deletes all points associated with a specific source file.
        """
        from qdrant_client.http.models import Filter, FieldCondition, MatchValue
        
        print(f"Deleting points with source: {source_name} from collection {COLLECTION_NAME}...")
        self.client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="source",
                        match=MatchValue(value=source_name),
                    )
                ]
            ),
        )
        print(f"Deletion of {source_name} complete.")

if __name__ == "__main__":
    # Test connection to local Docker Qdrant
    db = VectorDBManager(in_memory=False)
    print("VectorDB Manager initialized successfully.")
