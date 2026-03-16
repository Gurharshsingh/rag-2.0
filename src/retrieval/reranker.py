from sentence_transformers import CrossEncoder
from src.config import RERANKER_MODEL, TOP_K_RERANKED
from typing import List

class DocumentReranker:
    def __init__(self):
        """
        Initializes the Cross-Encoder model (Phase 8).
        This model takes a (Query, Document) pair and outputs a single 
        relevance score, which is much more accurate than semantic vector distance.
        """
        print(f"Loading Reranker model: {RERANKER_MODEL}...")
        self.model = CrossEncoder(RERANKER_MODEL)

    def rerank(self, query: str, retrieved_docs: List[dict]) -> List[dict]:
        """
        Takes the initial top 20-30 results from the Hybrid Search
        and reranks them against the original query to find the absolute
        best 5 chunks.
        """
        if not retrieved_docs:
            return []

        # Format input as list of pairs: [[query, doc1], [query, doc2], ...]
        sentence_pairs = [[query, doc["text"]] for doc in retrieved_docs]
        
        # Calculate cross-encoder scores
        print(f"Reranking {len(retrieved_docs)} candidate documents...")
        scores = self.model.predict(sentence_pairs)
        
        # Attach the new scores to our documents
        for i, doc in enumerate(retrieved_docs):
            doc["rerank_score"] = float(scores[i])
            
        # Sort by the new rerank score
        reranked_docs = sorted(retrieved_docs, key=lambda x: x["rerank_score"], reverse=True)
        
        # Return only the top K (default 5)
        return reranked_docs[:TOP_K_RERANKED]
