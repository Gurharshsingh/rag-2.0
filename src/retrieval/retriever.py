from src.db.vector_store import VectorDBManager
from src.config import TOP_K_RETRIEVAL, COLLECTION_NAME
from rank_bm25 import BM25Okapi
from typing import List

class Retriever:
    def __init__(self, db_manager: VectorDBManager, all_documents: List[dict]):
        """
        Initializes the Hybrid Retrieval system (Phase 7).
        Needs the Qdrant DB manager (for vector search) and 
        all original text documents (to build the BM25 keyword index).
        """
        self.db = db_manager
        print("Building BM25 index for keyword search...")
        
        # In a real production app, sparse vectors would also live in Qdrant,
        # but for local BM25 we often use the rank_bm25 library directly on memory.
        self.docs = all_documents
        self.bm25 = None
        if self.docs:
            self._rebuild_bm25()

    def _rebuild_bm25(self):
        """Rebuilds the BM25 index from scratch using self.docs."""
        if not self.docs:
            self.bm25 = None
            return
        tokenized_corpus = [doc["text"].lower().split(" ") for doc in self.docs]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def remove_document(self, source_name: str):
        """
        Removes all chunks belonging to a source and rebuilds the BM25 index.
        """
        print(f"Removing document {source_name} from Retriever memory...")
        self.docs = [doc for doc in self.docs if doc.get("metadata", {}).get("source") != source_name]
        self._rebuild_bm25()
        print(f"Retriever memory cleaned for {source_name}.")

    def _vector_search(self, query: str) -> List[dict]:
        """Perform semantic search using Qdrant."""
        query_vector = self.db.embedding_model.encode(query).tolist()
        results = self.db.client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=TOP_K_RETRIEVAL
        )
        # return standardized format
        return [{"text": res.payload["text"], "score": res.score, "metadata": res.payload["metadata"]} for res in results]

    def _keyword_search(self, query: str) -> List[dict]:
        """Perform exact keyword match using BM25."""
        if not self.bm25:
            return []
            
        tokenized_query = query.lower().split(" ")
        scores = self.bm25.get_scores(tokenized_query)
        
        # Sort and return top results
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:TOP_K_RETRIEVAL]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0: # Only return actual matches
                results.append({"text": self.docs[idx]["text"], "score": scores[idx], "metadata": self.docs[idx].get("metadata", {})})
        return results

    def hybrid_search(self, query: str) -> List[dict]:
        """
        Combines Semantic and Keyword search using the planned formula:
        final_score = (0.7 * vector_sim) + (0.3 * keyword_rel)
        """
        vector_results = self._vector_search(query)
        keyword_results = self._keyword_search(query)
        
        # Logic to merge and recalculate scores goes here. 
        # For barebones implementation, we just merge and deduplicate.
        combined = {res["text"]: res for res in vector_results}
        
        for kw_res in keyword_results:
            if kw_res["text"] in combined:
                # If found in both, boost score roughly based on formula
                combined[kw_res["text"]]["score"] = (0.7 * combined[kw_res["text"]]["score"]) + (0.3 * kw_res["score"])
            else:
                # If only found in keyword
                combined[kw_res["text"]] = kw_res
                combined[kw_res["text"]]["score"] = 0.3 * kw_res["score"]
                
        # Sort by merged final score
        final_results = sorted(list(combined.values()), key=lambda x: x["score"], reverse=True)
        return final_results[:TOP_K_RETRIEVAL]
