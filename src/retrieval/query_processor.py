from typing import List

class QueryProcessor:
    def __init__(self, llm_client=None):
        """
        Initializes the processor responsible for Intent Detection (Phase 5)
        and Query Expansion (Phase 6).
        """
        self.llm_client = llm_client # Ollama client will be passed here later
        
    def analyze_query(self, query: str) -> dict:
        """
        Phase 5: Query Understanding.
        Determines intent and extracts key entities.
        (Currently mocked for basic flow - will be hooked to LLM in Phase 10)
        """
        # A real implementation would ask Llama 3: "What is the user's core intent?"
        intent = "information_retrieval"
        return {"original_query": query, "intent": intent}

    def expand_query(self, query: str) -> List[str]:
        """
        Phase 6: Query Expansion.
        Generates alternative phrasing to increase recall in the Vector DB.
        """
        # Abstracted for now: In production, we prompt the LLM to write 3 
        # different versions of this question.
        expanded_queries = [
            query,
            query.lower().replace("how", "what is the process for"),
            query + " explanation"
        ]
        return expanded_queries
