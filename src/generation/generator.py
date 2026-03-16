from langchain_community.llms import Ollama
from src.config import LLM_MODEL, USE_LLMLINGUA

class AnswerGenerator:
    def __init__(self):
        """
        Initializes Phase 9 (Context Compression) and Phase 10 (LLM Generation).
        Loads the LLMLingua compressor and connects to the local Ollama instance.
        """
        self.compressor = None
        if USE_LLMLINGUA:
            print("Loading LLMLingua compressor...")
            try:
                # Import locally so it doesn't crash the script if turned off
                from llmlingua import PromptCompressor
                # Uses a small, fast model by default to compress the context
                self.compressor = PromptCompressor(
                    model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
                    device_map="cpu"
                )
            except Exception as e:
                print(f"Failed to load LLMLingua, disabling context compression. Error: {e}")
                self.compressor = None
        else:
            print("LLMLingua compression is DISABLED. Using raw text.")
        
        print(f"Connecting to local Ollama model: {LLM_MODEL}...")
        self.llm = Ollama(model=LLM_MODEL)

    def _compress_context(self, query: str, docs: list[dict]) -> str:
        """
        Takes the top 5 reranked documents and compresses them to save tokens
        and help the LLM focus only on the most critical information.
        """
        if not docs:
            return ""
            
        if self.compressor is None:
            # Fallback if the compressor failed to initialize
            return "\n\n".join([d["text"] for d in docs])
            
        # Combine all texts into one large string
        raw_context = "\n\n".join([d["text"] for d in docs])
        
        try:
            # Compress the context against the original query
            compressed = self.compressor.compress_prompt(
                context=[raw_context],
                instruction="Answer the user's question based only on this context.",
                question=query,
                target_token=500, # Target 500 tokens total
                rank_method="longllmlingua"
            )
            return compressed["compressed_prompt"]
        except Exception as e:
            print(f"Compression failed, using raw uncompressed context. Error: {e}")
            return raw_context

    def generate_answer(self, query: str, reranked_docs: list[dict]) -> str:
        """
        Takes the final reranked chunks, compresses them, and prompts Llama 3
        to generate a verified, reasoned answer.
        """
        compressed_context = self._compress_context(query, reranked_docs)
        
        prompt = f"""
        You are a highly capable AI Assistant. I have extracted the following text from the user's uploaded documents as Context.
        Answer the following Question completely and accurately using only the provided Context.
        Be direct and confident. Do not start with phrases like "Based on the provided context" or "The context mentions". Just give the answer.
        If you genuinely cannot find the answer in the Context at all, say "I don't have enough information from the document to answer this."

        Context:
        {compressed_context}

        Question:
        {query}

        Answer:
        """
        
        print("Generating answer via LLM...")
        # Call the local Ollama instance
        response = self.llm.invoke(prompt)
        return response
