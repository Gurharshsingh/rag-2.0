from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
import json

class VerificationResult(BaseModel):
    is_supported: bool = Field(description="True if the answer is fully supported by the context, False if there are hallucinations.")
    confidence_score: float = Field(description="A score from 0.0 to 1.0 indicating how confident the system is in the answer.")
    explanation: str = Field(description="Brief explanation of why the answer is or isn't supported.")

class Verifier:
    def __init__(self, llm_client):
        """
        Initializes Phase 11 (Verification Layer).
        Uses a secondary prompt to the LLM to double-check its own work for hallucinations.
        """
        self.llm = llm_client
        
        # We ask the LLM to return JSON so we can programmatically trigger a retry if it fails
        self.verify_prompt = PromptTemplate(
            template="""
            You are a strict grading assistant. 
            Review the following Answer against the provided Context.
            Does the Answer contain ANY information that is not explicitly stated in the Context?
            
            Return your response ONLY as a valid JSON object matching this schema:
            {{"is_supported": boolean, "confidence_score": float, "explanation": "string"}}
            
            Context: {context}
            
            Answer to grade: {answer}
            """,
            input_variables=["context", "answer"]
        )

    def verify_answer(self, context: str, answer: str) -> VerificationResult:
        """
        Runs the generated answer past a strict verifier prompt.
        """
        prompt_str = self.verify_prompt.format(context=context, answer=answer)
        
        print("Running verification check for hallucinations...")
        try:
            # We enforce JSON output in Ollama/Llama 3
            raw_response = self.llm.invoke(prompt_str, format="json")
            parsed = json.loads(raw_response)
            
            return VerificationResult(
                is_supported=parsed.get("is_supported", False),
                confidence_score=parsed.get("confidence_score", 0.0),
                explanation=parsed.get("explanation", "Failed to parse rigorous explanation.")
            )
        except Exception as e:
            print(f"Verification failed or timed out: {e}")
            return VerificationResult(is_supported=False, confidence_score=0.0, explanation="Error during verification.")
