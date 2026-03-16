import sqlite3
from datetime import datetime
import json
from src.config import DATA_DIR
import os

class MemoryManager:
    def __init__(self):
        """
        Initializes Phase 12 (Memory and Feedback).
        Creates a local SQLite database to log every query, 
        the retrieved context, the LLM's answer, and whether it hallucinated.
        """
        self.db_path = os.path.join(DATA_DIR, 'rag_memory.db')
        self._init_db()

    def _init_db(self):
        """Creates the memory table if it doesn't exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                user_query TEXT NOT NULL,
                expanded_queries TEXT,
                retrieved_context TEXT,
                generated_answer TEXT,
                is_supported BOOLEAN,
                confidence_score REAL,
                user_feedback INTEGER DEFAULT 0
            )
        ''')
        
        conn.commit()
        conn.close()
        print(f"Memory DB initialized at {self.db_path}")

    def log_interaction(self, query: str, expanded: list, context: str, answer: str, verification: dict):
        """
        Saves a complete RAG 2.0 interaction to the local SQLite database.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO interactions (
                timestamp, user_query, expanded_queries, 
                retrieved_context, generated_answer, is_supported, confidence_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now().isoformat(),
            query,
            json.dumps(expanded),
            context,
            answer,
            verification.get("is_supported", False),
            verification.get("confidence_score", 0.0)
        ))
        
        conn.commit()
        conn.close()
        print("Interaction logged to memory successfully!")
