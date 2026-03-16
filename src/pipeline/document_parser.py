import os
from typing import List
from unstructured.partition.auto import partition
from unstructured.chunking.title import chunk_by_title
from src.config import RAW_DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP

def load_and_parse_document(file_path: str) -> List[str]:
    """
    Reads a document (PDF, TXT, HTML, etc.) using Unstructured.io,
    cleans it, and extracts the raw textual elements.
    """
    print(f"Parsing document: {file_path}")
    elements = partition(filename=file_path)
    return elements

def chunk_document(elements: List) -> List[dict]:
    """
    Takes parsed elements and chunks them based on sections/titles
    while respecting semantic boundaries.
    """
    print("Chunking document elements...")
    chunks = chunk_by_title(
        elements,
        max_characters=CHUNK_SIZE * 4, # Approx 4 chars per token
        overlap=CHUNK_OVERLAP * 4
    )
    
    # Extract text and metadata for easy insertion into VectorDB later
    processed_chunks = []
    for chunk in chunks:
        processed_chunks.append({
            "text": chunk.text,
            "metadata": chunk.metadata.to_dict()
        })
        
    return processed_chunks

def process_all_raw_documents():
    """
    Iterates through the data/raw folder and processes every file.
    """
    all_chunks = []
    if not os.path.exists(RAW_DATA_DIR):
        print(f"Directory not found: {RAW_DATA_DIR}")
        return all_chunks

    for filename in os.listdir(RAW_DATA_DIR):
        file_path = os.path.join(RAW_DATA_DIR, filename)
        if os.path.isfile(file_path):
            elements = load_and_parse_document(file_path)
            chunks = chunk_document(elements)
            all_chunks.extend(chunks)
            print(f"Successfully processed {filename} into {len(chunks)} chunks.")
            
    return all_chunks

if __name__ == "__main__":
    # Quick test if run directly
    chunks = process_all_raw_documents()
    print(f"Total chunks processed: {len(chunks)}")
