import streamlit as st
import os
import json
import shutil
import sys

# Add the project root to the python path so imports from src work
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Import all our custom pipeline components
from src.retrieval.query_processor import QueryProcessor
from src.retrieval.retriever import Retriever
from src.retrieval.reranker import DocumentReranker
from src.generation.generator import AnswerGenerator
from src.generation.verifier import Verifier
from src.memory.memory import MemoryManager
from src.db.vector_store import VectorDBManager
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

st.set_page_config(page_title="RAG 2.0 Assistant", page_icon="🤖", layout="wide")

# --- Custom Styling ---
st.markdown("""
<style>
    /* Main Layout */
    .main {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1e293b !important;
        border-right: 1px solid #334155;
    }
    
    /* Glassmorphism containers */
    .stChatFloatingInputContainer {
        background-color: rgba(30, 41, 59, 0.7) !important;
        backdrop-filter: blur(10px);
        border-top: 1px solid #334155;
    }
    
    /* Custom Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 8px;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4);
    }
    
    /* Sidebar Document List */
    .doc-item {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px;
        background: #334155;
        border-radius: 8px;
        margin-bottom: 8px;
        border: 1px solid #475569;
    }
    .doc-name {
        font-size: 0.9em;
        font-weight: 500;
        color: #e2e8f0;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        max-width: 150px;
    }
    
    /* Message styling */
    .stChatMessage {
        border-radius: 12px;
        padding: 15px;
        border: 1px solid #334155 !important;
        margin-bottom: 20px;
    }
    div[data-testid="stChatMessageUser"] {
        background-color: #2563eb !important;
        border: 1px solid #3b82f6 !important;
    }
    div[data-testid="stChatMessageAssistant"] {
        background-color: #1e293b !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def init_pipeline():
    print("Initializing RAG 2.0 Pipeline Components...")
    
    # 1. DB & Retrieval
    db_manager = VectorDBManager() 
    
    # Load previously ingested documents from local cache if available
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    cache_file = os.path.join(PROCESSED_DATA_DIR, "docs_cache.json")
    
    all_docs = []
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                all_docs = json.load(f)
            print(f"Loaded {len(all_docs)} cached document chunks.")
        except Exception as e:
            print(f"Could not load document cache: {e}")
            
    retriever = Retriever(db_manager, all_documents=all_docs)
    
    # 2. Query Processing & Reranking
    query_processor = QueryProcessor(llm_client=None) 
    reranker = DocumentReranker()
    
    # 3. Generation, Verification, Memory
    generator = AnswerGenerator()
    verifier = Verifier(llm_client=generator.llm)
    memory = MemoryManager()
    
    # Ensure raw data dir exists
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    
    print("Pipeline Initialized successfully!")
    return db_manager, retriever, query_processor, reranker, generator, verifier, memory

db_manager, retriever, query_processor, reranker, generator, verifier, memory = init_pipeline()

st.title("RAG 2.0 Knowledge Assistant")
st.markdown("Ask complex questions. The system will search, reason, and verify its answers against the provided documents.")

# Sidebar for Document Management
with st.sidebar:
    st.image("https://img.icons8.com/parakeet/96/artificial-intelligence.png", width=60)
    st.header("RAG 2.0 Engine")
    
    st.divider()
    
    st.subheader("📄 Ingest Documents")
    uploaded_file = st.file_uploader("Upload files (PDF, TXT, HTML, MD)", type=["pdf", "txt", "html", "md"], label_visibility="collapsed")
    
    if st.button("🚀 Ingest Document", use_container_width=True) and uploaded_file is not None:
        with st.spinner("Processing Knowledge..."):
            try:
                from src.pipeline.document_parser import load_and_parse_document, chunk_document
                
                file_path = os.path.join(RAW_DATA_DIR, uploaded_file.name)
                with open(file_path, "wb") as buffer:
                    buffer.write(uploaded_file.getvalue())
                
                # Phase 2: Parse and Chunk
                elements = load_and_parse_document(file_path)
                chunks = chunk_document(elements)
                
                # Add source metadata to chunks
                for chunk in chunks:
                    if "metadata" not in chunk:
                        chunk["metadata"] = {}
                    chunk["metadata"]["source"] = uploaded_file.name
                
                # Phase 3 & 4: Embed and Store
                db_manager.embed_and_store(chunks)
                
                # Update BM25 Retriever index in-memory
                retriever.docs.extend(chunks)
                retriever._rebuild_bm25()
                
                # Save to local text cache
                cache_file = os.path.join(PROCESSED_DATA_DIR, "docs_cache.json")
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(retriever.docs, f, ensure_ascii=False)
                
                st.toast(f"Successfully ingested {uploaded_file.name}", icon="✅")
                st.rerun()
            except Exception as e:
                st.error(f"Ingestion error: {e}")

    st.divider()
    
    st.subheader("📚 Managed Knowledge")
    
    # Track unique sources from retriever.docs
    sources = sorted(list(set([doc.get("metadata", {}).get("source", "unknown") for doc in retriever.docs])))
    
    if not sources:
        st.info("No documents ingested yet.")
    else:
        for source in sources:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(f"**{source}**")
            with col2:
                if st.button("🗑️", key=f"del_{source}", help=f"Remove {source}"):
                    with st.spinner(f"Removing {source}..."):
                        # 1. Remove from Vector DB
                        db_manager.delete_by_source(source)
                        # 2. Remove from Retriever
                        retriever.remove_document(source)
                        # 3. Update Cache
                        cache_file = os.path.join(PROCESSED_DATA_DIR, "docs_cache.json")
                        with open(cache_file, "w", encoding="utf-8") as f:
                            json.dump(retriever.docs, f, ensure_ascii=False)
                        
                        # 4. Clear Cache and Rerun
                        st.cache_resource.clear()
                        st.toast(f"Removed {source}", icon="🗑️")
                        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("What would you like to know?"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.spinner("Thinking, Searching, and Verifying..."):
        try:
            # Phase 5 & 6
            intent = query_processor.analyze_query(prompt)
            expanded = query_processor.expand_query(prompt)
            
            # Phase 7: Hybrid Retrieval
            retrieved_docs = []
            seen_texts = set()
            for q in expanded:
                res = retriever.hybrid_search(q)
                for doc in res:
                    if doc["text"] not in seen_texts:
                        seen_texts.add(doc["text"])
                        retrieved_docs.append(doc)
                
            # Phase 8: Reranking
            reranked = reranker.rerank(prompt, retrieved_docs)
            
            # Phase 9 & 10: Compression and Generation
            draft_answer = generator.generate_answer(prompt, reranked)
            
            # Phase 11: Verification
            raw_context = "\n".join([doc["text"] for doc in reranked])
            verification = verifier.verify_answer(raw_context, draft_answer)
            
            # Phase 12: Memory Logging
            memory.log_interaction(
                query=prompt,
                expanded=expanded,
                context=raw_context,
                answer=draft_answer,
                verification=verification.model_dump()
            )
            
            answer = draft_answer
            confidence = verification.confidence_score
            is_verified = verification.is_supported
            
            # Format the bot's response
            bot_reply = f"{answer}\n\n"
            bot_reply += f"*(Verification Score: {confidence:.2f} | Hallucination Check Passed: {is_verified})*"
            
        except Exception as e:
            bot_reply = f"Error during processing: {e}"

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        st.markdown(bot_reply)
        
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})
