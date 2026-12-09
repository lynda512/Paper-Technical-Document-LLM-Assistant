import hashlib
import time

import streamlit as st

# Professionalized modules for document ingestion and processing
from src.asr.transcriber import AudioDecodeError
from src.config import get_settings
from src.ingestion.pdf_loader import load_pdf_pages
from src.preprocessing.chunker import RecursiveChunker
from src.rag_pipeline.pipeline import RAGPipeline

# --- 1. Configuration & Persistence ---
st.set_page_config(page_title="AI Engineering Assistant", layout="wide")
settings = get_settings()  # env vars / .env, validated (see src/config.py)
RAW_DIR = settings.raw_dir

# Ensure directories exist for persistent storage
RAW_DIR.mkdir(parents=True, exist_ok=True)
settings.persist_dir.mkdir(parents=True, exist_ok=True)

@st.cache_resource
def get_pipeline():
    """Initializes the RAG pipeline from the shared application settings."""
    return RAGPipeline(settings.rag_config())

# Initialize components
pipeline = get_pipeline()
chunker = RecursiveChunker(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)

# --- 2. Sidebar - Status & Maintenance ---
with st.sidebar:
    st.header("System Status")
    st.info(f"LLM: {settings.llm_model_name} (via Local Inference)")
    cfg = pipeline.cfg
    st.info(f"Chunks: {settings.chunk_size} chars, {settings.chunk_overlap} overlap")
    st.success(f"Vector Store: {cfg.vector_store.capitalize()}")
    st.info(f"Retrieval: {cfg.retrieval_mode}" + (f" + rerank ({cfg.reranker_model})" if cfg.reranker_model else ""))
    st.markdown("---")
    
    # Feature to prevent stale data collisions
    if st.button("Clear Vector Database"):
        # Drop the indexed chunks through the client: deleting the folder under an
        # open client leaves it pointing at a vanished store (and fails on Windows).
        pipeline.retriever.clear()
        st.session_state["indexed_files"] = {}
        # A new widget key empties the uploader; otherwise the file still sitting in it
        # would be re-indexed straight away on the rerun below.
        st.session_state["uploader_generation"] = st.session_state.get("uploader_generation", 0) + 1
        st.warning("Database cleared. Please re-upload your document.")
        time.sleep(1)
        st.rerun()

# --- 3. Main Interface & Ingestion ---
st.title("📄 Paper Technical Document Assistant")
st.markdown("Ask questions about technical documents and get answers with page-level citations.")

uploaded_file = st.file_uploader(
    "Upload a PDF", type=["pdf"], key=f"uploader_{st.session_state.get('uploader_generation', 0)}"
)

if uploaded_file is not None:
    # Streamlit reruns this whole script on every interaction, and the uploaded file
    # stays in the widget. Index each file's content once per session, keyed by hash,
    # instead of re-embedding the PDF on every question.
    content = uploaded_file.getvalue()
    file_hash = hashlib.sha256(content).hexdigest()
    indexed_files = st.session_state.setdefault("indexed_files", {})

    if file_hash not in indexed_files:
        dest = RAW_DIR / uploaded_file.name
        dest.write_bytes(content)

        with st.spinner("Processing document structure..."):
            # Load text page-by-page to preserve citation metadata
            pages = load_pdf_pages(dest, **settings.clean_options)

            all_chunks = []
            for page_data in pages:
                # Passes page-specific metadata (source/page) into the chunker;
                # chunk_page keeps any detected tables whole instead of splitting them.
                all_chunks.extend(chunker.chunk_page(page_data))

            # Index all newly created chunks into the vector store
            pipeline.index_chunks(all_chunks)
        indexed_files[file_hash] = len(all_chunks)

    st.success(f"Indexed {indexed_files[file_hash]} chunks from {uploaded_file.name}")

# --- 4. Retrieval & Analysis ---
@st.cache_resource
def get_transcriber():
    """Whisper loads on the first recording, so text-only sessions never pay for it."""
    return settings.transcriber()

# Voice input: the transcript is written into the question box (not sent straight to
# the LLM), so a misheard term like a scenario code can be corrected before asking.
recording = st.audio_input("Ask by voice (optional)")
if recording is not None:
    audio_bytes = recording.getvalue()
    if st.session_state.get("last_recording") != hash(audio_bytes):
        st.session_state["last_recording"] = hash(audio_bytes)
        try:
            with st.spinner("Transcribing..."):
                st.session_state["question"] = get_transcriber().transcribe(audio_bytes)
        except AudioDecodeError as exc:
            st.error(f"Could not read the recording: {exc}")

question = st.text_input("Enter your question (or check the transcript):", key="question")

if st.button("Generate Insight") and question:
    with st.spinner("Analyzing knowledge base..."):
        # Pipeline returns a unified result dictionary including answer and citations
        result = pipeline.answer(question)
        
    st.subheader("Analysis")
    # Displays the generated synthesis from Llama 3
    if result.get("status", "success") == "success":
        st.write(result.get("answer", "No answer generated."))
    else:  # LLM unreachable or stuck (e.g. LM Studio needs a model reload): say so plainly
        st.error(result.get("answer", "The LLM request failed."))
    
    # --- 5. Source Transparency Section ---
    with st.expander("View Source Citations"):
        citations = result.get("citations", [])
        source_docs = result.get("source_docs", [])
        
        if not citations:
            st.info("No relevant passages found in current context.")
        else:
            for i, meta in enumerate(citations):
                # Displays accurate source and page metadata
                src_name = meta.get('source', 'Unknown')
                pg_num = meta.get('page', 'N/A')
                tag = " · Table" if meta.get('content_type') == 'table' else ""
                st.markdown(f"**Source {i+1}:** {src_name} (Page {pg_num}){tag}")
                
                # Show document snippet for verification
                if i < len(source_docs):
                    st.caption(source_docs[i][:300] + "...") 
    st.divider()
    st.caption(f"Metrics: Latency {result.get('latency_ms', 0)}ms | Evidence Count: {result.get('retrieval_count', 0)}")