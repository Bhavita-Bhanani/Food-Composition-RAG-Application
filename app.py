import os
import re
import numpy as np
import faiss
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq

# --- Page Config ---
st.set_page_config(
    page_title="Pakistan Food Composition RAG",
    page_icon="🥗",
    layout="centered",
)

# --- Configuration ---
DEFAULT_PDF = "Book_Food_Composition_Table_for_Pakistan_.pdf"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 150
TOP_K = 5


def get_groq_api_key():
    """Read GROQ_API_KEY from Streamlit Secrets or environment variables."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")


def find_default_pdf():
    """Look for the repo PDF, or any PDF in the root directory."""
    if os.path.exists(DEFAULT_PDF):
        return DEFAULT_PDF
    pdfs = [f for f in os.listdir(".") if f.lower().endswith(".pdf")]
    return pdfs[0] if pdfs else None


def extract_and_chunk(pdf_source, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Extract selectable text from a PDF path or uploaded file and chunk it."""
    reader = PdfReader(pdf_source)
    full_text = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            full_text.append(f"[Page {page_num}] {text}")

    combined = "\n".join(full_text)
    if not combined:
        return []

    chunks = []
    start = 0
    while start < len(combined):
        end = start + chunk_size
        chunk = combined[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource(show_spinner="Building FAISS search index...")
def build_index_from_chunks(chunks_tuple):
    chunks = list(chunks_tuple)
    embedder = load_embedder()
    embeddings = embedder.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def retrieve_context(query, index, chunks, top_k=TOP_K):
    embedder = load_embedder()
    query_vec = embedder.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_vec)
    _, indices = index.search(query_vec, top_k)
    return "\n\n---\n\n".join(
        chunks[idx] for idx in indices[0] if 0 <= idx < len(chunks)
    )


# --- UI Header ---
st.title("🥗 Pakistan Food Composition Table")
st.caption("RAG assistant powered by FAISS, Sentence Transformers, and Groq API")

# --- Sidebar: Optional PDF Upload ---
with st.sidebar:
    st.header("Data Source")
    uploaded_pdf = st.file_uploader(
        "Upload a text-searchable (OCR'd) PDF",
        type=["pdf"],
        help="Use this if the default repo PDF is scanned or you want to test another table.",
    )
    groq_api_key = get_groq_api_key()
    if groq_api_key:
        st.success("GROQ_API_KEY loaded")
    else:
        st.error("GROQ_API_KEY missing in Streamlit Secrets.")

# --- Load PDF & Build Index ---
pdf_source = uploaded_pdf if uploaded_pdf is not None else find_default_pdf()

if pdf_source is None:
    st.error("No PDF found in the repository. Upload one in the sidebar or add it to GitHub.")
    st.stop()

chunks = extract_and_chunk(pdf_source)

if not chunks:
    st.error(
        "No readable text was found in this PDF. It appears to be a **scanned (image-based) PDF**."
    )
    st.info(
        "Convert it to a text-searchable PDF using an OCR tool (e.g., iLovePDF OCR or Adobe), "
        "then either replace it on GitHub or upload the OCR'd PDF in the sidebar."
    )
    st.stop()

index = build_index_from_chunks(tuple(chunks))
st.sidebar.caption(f"Indexed {len(chunks)} text chunks.")

# --- Chat History ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask me anything from the Pakistan Food Composition Table (calories, protein, vitamins, minerals, etc.).",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Chat Input ---
if prompt := st.chat_input("e.g. What is the protein content in lentils?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if not groq_api_key:
        reply = "Please add `GROQ_API_KEY` to your Streamlit Secrets first."
    else:
        with st.chat_message("assistant"):
            with st.spinner("Searching food table..."):
                try:
                    context = retrieve_context(prompt, index, chunks, TOP_K)
                    client = Groq(api_key=groq_api_key)
                    completion = client.chat.completions.create(
                        model=GROQ_MODEL,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are a nutrition assistant specializing in the Pakistan Food Composition Table. "
                                    "Answer accurately using ONLY the provided context. "
                                    "If the requested value is not in the context, clearly say so instead of guessing. "
                                    "Include nutrient units when available."
                                ),
                            },
                            {
                                "role": "user",
                                "content": f"Context:\n{context}\n\nQuestion: {prompt}",
                            },
                        ],
                        temperature=0.2,
                        max_tokens=700,
                    )
                    reply = completion.choices[0].message.content
                except Exception as e:
                    reply = f"Error calling Groq API: {e}"
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
