import os
import re
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# Configuration
PDF_PATH = os.environ.get("PDF_PATH", "pakistan_food_composition.pdf")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE = 700
CHUNK_OVERLAP = 150
TOP_K = 5

# Global RAG components (initialized on startup)
embedder = None
index = None
chunks = []
client = None


def load_and_chunk_pdf(pdf_path: str, chunk_size: int = 700, overlap: int = 150):
    """Extract text from PDF and split into overlapping chunks."""
    if not os.path.exists(pdf_path):
        # Fallback: look for the first PDF in the current directory
        pdf_files = [f for f in os.listdir(".") if f.lower().endswith(".pdf")]
        if not pdf_files:
            raise FileNotFoundError(
                f"No PDF found. Please place '{pdf_path}' (Pakistan Food Composition Table) in the project folder."
            )
        pdf_path = pdf_files[0]
        print(f"Using detected PDF: {pdf_path}")

    reader = PdfReader(pdf_path)
    full_text = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            full_text.append(f"[Page {page_num}] {text}")

    combined = "\n".join(full_text)
    result_chunks = []
    start = 0
    while start < len(combined):
        end = start + chunk_size
        chunk = combined[start:end].strip()
        if chunk:
            result_chunks.append(chunk)
        start += chunk_size - overlap
    return result_chunks


def build_rag_index():
    """Create embeddings and FAISS index on startup."""
    global embedder, index, chunks, client

    print("Loading embedding model...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    print("Reading and chunking Pakistan Food Composition Table PDF...")
    chunks = load_and_chunk_pdf(PDF_PATH, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"Total chunks created: {len(chunks)}")

    print("Generating embeddings...")
    embeddings = embedder.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    print("FAISS index built successfully!")

    if GROQ_API_KEY:
        client = Groq(api_key=GROQ_API_KEY)
    else:
        print("WARNING: GROQ_API_KEY is not set. Set it in environment variables to generate answers.")


def retrieve_context(query: str, top_k: int = TOP_K):
    """Retrieve the top-k most relevant chunks from FAISS."""
    query_vec = embedder.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_vec)
    scores, indices = index.search(query_vec, top_k)

    retrieved = []
    for idx in indices[0]:
        if 0 <= idx < len(chunks):
            retrieved.append(chunks[idx])
    return "\n\n---\n\n".join(retrieved)


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Pakistan Food Composition RAG Assistant</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: #f4f6f9;
            color: #1e293b;
            display: flex;
            flex-direction: column;
            align-items: center;
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            width: 100%;
            max-width: 780px;
            background: #ffffff;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.08);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            height: 85vh;
        }
        .header {
            background: #0f766e;
            color: white;
            padding: 18px 24px;
        }
        .header h1 { font-size: 1.25rem; font-weight: 600; }
        .header p { font-size: 0.85rem; opacity: 0.9; margin-top: 4px; }
        .chat-box {
            flex: 1;
            padding: 20px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 14px;
        }
        .msg {
            max-width: 85%;
            padding: 12px 16px;
            border-radius: 10px;
            line-height: 1.5;
            font-size: 0.95rem;
            white-space: pre-wrap;
        }
        .user {
            align-self: flex-end;
            background: #0f766e;
            color: white;
        }
        .bot {
            align-self: flex-start;
            background: #f1f5f9;
            color: #0f172a;
        }
        .input-area {
            display: flex;
            padding: 14px;
            border-top: 1px solid #e2e8f0;
            gap: 10px;
        }
        input {
            flex: 1;
            padding: 12px 14px;
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            font-size: 0.95rem;
            outline: none;
        }
        input:focus { border-color: #0f766e; }
        button {
            background: #0f766e;
            color: white;
            border: none;
            padding: 0 22px;
            border-radius: 8px;
            font-size: 0.95rem;
            font-weight: 500;
            cursor: pointer;
        }
        button:disabled { opacity: 0.6; cursor: not-allowed; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Pakistan Food Composition Table - RAG Assistant</h1>
            <p>Ask any question about nutritional values, calories, proteins, vitamins, and minerals.</p>
        </div>
        <div class="chat-box" id="chatBox">
            <div class="msg bot">Hello! Ask me anything from the Pakistan Food Composition Table PDF.</div>
        </div>
        <form class="input-area" id="chatForm">
            <input type="text" id="question" placeholder="e.g. What is the protein content in lentils or wheat?" required />
            <button type="submit" id="sendBtn">Ask</button>
        </form>
    </div>

    <script>
        const form = document.getElementById("chatForm");
        const input = document.getElementById("question");
        const chatBox = document.getElementById("chatBox");
        const sendBtn = document.getElementById("sendBtn");

        function addMessage(text, role) {
            const div = document.createElement("div");
            div.className = "msg " + role;
            div.textContent = text;
            chatBox.appendChild(div);
            chatBox.scrollTop = chatBox.scrollHeight;
            return div;
        }

        form.addEventListener("submit", async (e) => {
            e.preventDefault();
            const q = input.value.trim();
            if (!q) return;

            addMessage(q, "user");
            input.value = "";
            sendBtn.disabled = true;
            const loadingMsg = addMessage("Searching food table...", "bot");

            try {
                const res = await fetch("/ask", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ question: q })
                });
                const data = await res.json();
                loadingMsg.textContent = data.answer || data.error || "No response received.";
            } catch (err) {
                loadingMsg.textContent = "Error connecting to server: " + err.message;
            } finally {
                sendBtn.disabled = false;
                input.focus();
            }
        });
    </script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(HTML_TEMPLATE)


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Please provide a question."}), 400

    if not client:
        return jsonify({"error": "GROQ_API_KEY is not configured on the server."}), 500

    try:
        context = retrieve_context(question, TOP_K)
        system_prompt = (
            "You are a nutrition and food data assistant specializing in the Pakistan Food Composition Table. "
            "Answer the user's question accurately using ONLY the provided context. "
            "If the exact data is not present in the context, clearly say so instead of guessing. "
            "Present nutrient values clearly with their units when available."
        )
        user_prompt = f"Context from Pakistan Food Composition Table:\n{context}\n\nQuestion: {question}"

        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=700,
        )
        answer = completion.choices[0].message.content
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Build embeddings and FAISS index on startup
build_rag_index()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)