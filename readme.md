# Pakistan Food Composition Table RAG Application

A free-to-run Retrieval-Augmented Generation (RAG) web application built with **Python**, **Flask**, **FAISS**, **Sentence Transformers**, and the **Groq API**. It automatically reads the Pakistan Food Composition Table PDF and creates vector embeddings on startup.

## Files Included
- `app.py` — Flask web app + built-in UI + FAISS indexing + Groq API querying
- `requirements.txt` — Python dependencies
- `readme.md` — Setup and deployment instructions

*(Make sure to add your Pakistan Food Composition Table PDF to the repository root folder before deploying or running.)*

---

## Step 1: Upload to GitHub (Through UI)
1. Create a new repository on [GitHub](https://github.com/new).
2. Click **Add file → Upload files**.
3. Upload:
   - `app.py`
   - `requirements.txt`
   - `readme.md`
   - Your Pakistan Food Composition Table `.pdf` file (rename it to `pakistan_food_composition.pdf`, or leave its name and the app will auto-detect the first PDF).
4. Click **Commit changes**.

---

## Step 2: Deploy on Render (Free Tier)
1. Go to [Render](https://render.com/) and sign in with GitHub.
2. Click **New → Web Service** and connect your GitHub repository.
3. Configure the service:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --timeout 120`
   - **Instance Type:** Free
4. Under **Environment Variables**, add:
   - `GROQ_API_KEY` = `your_actual_groq_api_key` (get a free key from [console.groq.com](https://console.groq.com))
   - *(Optional)* `GROQ_MODEL` = `llama-3.1-8b-instant`
5. Click **Create Web Service**. Render will install dependencies, build the FAISS index on startup, and give you a live URL.

---

## Step 3: Run on Google Colab (Free)
Run these cells in a Colab notebook after uploading the 3 files + your PDF:

```python
!pip install -r requirements.txt