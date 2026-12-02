# AI StudyMate

Local AI-powered study assistant for university students. Upload a lecture PDF, ask questions with page citations, get simpler explanations, summarize chapters, generate MCQs, and take scored quizzes.

Inference runs through **LM Studio** on your machine (OpenAI-compatible API). No paid external AI APIs.

## Features

- PDF upload with page-aware text extraction (PyPDF)
- TF-IDF retrieval over text chunks (scikit-learn)
- Document-grounded Q&A with source page references
- Explain topic / summarize chapter
- MCQ generator (4 options) and quiz mode with scoring
- Friendly errors when LM Studio or the model is missing
- UI and PDF flows work even before LM Studio is installed

## Project layout

```
AI-StudyMate/
  app.py              # Streamlit UI (custom CSS + study modes)
  config.py           # LM Studio URL, model ID, chunk settings
  requirements.txt
  README.md
  .streamlit/
    config.toml       # Light theme colors (teal / paper / amber)
  modules/
    pdf_reader.py     # Extract + chunk PDF text
    retriever.py      # TF-IDF retrieval
    llm_client.py     # LM Studio OpenAI-compatible client
    study_tools.py    # Q&A, explain, summarize, MCQ, quiz
  data/               # Optional local sample PDFs
```

## 1. Install LM Studio (on your computer)

1. Download and install [LM Studio](https://lmstudio.ai).
2. In LM Studio, search for a small **Qwen Instruct** model (quantized; a ~3B–4B class model is a good start).
3. Download and **load** the model.
4. Open the **Developer** area and **start the local server** (default `http://localhost:1234`).
5. Note the exact **model ID** shown for the loaded model.

## 2. Configure the model ID

Edit `config.py`:

```python
LM_STUDIO_BASE_URL = "http://localhost:1234/v1"
MODEL_ID = "YOUR_LOADED_MODEL_ID"  # paste the ID from LM Studio
```

Keep the LM Studio server running while you use Q&A, explain, summarize, or MCQ features.

## 3. Install Python dependencies

```bash
cd AI-StudyMate
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Run the app

```bash
streamlit run app.py
```

Streamlit should open a browser tab. If it does not, open **http://localhost:8501** yourself.

If the page fails to load:

1. Confirm the terminal still shows `You can now view your Streamlit app` (keep that process running).
2. Try `http://127.0.0.1:8501` instead of `localhost`.
3. Make sure you are on the branch you want (`git pull` / checkout), then re-run from the repo root with the venv activated.
4. If the port is busy: `streamlit run app.py --server.port 8502`.

Use **Check connection** in the sidebar to verify LM Studio. You can still upload PDFs and explore the UI if the server is offline.

## Demo script (for the professor)

1. Open AI StudyMate and upload a **Database Systems** lecture PDF (text-based, not a scan).
2. In **Chat Q&A** or **Explain**, ask:  
   `Explain primary key and foreign key in simple words.`
3. Show the answer and **source page** citations / retrieved passages.
4. Switch to **MCQ Generator**, create 5–10 questions, then open **Quiz**, answer them, and show the score.

## How it works

1. PDF text is extracted with page numbers and split into overlapping chunks.
2. For each question, TF-IDF finds the most relevant chunks.
3. Those chunks are sent to the local LM Studio model as context.
4. The model is instructed not to invent answers when the document does not contain them.

## Limitations

- Scanned / image-only PDFs need OCR (out of scope for this prototype).
- Answer quality depends on the local model you load.
- Generated MCQs should be reviewed by a human before graded use.
- TF-IDF is a simple baseline, not semantic vector search.

## Team / course notes

Built as a university AI application prototype (Python + Streamlit + LM Studio). See the project plan for the 5–7 day schedule, testing checklist, and presentation outline.
