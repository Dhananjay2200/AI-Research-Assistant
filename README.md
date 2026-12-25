# AI Research Assistant

A Streamlit research and document assistant built with LangChain, Groq, FAISS and Hugging Face embeddings.

## Run locally

Python 3.11 or 3.12 is recommended.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Set `GROQ_API_KEY` in a local `.env` file or Streamlit secrets. Set `TAVILY_API_KEY` optionally to enable web search in General research mode. Never commit your keys.

## How to use

- **Uploaded PDFs:** Select one or more PDFs in the sidebar. The app extracts text, splits it into chunks, embeds them using `sentence-transformers/all-MiniLM-L6-v2`, and indexes them in FAISS. Each answer retrieves context from the current selection and asks the model to cite filenames and one-based PDF page numbers.
- **General research:** Use the LangChain tool-calling agent for general questions, arXiv, Wikipedia and optional Tavily web search. This mode does not send PDF excerpts to external search tools.
- To replace a PDF, remove the old file from the uploader and add the new one. Adding a PDF while retaining older selections searches all selected PDFs.
- Use **Delete Uploaded PDFs** to clear the selection, FAISS index and chat. The app also clears the chat and rebuilds the index automatically whenever file contents or the selected set change.
- PDF processing is isolated by Streamlit session. Only the embedding model is shared; uploaded PDF bytes and indexes are not written to a common folder.
- Scanned PDFs need OCR before uploading. Password-protected or unreadable files are reported instead of silently using an old index. Retrieval is limited to relevant chunks, so exhaustive document summaries may omit details.
- PDF answers send retrieved document excerpts to the configured Groq model; avoid uploading sensitive documents unless you are authorized to do so.

## Architecture

```text
Upload selection --> content fingerprint --> extract pages --> split --> FAISS
                                                                |
PDF question ----------------------------------------> retrieve excerpts
                                                                |
                                                     Groq grounded answer

General research question --> LangChain agent --> arXiv / Wikipedia / Tavily
```

## Regression tests

```bash
python -m unittest discover -s tests -v
```

Tests generate small PDFs and verify content-based invalidation, same-name replacement, add/remove/clear, session isolation, failed indexing, unreadable files, source metadata and unchanged-upload reuse. The index lifecycle tests use a fake vector builder to avoid model downloads and API keys.
