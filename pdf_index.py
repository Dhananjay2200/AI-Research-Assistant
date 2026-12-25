"""Session-local PDF extraction, upload change detection and retrieval."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

from pypdf import PdfReader


@dataclass(frozen=True)
class Upload:
    name: str
    data: bytes

    @property
    def digest(self):
        return sha256(self.data).hexdigest()


def snapshot(files):
    # Hash contents, not just filenames or sizes. Sort to ignore uploader order.
    uploads = sorted(
        (Upload(file.name, file.getvalue()) for file in files),
        key=lambda upload: (upload.name, upload.digest),
    )
    return uploads, tuple((upload.name, upload.digest) for upload in uploads)


def extract_pages(uploads):
    pages, warnings = [], []
    for upload in uploads:
        extracted = []
        try:
            reader = PdfReader(BytesIO(upload.data))
            if reader.is_encrypted and not reader.decrypt(""):
                warnings.append(f"{upload.name}: password-protected PDF.")
                continue
            for number, page in enumerate(reader.pages, 1):
                try:
                    text = (page.extract_text() or "").strip()
                    if text:
                        extracted.append((upload.name, number, text, upload.digest))
                except Exception:
                    warnings.append(f"{upload.name}, page {number}: could not extract text.")
            if not extracted:
                warnings.append(f"{upload.name}: no selectable text found. Scanned PDFs need OCR.")
            pages.extend(extracted)
        except Exception:
            warnings.append(f"{upload.name}: could not read this PDF.")
    return pages, warnings


def build_index(uploads, embeddings):
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS

    pages, warnings = extract_pages(uploads)
    if not pages:
        return None, warnings
    documents = [
        Document(
            page_content=text,
            metadata={"source": name, "page": page, "file_id": digest},
        )
        for name, page, text, digest in pages
    ]
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    ).split_documents(documents)
    return FAISS.from_documents(chunks, embeddings()), warnings


def sync_index(state, uploads, fingerprint, builder):
    """Replace the old index on *any* change; never fall back after failure."""
    if state.get("pdf_fingerprint") == fingerprint:
        return False
    state["pdf_fingerprint"] = fingerprint
    state["pdf_vectors"] = None
    state["pdf_warnings"] = []
    state["pdf_error"] = None
    state["messages"] = []
    if uploads:
        try:
            state["pdf_vectors"], state["pdf_warnings"] = builder(uploads)
        except Exception:
            state["pdf_error"] = (
                "Could not build the document index. Check the embedding model "
                "connection and available memory, then retry."
            )
    return True


def retrieve(index, query):
    documents = index.max_marginal_relevance_search(query, k=8, fetch_k=20)
    return "\n\n".join(
        f"[{doc.metadata['source']}, page {doc.metadata['page']}]\n{doc.page_content}"
        for doc in documents
    )
