import os
import time
import shutil
import groq
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.tools import tool
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langsmith import Client
from tools import Tools

# 1. Load API Keys
load_dotenv()
api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")

PDF_FOLDER = "./documents"
os.makedirs(PDF_FOLDER, exist_ok=True)

st.title("AI Research Assistant")

# 2. File Uploader & Delete Button in Sidebar
uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    for u_f in uploaded_files:
        file_path = os.path.join(PDF_FOLDER, u_f.name)
        with open(file_path, "wb") as f:
            f.write(u_f.getbuffer())

if "vectors" in st.session_state:
    if st.button("Delete Uploaded PDFs"):
        if os.path.exists(PDF_FOLDER):
            shutil.rmtree(PDF_FOLDER)
        os.makedirs(PDF_FOLDER, exist_ok=True)

        for key in ["vectors", "embedding", "loader", "docs", "text_splitter", "final_docs"]:
            st.session_state.pop(key, None)

        st.success("Uploaded PDFs and vector database deleted.")
        st.rerun()

# 3. Cached Embedding Model & Vector Store Creation
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

def vector_embeddings():
    # Fixed trailing space bug ("vectors" instead of "vectors ")
    if "vectors" not in st.session_state:
        st.session_state.embedding = load_embedding_model()
        st.session_state.loader = PyPDFDirectoryLoader(PDF_FOLDER)
        st.session_state.docs = st.session_state.loader.load()

        if not st.session_state.docs:
            st.warning("No readable text found in the uploaded PDFs.")
            return

        st.session_state.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        st.session_state.final_docs = st.session_state.text_splitter.split_documents(
            st.session_state.docs
        )
        st.session_state.vectors = FAISS.from_documents(
            st.session_state.final_docs,
            st.session_state.embedding
        )

# 4. Register Tools
tools = list(Tools)

if uploaded_files:
    if "vectors" not in st.session_state:
        with st.spinner("Processing PDFs and creating embeddings... Please wait."):
            vector_embeddings()
        if "vectors" in st.session_state:
            st.success("✅ Documents are ready! You can now ask questions.")

if "vectors" in st.session_state:
    pdf_retriever = st.session_state.vectors.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 20}
    )

    @tool
    def pdf_search(query: str) -> str:
        """Search all uploaded PDF documents for information relevant to the user's question.

        Use this tool whenever:
        - The user asks about information contained in an uploaded PDF.
        - The user asks about a course name, course title, syllabus, topic, person,
          project, skill, experience, date, company, or any other detail that may
          appear in an uploaded document.
        - The user refers to "my PDF", "this PDF", "uploaded document", "my resume",
          "my course", "the document", or similar phrases.
        - Information may need to be combined from different parts or pages of
          one or more PDFs.

        Search the PDFs before assuming that information is missing.
        """
        docs = pdf_retriever.invoke(query)
        if not docs:
            return "No relevant information found in the uploaded PDFs."
        return "\n\n---\n\n".join(doc.page_content for doc in docs)

    pdf_search.handle_validation_error = True
    tools.append(pdf_search)

# 5. Pull Prompt & Initialize Groq GPT-OSS 120B
client = Client()
agent_prompt = client.pull_prompt(
    "hwchase17/openai-functions-agent",
    dangerously_pull_public_prompt=True
)

llm = ChatGroq(
    api_key=api_key,
    model="openai/gpt-oss-120b",
    temperature=0.3,
    disable_streaming=True,
    reasoning_effort="low",
    model_kwargs={
        "parallel_tool_calls": False
    },
)

# 6. Create & Run Agent
agent = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=agent_prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    handle_parsing_errors=True,
    verbose=True
)

user_query = st.text_input("What's on your mind?")

if user_query:
    with st.spinner("Thinking..."):
        start = time.process_time()
        try:
            response = agent_executor.invoke({"input": user_query})
            elapsed = time.process_time() - start
            st.write(response["output"])
            st.caption(f"Response Time: {elapsed:.2f}s")
        except groq.APIError as e:
            st.error(f"Groq API Error: {e.message}")
        except Exception as e:
            st.error(f"Error: {str(e)}")
