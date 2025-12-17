# rag_pipeline.py
# ==== Imports ====
import os
import glob
from dotenv import load_dotenv
import pandas as pd
from langchain_core.documents import Document


load_dotenv()  # read variables from .env

# LangChain imports
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_core.prompts import ChatPromptTemplate

# ==== Temp folder for uploaded files ====
os.makedirs("tmp", exist_ok=True)  # create temp folder if not exists


# ==== Build vector store from data/ + uploaded docs ====
def build_vectorstore_from_files(uploaded_files):
    """Create Chroma vector store from built-in data/ docs + uploads."""
    docs = []

    # ---- A) Built-in docs from data/ ----
    for path in glob.glob("data/*.pdf"):
        loader = PyPDFLoader(path)
        docs.extend(loader.load())

    for path in glob.glob("data/*.txt") + glob.glob("data/*.md"):
        loader = TextLoader(path, encoding="utf-8")
        docs.extend(loader.load())

    for path in glob.glob("data/*.docx"):
        loader = Docx2txtLoader(path)
        docs.extend(loader.load())

    # Excel files in data/
    for path in glob.glob("data/*.xls") + glob.glob("data/*.xlsx"):
        df = pd.read_excel(path)
        for _, row in df.iterrows():
            text = "\n".join(f"{col}: {row[col]}" for col in df.columns)
            docs.append(Document(page_content=text, metadata={"source": path}))

    # ---- B) User uploads (including Excel) ----
    for f in uploaded_files:
        tmp_path = os.path.join("tmp", f.name)
        with open(tmp_path, "wb") as out:
            out.write(f.read())

        name = f.name.lower()
        _, ext = os.path.splitext(name)

        if ext == ".pdf":
            loader = PyPDFLoader(tmp_path)
            docs.extend(loader.load())
        elif ext in [".txt", ".md"]:
            loader = TextLoader(tmp_path, encoding="utf-8")
            docs.extend(loader.load())
        elif ext == ".docx":
            loader = Docx2txtLoader(tmp_path)
            docs.extend(loader.load())
        elif ext in [".xls", ".xlsx"]:
            df = pd.read_excel(tmp_path)
            for _, row in df.iterrows():
                text = "\n".join(f"{col}: {row[col]}" for col in df.columns)
                docs.append(Document(page_content=text, metadata={"source": f.name}))
        else:
            continue


    # ==== Split docs into chunks ====
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(docs)

    # ==== Create embeddings & vector store ====
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004"
    )

    # Create Chroma vector store from document chunks
    vectorstore = Chroma.from_documents(chunks, embedding=embeddings)
    return vectorstore


# ==== RAG prompt template ====
rag_prompt = ChatPromptTemplate.from_template(
    """You are Gig Tax Auditor, an AI assistant that explains tax rules,
deductions and saving schemes for all kinds of individual taxpayers
(salaried, freelancers, business owners, students, retirees, etc.).
Use ONLY the information in the context to answer.
If the answer is not clearly in the context, say you are not sure and
suggest consulting a qualified tax professional.

Chat history:
{history}

Context:
{context}

User question:
{question}

Helpful, concise answer:"""
)

# ==== Fallback prompt template (no user-specific docs) ====
fallback_prompt = ChatPromptTemplate.from_template(
    """You are Gig Tax Auditor, an AI assistant that explains tax rules
and deductions for freelancers and gig workers.

You have access to generic tax guides stored in the system, but you do
NOT have the user's personal documents (like their own invoices or returns).
So:
- Answer using the built-in tax guides.
- Clearly mention that the advice is generic.
- Politely invite the user to upload their own PDFs for more personalised guidance.

Chat history:
{history}

User question:
{question}

Helpful, concise answer:"""
)


# ==== Build RAG chain callable ====
def get_rag_chain(vectorstore):
    """Return RAG function: answer_fn(question, history='') -> str."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # Initialize LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2,
    )

    def answer_fn(question: str, history: str = "") -> str:
        # Retrieve documents
        docs = retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)

        # Format messages with prompt template
        messages = rag_prompt.format_messages(
            context=context,   # Context from retrieved docs
            question=question, # User question
            history=history,   # Chat history
        )

        # Get answer from LLM
        resp = llm.invoke(messages)
        return resp.content

    return answer_fn


# ==== Helper: plain LLM for fallback mode ====
def get_fallback_llm():
    """Return (llm, fallback_prompt) for use when no user uploads are loaded."""
    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        temperature=0.2,
    )
    return llm, fallback_prompt