import streamlit as st
from rag_pipeline import (
    build_vectorstore_from_files,
    get_rag_chain,
    get_fallback_llm,  # NEW
)


st.set_page_config(page_title="Gig Tax Auditor", page_icon="💸")
st.title("Gig Tax Auditor – RAG Tax Assistant")  # Simple RAG app for tax questions

# ---------- File upload ----------
uploaded_files = st.file_uploader(
    "Upload your documents",
    type=["pdf", "txt", "md", "docx"],
    accept_multiple_files=True,
)

# Build vectorstore + RAG chain after upload
rag_chain = None  # RAG function: answer_fn(question, history) -> str
if uploaded_files:  # If at least one file is uploaded
    with st.spinner("Indexing documents..."):
        vs = build_vectorstore_from_files(uploaded_files)
        rag_chain = get_rag_chain(vs)
    st.success("Document upload successfully! Ask your questions below.")

# ---------- Initialize chat history ----------
if "chat_history" not in st.session_state:
    # list of {"role": "user"/"assistant", "content": ...}
    st.session_state.chat_history = []

# ---------- Chat input ----------
question = st.chat_input("Ask your tax question")

# ---------- Handle question with memory ----------
if question:
    # Build history string from previous messages
    history_text = ""
    for msg in st.session_state.chat_history:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    if rag_chain is not None:
        # Use RAG with uploaded documents
        with st.spinner("Thinking with your documents..."):
            answer = rag_chain(question, history=history_text)
    else:
        # Fallback: generic tax answer and ask to upload docs
        llm, fallback_prompt = get_fallback_llm()
        messages = fallback_prompt.format_messages(
            history=history_text,
            question=question,
        )
        with st.spinner("Thinking..."):
            resp = llm.invoke(messages)
            answer = resp.content

    # Save to memory
    st.session_state.chat_history.append({"role": "user", "content": question})
    st.session_state.chat_history.append({"role": "assistant", "content": answer})

# ---------- Display chat history ----------
for msg in st.session_state.chat_history:
    with st.chat_message("user" if msg["role"] == "user" else "assistant"):
        st.markdown(msg["content"])