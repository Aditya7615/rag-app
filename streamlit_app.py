import streamlit as st
import requests
import json
from datetime import datetime

API_BASE = "http://localhost:8000/api/v1"

st.set_page_config(page_title="RAG App", page_icon="📚", layout="wide")

st.title("📚 RAG Document Assistant")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = []

def refresh_documents():
    try:
        r = requests.get(f"{API_BASE}/documents")
        if r.status_code == 200:
            st.session_state.uploaded_docs = r.json()
    except Exception:
        pass

# Sidebar - Document Upload
with st.sidebar:
    st.header("📄 Document Upload")
    
    upload_method = st.radio("Method", ["Upload File", "Paste Text", "URL"])
    
    if upload_method == "Upload File":
        uploaded_file = st.file_uploader("Choose a file", type=["pdf", "txt", "md", "docx"])
        if uploaded_file and st.button("Ingest File"):
            with st.spinner("Processing..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                try:
                    r = requests.post(f"{API_BASE}/ingest/file", files=files)
                    if r.status_code == 200:
                        result = r.json()
                        st.success(f"Ingested! Chunks: {result.get('chunks_created', 'N/A')}")
                        st.session_state.last_uploaded = {
                            "document_id": result.get("document_id"),
                            "filename": uploaded_file.name,
                            "chunks": result.get("chunks_created"),
                            "status": result.get("status")
                        }
                        refresh_documents()
                    else:
                        st.error(f"Error: {r.text}")
                except Exception as e:
                    st.error(f"Connection error: {e}")
    
    elif upload_method == "Paste Text":
        text_content = st.text_area("Paste your text", height=200)
        title = st.text_input("Title (optional)")
        if text_content and st.button("Ingest Text"):
            with st.spinner("Processing..."):
                try:
                    r = requests.post(f"{API_BASE}/ingest", json={
                        "source": "text",
                        "content": text_content,
                        "metadata": {"title": title} if title else {}
                    })
                    if r.status_code == 200:
                        result = r.json()
                        st.success(f"Ingested! Chunks: {result.get('chunks_created', 'N/A')}")
                        st.session_state.last_uploaded = {
                            "document_id": result.get("document_id"),
                            "filename": title or "Pasted Text",
                            "chunks": result.get("chunks_created"),
                            "status": result.get("status")
                        }
                        refresh_documents()
                    else:
                        st.error(f"Error: {r.text}")
                except Exception as e:
                    st.error(f"Connection error: {e}")
    
    elif upload_method == "URL":
        url = st.text_input("Enter URL")
        if url and st.button("Ingest URL"):
            with st.spinner("Processing..."):
                try:
                    r = requests.post(f"{API_BASE}/ingest", json={
                        "source": "url",
                        "url": url,
                        "metadata": {}
                    })
                    if r.status_code == 200:
                        result = r.json()
                        st.success(f"Ingested! Chunks: {result.get('chunks_created', 'N/A')}")
                        st.session_state.last_uploaded = {
                            "document_id": result.get("document_id"),
                            "filename": url,
                            "chunks": result.get("chunks_created"),
                            "status": result.get("status")
                        }
                        refresh_documents()
                    else:
                        st.error(f"Error: {r.text}")
                except Exception as e:
                    st.error(f"Connection error: {e}")
    
    st.divider()
    
    # Show last uploaded document with save/delete options
    if "last_uploaded" in st.session_state:
        st.subheader("📋 Last Uploaded")
        doc = st.session_state.last_uploaded
        st.write(f"**File:** {doc['filename']}")
        st.write(f"**Chunks:** {doc['chunks']}")
        st.write(f"**Status:** {doc['status']}")
        st.write(f"**Document ID:** {doc['document_id'][:12]}...")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Save", key="save_doc"):
                st.success("Document saved!")
        with col2:
            if st.button("🗑️ Delete", key="delete_doc"):
                try:
                    r = requests.delete(f"{API_BASE}/documents/{doc['document_id']}")
                    if r.status_code == 200:
                        st.success("Document deleted!")
                        del st.session_state.last_uploaded
                        refresh_documents()
                        st.rerun()
                    else:
                        st.error(f"Error: {r.text}")
                except Exception as e:
                    st.error(f"Connection error: {e}")
    
    st.divider()
    
    # List all documents
    st.subheader("📚 Uploaded Documents")
    if st.button("🔄 Refresh"):
        refresh_documents()
        st.rerun()
    
    if st.session_state.uploaded_docs:
        for doc in st.session_state.uploaded_docs:
            with st.expander(f"📄 {doc.get('title', 'Unknown')} ({doc.get('chunks', 0)} chunks)"):
                st.write(f"**Source:** {doc.get('source', 'unknown')}")
                st.write(f"**Document ID:** {doc['document_id'][:12]}...")
                if doc.get('created_at'):
                    st.write(f"**Created:** {doc['created_at']}")
                if st.button("🗑️ Delete", key=f"del_{doc['document_id']}"):
                    try:
                        r = requests.delete(f"{API_BASE}/documents/{doc['document_id']}")
                        if r.status_code == 200:
                            st.success("Deleted!")
                            refresh_documents()
                            st.rerun()
                        else:
                            st.error(f"Error: {r.text}")
                    except Exception as e:
                        st.error(f"Connection error: {e}")
    else:
        st.caption("No documents uploaded yet")

# Main Chat Interface
st.header("💬 Ask Questions")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📖 Sources"):
                for src in msg["sources"]:
                    st.caption(f"**{src.get('metadata', {}).get('title', 'Unknown')}** (score: {src.get('score', 0):.3f})")
                    st.text(src.get('content', '')[:300] + "...")

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                r = requests.post(f"{API_BASE}/query", json={
                    "question": prompt,
                    "top_k": 5
                })
                if r.status_code == 200:
                    data = r.json()
                    answer = data.get("answer", "No answer generated")
                    sources = data.get("sources", [])
                    
                    st.markdown(answer)
                    
                    if sources:
                        with st.expander("📖 Sources"):
                            for src in sources:
                                st.caption(f"**{src.get('metadata', {}).get('title', 'Unknown')}** (score: {src.get('score', 0):.3f})")
                                st.text(src.get('content', '')[:300] + "...")
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                else:
                    st.error(f"Error: {r.text}")
            except Exception as e:
                st.error(f"Connection error: {e}")

# Clear chat
if st.session_state.messages:
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()