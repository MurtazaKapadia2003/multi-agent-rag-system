import streamlit as st
import requests

st.set_page_config(
    page_title="Multi-Agent RAG System",
    page_icon="🤖",
    layout="wide"
)

API_URL = "http://localhost:8000"

st.title("🤖 Multi-Agent RAG System")
st.markdown("---")

with st.sidebar:
    st.header("📁 Document Management")
    
    uploaded_file = st.file_uploader("Upload Document", type=["pdf", "txt"])
    
    if uploaded_file is not None:
        if st.button("Upload Document"):
            with st.spinner("Uploading..."):
                files = {"file": uploaded_file}
                try:
                    response = requests.post(f"{API_URL}/upload", files=files)
                    if response.status_code == 200:
                        st.success(f"Uploaded: {uploaded_file.name}")
                        st.info(f"Chunks added: {response.json()['chunks_added']}")
                    else:
                        st.error("Upload failed")
                except:
                    st.error("Backend not running. Start backend first!")
    
    st.markdown("---")
    
    if st.button("Refresh Document List"):
        try:
            response = requests.get(f"{API_URL}/documents")
            if response.status_code == 200:
                docs = response.json()["documents"]
                if docs:
                    st.write("*Documents:*")
                    for doc in docs:
                        st.write(f"📄 {doc}")
                else:
                    st.info("No documents uploaded")
        except:
            st.error("Backend not running")
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This system uses:
    - *5 Specialized Agents*
    - *RAG* for document retrieval
    - *Web Search* for real-time information
    """)

st.header("💬 Ask Anything")

query = st.text_area("Enter your question:", height=100)

col1, col2 = st.columns(2)
with col1:
    use_web = st.checkbox("🌐 Use Web Search", value=True)
with col2:
    use_documents = st.checkbox("📚 Use Uploaded Documents", value=True)

if st.button("🚀 Process", type="primary"):
    if not query:
        st.warning("Please enter a query")
    else:
        with st.spinner("Processing..."):
            payload = {
                "query": query,
                "use_web": use_web,
                "use_documents": use_documents
            }
            try:
                response = requests.post(f"{API_URL}/query", json=payload)
                
                if response.status_code == 200:
                    result = response.json()
                    
                    st.markdown("### Final Output")
                    st.markdown(result.get("final_content", "No content generated"))
                    
                    with st.expander("View Details"):
                        st.json(result)
                else:
                    st.error(f"Error: {response.status_code}")
            except Exception as e:
                st.error(f"Error: {e}")

st.markdown("---")
st.markdown("Powered by Groq and LangGraph")