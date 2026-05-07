import os
import streamlit as st
import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI


# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 YouTube RAG Chatbot")

# =========================
# YOUTUBE VIDEO
# =========================

# Replace with your own YouTube video link
youtube_url = "https://www.youtube.com/watch?v=i9SUnjWxrv0"

st.subheader("📺 Watch the Video")

st.video(youtube_url)

# =========================
# LOAD API KEY
# =========================
# api_key = "AIzaSyBOen0vCLnpJfueyf5edyVTGsfjYeuIa_I"

api_key =os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("Google API key not found.")
    st.stop()

# =========================
# LOAD EMBEDDINGS
# =========================
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embeddings = load_embeddings()

# =========================
# LOAD VECTORSTORE
# =========================
@st.cache_resource
def load_vectorstore():
    return FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

db = load_vectorstore()

# =========================
# GEMINI MODEL
# =========================
llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0.3,
    convert_system_message_to_human=True
)

# =========================
# CREATE QA CHAIN
# =========================
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=db.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True
)

# =========================
# CHAT INPUT
# =========================
query = st.text_input(
    "Ask something about the video:"
)

# =========================
# GET ANSWER
# =========================
if query:

    with st.spinner("Thinking..."):

        result = qa.invoke({"query": query})

        st.subheader("🤖 Answer")
        st.write(result["result"])

        # with st.expander("📚 Retrieved Context"):

        #     for i, doc in enumerate(result["source_documents"]):

        #         st.markdown(f"### Chunk {i+1}")
        #         st.write(doc.page_content[:500])
        #         st.divider()
        