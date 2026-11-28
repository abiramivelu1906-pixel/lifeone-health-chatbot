
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai

st.set_page_config(
    page_title="LifeOne Health",
    page_icon="🏥"
)

st.title("🏥 LifeOne Health")
st.write("Welcome! Ask me anything about our hospital.")

# Load embedding model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

# Connect to ChromaDB
client_db = chromadb.PersistentClient(
    path="LifeOneHealth/chroma_db"
)

collection = client_db.get_collection("lifeone_health")

# Connect to Gemini
client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"]
)

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask your hospital question...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.write(question)

    query_embedding = embedding_model.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    context = "\n".join(results["documents"][0])

    prompt = f"""
    You are LifeOne Health Hospital's assistant.
    Answer using only this hospital information:

    {context}

    Question: {question}

    Do not diagnose diseases or prescribe medicines.
    If information is unavailable, say so.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    answer = response.text

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    with st.chat_message("assistant"):
        st.write(answer)
