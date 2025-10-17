import streamlit as st
import fitz  # PyMuPDF
import faiss
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import tempfile
import os
import textwrap

# ------------------------------
# CONFIGURATION
# ------------------------------
st.set_page_config(page_title="📘 StudyMate - AI Academic Assistant", layout="wide")
st.title("📘 StudyMate – Your AI-Powered Study Partner")

st.markdown("""
Welcome to **StudyMate**!  
Upload one or more academic PDFs (like lecture notes, textbooks, or research papers),  
and ask **natural-language questions** to get contextual, referenced answers.
""")

# ------------------------------
# INITIALIZE MODELS
# ------------------------------
@st.cache_resource
def load_models():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    llm_name = "ibm-granite/granite-3.2-2b-instruct"  # Hugging Face model
    tokenizer = AutoTokenizer.from_pretrained(llm_name)
    model = AutoModelForCausalLM.from_pretrained(
        llm_name, torch_dtype=torch.float16, device_map="auto"
    )
    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=350,
        temperature=0.3,
        top_p=0.9
    )
    return embedder, generator

embedder, generator = load_models()


# ------------------------------
# PDF TEXT EXTRACTION
# ------------------------------
def extract_text_from_pdfs(uploaded_files):
    texts = []
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        doc = fitz.open(tmp_path)
        pdf_text = ""
        for page in doc:
            pdf_text += page.get_text("text") + "\n"
        texts.append(pdf_text)
        doc.close()
        os.remove(tmp_path)
    return texts


# ------------------------------
# CHUNKING FUNCTION
# ------------------------------
def chunk_text(text, chunk_size=500):
    sentences = text.split(". ")
    chunks, current_chunk = [], []
    current_length = 0

    for sentence in sentences:
        if current_length + len(sentence.split()) > chunk_size:
            chunks.append(". ".join(current_chunk))
            current_chunk = []
            current_length = 0
        current_chunk.append(sentence)
        current_length += len(sentence.split())

    if current_chunk:
        chunks.append(". ".join(current_chunk))

    return chunks


# ------------------------------
# BUILD VECTOR STORE
# ------------------------------
def build_faiss_index(chunks):
    embeddings = embedder.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, embeddings


# ------------------------------
# SEMANTIC SEARCH
# ------------------------------
def retrieve_relevant_chunks(question, chunks, index, top_k=3):
    q_emb = embedder.encode([question], convert_to_numpy=True)
    distances, indices = index.search(q_emb, top_k)
    results = [chunks[i] for i in indices[0]]
    return results


# ------------------------------
# ANSWER GENERATION
# ------------------------------
def generate_answer(question, context):
    prompt = f"""You are StudyMate, an AI academic assistant. Use the following context to answer:

Context:
{textwrap.shorten(context, 2000)}

Question: {question}

Provide a concise, well-grounded answer using only the provided context.
If the answer is not found, say "I'm not sure based on the uploaded materials."
Answer:"""

    response = generator(prompt)[0]['generated_text']
    return response[len(prompt):].strip()


# ------------------------------
# UI - PDF UPLOAD AND Q&A
# ------------------------------
uploaded_files = st.file_uploader(
    "📂 Upload your academic PDFs", type=["pdf"], accept_multiple_files=True
)

if uploaded_files:
    st.success(f"{len(uploaded_files)} file(s) uploaded successfully!")
    all_texts = extract_text_from_pdfs(uploaded_files)
    all_chunks = []
    for text in all_texts:
        all_chunks.extend(chunk_text(text))
    st.info(f"✅ Extracted and chunked {len(all_chunks)} text segments.")
    index, embeddings = build_faiss_index(all_chunks)

    # Question input
    user_question = st.text_input("💬 Ask a question from your study material:")
    if user_question:
        with st.spinner("🔍 Retrieving relevant information..."):
            results = retrieve_relevant_chunks(user_question, all_chunks, index)
            context = "\n\n".join(results)

        with st.spinner("🤖 Generating answer using IBM Granite model..."):
            answer = generate_answer(user_question, context)

        st.subheader("📚 Answer:")
        st.write(answer)

        with st.expander("🔎 View Referenced Context"):
            st.write(context)

else:
    st.info("Please upload one or more PDF files to start.")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit, FAISS, and IBM Granite LLM.")
