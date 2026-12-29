
import streamlit as st
import pymupdf
import faiss
import numpy as np
import os

from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Insurance Document Intelligence",
    page_icon="📄",
    layout="wide"
)

st.title("Insurance Document Intelligence")

st.write(
    "Upload an insurance policy and ask questions "
    "to receive answers supported by document evidence."
)


# =====================================================
# 2. INITIALISE GEMINI
# =====================================================

project_folder = os.path.dirname(os.path.abspath(__file__))

env_path = os.path.join(project_folder, ".env")

load_dotenv(env_path)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)


# =====================================================
# 3. LOAD SENTENCE TRANSFORMER
# =====================================================

@st.cache_resource
def load_model():

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    return model


model = load_model()


# =====================================================
# 4. TEXT CHUNKING
# =====================================================

def chunk_text(text, chunk_size=500, overlap=100):

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(text), step):

        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

    return chunks


# =====================================================
# 5. PDF EXTRACTION AND FAISS INDEXING
# =====================================================

def process_pdf(uploaded_file):

    pdf_bytes = uploaded_file.getvalue()

    pdf = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    all_chunks = []

    for page_number in range(len(pdf)):

        page = pdf.load_page(page_number)

        page_text = page.get_text()

        chunks = chunk_text(
            page_text,
            chunk_size=500,
            overlap=100
        )

        for chunk in chunks:

            all_chunks.append({
                "document_name": uploaded_file.name,
                "pageno": page_number + 1,
                "chunktext": chunk
            })

    pdf.close()

    if not all_chunks:
        raise ValueError(
            "No extractable text was found in this PDF."
        )

    # Generate embeddings
    chunk_texts = []

    for item in all_chunks:
        chunk_texts.append(item["chunktext"])

    chunk_embeddings = model.encode(
        chunk_texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Create FAISS index
    embedding_dimension = chunk_embeddings.shape[1]

    index = faiss.IndexFlatIP(embedding_dimension)

    index.add(
        chunk_embeddings.astype("float32")
    )

    return index, all_chunks


# =====================================================
# 6. RETRIEVE RELEVANT CHUNKS
# =====================================================

def retrieve_chunks(query, index, all_chunks, top_k=3):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = query_embedding.astype("float32")

    actual_top_k = min(top_k, index.ntotal)

    distances, indices = index.search(
        query_embedding,
        actual_top_k
    )

    retrieved_chunks = []

    similarity_threshold = 0.40

    for rank in range(actual_top_k):

        idx = indices[0][rank]

        if idx == -1:
            continue

        if distances[0][rank] < similarity_threshold:
            continue

        result = {
            "rank": rank + 1,
            "pageno": all_chunks[idx]["pageno"],
            "similarity_score": float(distances[0][rank]),
            "chunktext": all_chunks[idx]["chunktext"]
        }

        retrieved_chunks.append(result)

    return retrieved_chunks


# =====================================================
# 7. GENERATE ANSWER USING GEMINI
# =====================================================

def generate_answer(query, retrieved_chunks):

    if not retrieved_chunks:

        return (
            "I could not find sufficiently relevant "
            "information in the uploaded policy to "
            "answer this question."
        )

    context = ""

    for item in retrieved_chunks:

        context += (
            "\nPage: " + str(item["pageno"]) +
            "\nPolicy text: " + item["chunktext"] +
            "\n"
        )

    prompt = f"""
    You are an insurance policy document assistant.

    Answer the user's question using only the
    supplied insurance policy context.

    Instructions:

    1. Do not invent information.
    2. Explain relevant coverage conditions.
    3. Identify applicable exclusions.
    4. If the information is insufficient,
       clearly state that.
    5. Mention supporting page numbers.
    6. Do not assume that something is covered
       unless the policy context supports it.

    POLICY CONTEXT:
    {context}

    USER QUESTION:
    {query}

    Provide a clear and structured answer.
    """

    response = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
        store=False
    )

    return response.output_text


# =====================================================
# 8. PDF UPLOAD INTERFACE
# =====================================================

st.subheader("Upload Insurance Policy")

uploaded_file = st.file_uploader(
    "Choose an insurance PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Process PDF"):

        try:

            with st.spinner(
                "Extracting text and creating FAISS index..."
            ):

                index, all_chunks = process_pdf(uploaded_file)

                st.session_state["index"] = index

                st.session_state["all_chunks"] = all_chunks

                st.session_state["processed_file"] = uploaded_file.name

                st.session_state["chat_history"] = []

            st.success("PDF processed successfully!")

            st.write(
                "Total chunks generated:",
                len(all_chunks)
            )

            st.write(
                "Vectors stored in FAISS:",
                index.ntotal
            )

        except Exception as error:

            st.error(f"PDF processing failed: {error}")


# =====================================================
# 9. QUESTION-ANSWERING INTERFACE
# =====================================================

st.divider()

st.subheader("Ask Questions About Your Policy")

if "index" not in st.session_state:

    st.info("Please upload and process a PDF before asking questions.")

else:

    st.success(
        "Currently loaded document: "
        + st.session_state["processed_file"]
    )

    query = st.text_input(
        "Enter your question",
        placeholder="Does this policy cover flood damage?"
    )

    if st.button("Get Answer"):

        if not query.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner(
                    "Retrieving information and generating answer..."
                ):

                    retrieved_chunks = retrieve_chunks(
                        query,
                        st.session_state["index"],
                        st.session_state["all_chunks"]
                    )

                    answer = generate_answer(
                        query,
                        retrieved_chunks
                    )

                st.subheader("Generated Answer")

                st.write(answer)

                if retrieved_chunks:

                    st.subheader("Supporting Evidence")

                    for item in retrieved_chunks:

                        with st.expander(
                            f"Page {item['pageno']} | "
                            f"Similarity: {item['similarity_score']:.4f}"
                        ):

                            st.write(item["chunktext"])

            except Exception as error:

                st.error(f"An error occurred: {error}")
