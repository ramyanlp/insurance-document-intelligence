from sklearn.metrics.pairwise import cosine_similarity
import pymupdf
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
print("pymupdf installed successfully")

pdf=pymupdf.open("data/sample_insurance_policy.pdf")
print(len(pdf))
##creating a list of dictionaries, storing name of file, page number and text of each page
pagedata=[]
for i in range(len(pdf)):
    page1=pdf.load_page(i)
    text1=page1.get_text()
    pagedata.append({
        "document_name":"sample_insurance_policy.pdf",
        "pageno":i+1,
        "text":text1
    })
print("number of extracted pages",len(pagedata))

for items in pagedata:
    print("docname",items["document_name"])
    print("page",items["pageno"])
    print("text",items["text"][:200])
    print("*"*50)

##need to chunk the text to capture information easily
#lets define a chunk size and then overlap between chunks
#overlap is defined so that we do not miss contexutal information
def chunk_text(text:str,chunk_size:int=500,overlap:int=100)->list:
    chunks=[]
    step=chunk_size-overlap
    for start in range(0,len(text),step):
        end=start+chunk_size
        chunk=text[start:end]
        chunks.append(chunk)
    return chunks

#getting all the chunks in a list
all_chunks=[]
for i in pagedata:

    page_text=i["text"]
    chunks=chunk_text(page_text,chunk_size=500,overlap=100)
    for chunk in chunks:        
        
        all_chunks.append(
            {
                "document_name":i["document_name"],
                "pageno":i["pageno"],
                "chunktext":chunk   }
        )
'''
all_chunks=[]
for items in pagedata:
    page_text = items["text"]

    chunks = chunk_text(
        page_text,
        chunk_size=500,
        overlap=100
    )

    for chunk in chunks:

        all_chunks.append({
            "document_name": items["document_name"],
            "pageno": items["pageno"],
            "chunktext": chunk
        })
'''
print("Total chunks generated:", len(all_chunks))

# for i, item in enumerate(all_chunks, start=1):

#     print("Chunk ID:", i)
#     print("Document:", item["document_name"])
#     print("Page:", item["pageno"])
#     print("Chunk text:", item["chunktext"][:150])
#     print("-" * 50)


model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-V2")

print("model loaded successfully")


chunktext=[]
for i in all_chunks:
    chunktext.append(i["chunktext"])
chunk_embeddings=model.encode(chunktext,convert_to_numpy=True,normalize_embeddings=True)
print(chunk_embeddings[0])
print("Dimensions",len(chunk_embeddings[0]))
print(chunk_embeddings.shape)

query = "What types of damage are covered by this insurance policy?"

query_embedding = model.encode(
    [query],
    convert_to_numpy=True,
    normalize_embeddings=True
)

#compute query embedding and check similarity scores
print("Query embedding shape:", query_embedding.shape)


similarity_scores = cosine_similarity(
    chunk_embeddings,
    query_embedding
)

print("Similarity scores:")
print(similarity_scores)

print("Shape:", similarity_scores.shape)

similarity_scores = cosine_similarity(
    chunk_embeddings,
    query_embedding
)

print("Similarity scores:")
print(similarity_scores)

print("Shape:", similarity_scores.shape)
#flatten before sorting the scores
similarity_scores = similarity_scores.flatten()

print("Flattened similarity scores:")
print(similarity_scores)

print("Shape:", similarity_scores.shape)

#sort to retreive top 3
ranked_indices = np.argsort(similarity_scores)[::-1]

print("Ranked chunk indices:")
print(ranked_indices)

#retreieve the top 3 chunks
top_k = 3

top_indices = ranked_indices[:top_k]

print("Top 3 chunk indices:")
print(top_indices)


#retrieve the top 3 chunks with metadata
top_results = []

for rank, idx in enumerate(top_indices, start=1):

    result = {
        "rank": rank,
        "document_name": all_chunks[idx]["document_name"],
        "pageno": all_chunks[idx]["pageno"],
        "similarity_score": similarity_scores[idx],
        "chunktext": all_chunks[idx]["chunktext"]
    }

    top_results.append(result)

#display the retrieved results
for result in top_results:

    print("Rank:", result["rank"])
    print("Page:", result["pageno"])
    print("Similarity:", round(result["similarity_score"], 4))
    print("Text:", result["chunktext"])
    print("-" * 80)

#Display as table
import pandas as pd

results_df = pd.DataFrame(top_results)

print(results_df[[
    "rank",
    "pageno",
    "similarity_score",
    "chunktext"
]].to_string(index=False))

#FAISS
print("Embedding shape:", chunk_embeddings.shape)

embedding_dimension = chunk_embeddings.shape[1]

print("Embedding dimension:", embedding_dimension)

#create FAISS index
index = faiss.IndexFlatIP(embedding_dimension)

print("FAISS index created successfully")

#add embeddings to faiss
index.add(chunk_embeddings.astype("float32"))

print("Number of vectors stored:", index.ntotal)

#search using FAISS
query = "What types of damage are covered by this insurance policy?"

query_embedding = model.encode(
    [query],
    convert_to_numpy=True,
    normalize_embeddings=True
)

query_embedding = query_embedding.astype("float32")

top_k = 3

distances, indices = index.search(
    query_embedding,
    top_k
)

print("FAISS similarity scores:")
print(distances)

print("Retrieved chunk indices:")
print(indices)

#connecting the faiss results to the original data
faiss_results = []

for rank in range(top_k):

    idx = indices[0][rank]

    result = {
        "rank": rank + 1,
        "document_name": all_chunks[idx]["document_name"],
        "pageno": all_chunks[idx]["pageno"],
        "similarity_score": distances[0][rank],
        "chunktext": all_chunks[idx]["chunktext"]
    }

    faiss_results.append(result)

for result in faiss_results:

    print("Rank:", result["rank"])
    print("Page:", result["pageno"])
    print("Similarity:", round(float(result["similarity_score"]), 4))
    print("Text:", result["chunktext"])
    print("-" * 80)

#saving the faiss index
import os

os.makedirs("saved_index", exist_ok=True)

faiss.write_index(
    index,
    "saved_index/insurance_policy.index"
)

print("FAISS index saved successfully")

#saving the chunks
import json

with open(
    "saved_index/insurance_chunks.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        all_chunks,
        file,
        ensure_ascii=False,
        indent=4
    )

print("Chunk metadata saved successfully")


from google import genai
from dotenv import load_dotenv
import os

project_folder = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

env_path = os.path.join(project_folder, ".env")

load_dotenv(dotenv_path=env_path, override=True)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found")

client = genai.Client(api_key=api_key)

print("Gemini client initialized successfully")


response = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input="Explain Retrieval Augmented Generation in two sentences."
)

print(response.output_text)

def retrieve_chunks(query, top_k=3):

    # Convert question into embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = query_embedding.astype("float32")

    # Retrieve relevant chunks using FAISS
    distances, indices = index.search(
        query_embedding,
        top_k
    )

    retrieved_chunks = []

    for rank in range(top_k):

        idx = indices[0][rank]

        if idx == -1:
            continue

        result = {
            "rank": rank + 1,
            "document_name": all_chunks[idx]["document_name"],
            "pageno": all_chunks[idx]["pageno"],
            "similarity_score": float(distances[0][rank]),
            "chunktext": all_chunks[idx]["chunktext"]
        }

        retrieved_chunks.append(result)

    return retrieved_chunks

def generate_answer(query, retrieved_chunks):

    # Prepare context from retrieved chunks
    context = ""

    for item in retrieved_chunks:

        context += (
            "\nPage: " + str(item["pageno"]) +
            "\nPolicy text: " + item["chunktext"] +
            "\n"
        )

    # Construct the prompt
    prompt = f"""
    You are an insurance policy document assistant.

    Answer the question using only the supplied policy context.

    Instructions:
    1. Do not invent policy information.
    2. Explain coverage conditions and exclusions.
    3. If the context does not contain the answer,
       say that there is insufficient information.
    4. Mention the page numbers supporting your answer.
    5. Do not treat information from outside the policy
       as part of the policy.

    POLICY CONTEXT:
    {context}

    USER QUESTION:
    {query}

    Provide a clear answer with source page references.
    """

    # Generate answer using Gemini
    response = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt
    )

    return response.output_text


def rag_pipeline(query):

    # Step 1: Retrieve relevant chunks
    retrieved_chunks = retrieve_chunks(
        query,
        top_k=3
    )

    # Step 2: Generate answer
    answer = generate_answer(
        query,
        retrieved_chunks
    )

    # Step 3: Display answer
    print("\nUSER QUESTION:")
    print(query)

    print("\nGENERATED ANSWER:")
    print(answer)

    print("\nRETRIEVED SOURCES:")

    for item in retrieved_chunks:

        print("Page:", item["pageno"])

        print(
            "Similarity:",
            round(item["similarity_score"], 4)
        )

        print("-" * 50)

    return answer

query = "Does this insurance policy cover accidental damage?"

answer = rag_pipeline(query)

rag_pipeline("Does the policy cover flood damage?")

rag_pipeline("What is the deductible for each covered claim?")

rag_pipeline("Does the policy cover theft of permanently installed fixtures?")