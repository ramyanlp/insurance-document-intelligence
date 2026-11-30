
import json
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


# Load evaluation questions
with open(
    "evaluation_questions.json",
    "r",
    encoding="utf-8"
) as file:

    evaluation_data = json.load(file)


# Load saved FAISS index
index = faiss.read_index(
    "saved_index/insurance_policy.index"
)


# Load chunk metadata
with open(
    "saved_index/insurance_chunks.json",
    "r",
    encoding="utf-8"
) as file:

    all_chunks = json.load(file)


# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Evaluation

total_precision = 0
total_recall = 0

for test_number, test in enumerate(evaluation_data, start=1):

    query = test["question"]
    expected_pages = set(test["expected_pages"])

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    distances, indices = index.search(
        query_embedding,
        3
    )

    retrieved_pages = []

    for idx in indices[0]:

        if idx != -1:
            retrieved_pages.append(
                all_chunks[idx]["pageno"]
            )

    retrieved_page_set = set(retrieved_pages)

    relevant_count = sum(
        1 for page in retrieved_pages
        if page in expected_pages
    )

    precision = relevant_count / len(retrieved_pages)

    recall = len(
        retrieved_page_set.intersection(expected_pages)
    ) / len(expected_pages)

    total_precision += precision
    total_recall += recall

    print("\nQuestion:", query)
    print("Retrieved pages:", retrieved_pages)
    print("Precision@3:", round(precision, 3))
    print("Page Recall:", round(recall, 3))


mean_precision = total_precision / len(evaluation_data)
mean_recall = total_recall / len(evaluation_data)

print("\nFINAL EVALUATION")
print("Mean Precision@3:", round(mean_precision, 3))
print("Mean Page Recall:", round(mean_recall, 3))

