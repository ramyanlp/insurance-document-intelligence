# Insurance Document Intelligence Using Retrieval-Augmented Generation (RAG)

## Project Overview

Insurance Document Intelligence is a document question-answering application built using Retrieval-Augmented Generation (RAG). It allows users to upload insurance policy PDFs and ask natural-language questions about policy coverage, exclusions, deductibles, and limits.

The system retrieves relevant document passages using semantic embeddings and FAISS vector search, then uses Google's Gemini model to generate answers grounded in the retrieved policy content.

## Key Features

- Upload insurance policy PDF documents.
- Extract and process PDF text.
- Split documents into overlapping text chunks.
- Generate semantic embeddings using Sentence Transformers.
- Retrieve relevant passages using FAISS similarity search.
- Generate context-grounded responses using Gemini.
- Display supporting evidence and page references.
- Evaluate retrieval performance using predefined questions.

## System Architecture

1. **Document Processing:** Extract text from uploaded PDF documents using PyMuPDF.
2. **Text Chunking:** Divide extracted text into overlapping chunks while retaining page metadata.
3. **Embedding Generation:** Convert text chunks into 384-dimensional embeddings using `all-MiniLM-L6-v2`.
4. **Vector Retrieval:** Use FAISS `IndexFlatIP` with normalized embeddings for similarity-based retrieval.
5. **Answer Generation:** Pass retrieved passages to Gemini 3.5 Flash-Lite to generate answers grounded in the document.
6. **User Interface:** Provide an interactive application using Streamlit.

## Technology Stack

- Python
- PyMuPDF
- Sentence Transformers
- all-MiniLM-L6-v2
- FAISS
- NumPy
- Scikit-learn
- Google Gemini API
- Streamlit

## Project Structure

```text
insurance-document-intelligence/
│
├── app.py
├── requirements.txt
├── README.md
├── .env
├── .gitignore
│
├── data/
│   └── sample_insurance_policy.pdf
│
├── saved_index/
│   ├── insurance_policy.index
│   └── insurance_chunks.json
│
├── evaluation_questions.json
│
└── src/
    ├── insurancepdf_retrieval.py
    └── evaluate_rag.py
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_PRIVATE_REPOSITORY_URL
cd insurance-document-intelligence
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Configure the Gemini API key

Create a `.env` file in the project root:

```text
GEMINI_API_KEY=your_api_key_here
```

Do not commit your API key to GitHub.

### 4. Run the application

```bash
python -m streamlit run app.py
```

Open the local Streamlit URL displayed in the terminal.

## Retrieval Evaluation

The initial evaluation used five predefined questions against a synthetic insurance policy document.

| Metric | Result |
|---|---:|
| Mean Precision@3 | 0.80 |
| Mean Page Recall | 1.00 |
| Evaluation Questions | 5 |

The evaluation indicates that all expected relevant pages were retrieved for the five test questions.

These are preliminary retrieval results from a small synthetic dataset, not a measure of general-purpose answer accuracy.

## Limitations

- Evaluation currently uses a small synthetic insurance policy dataset.
- Retrieval performance requires validation on a larger collection of real-world or appropriately licensed policy documents.
- Answer quality depends on the relevance and completeness of retrieved passages.
- The current application processes one uploaded PDF at a time.

## Future Enhancements

- Multi-document retrieval.
- Advanced reranking of retrieved passages.
- Improved retrieval evaluation using larger datasets.
- Answer faithfulness and citation evaluation.
- Support for additional document formats.

## Security

API credentials are stored locally in environment variables and should never be committed to the repository. The included sample policy is synthetic and contains no real customer information.