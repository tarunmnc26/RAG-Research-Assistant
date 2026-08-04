<p align="center">
  <img src="assets/banner1.png" width="900">
</p>

## Demo

### Chatbot

<img src="assets/chatbot.png">

### Evaluation

<img src="assets/evaluation.png">

# RAG-Research-Assistant

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-orange)
![Gemini](https://img.shields.io/badge/Google-Gemini-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

> **A production-inspired Retrieval-Augmented Generation (RAG) pipeline for semantic search and question answering over research papers.**

RAG-Research-Assistant is an end-to-end Retrieval-Augmented Generation (RAG) system that enables users to ask natural language questions over a collection of research papers. The system combines dense semantic retrieval using **BAAI BGE embeddings**, **FAISS vector search**, **Maximal Marginal Relevance (MMR)** reranking, **parent context expansion**, and **Gemini** to generate grounded answers with source citations.

Beyond question answering, the project includes an **automated evaluation framework** that generates benchmark datasets from research papers and evaluates retrieval quality using **Recall@K**, **Mean Reciprocal Rank (MRR)**, **Page Hit Rate**, and retrieval latency.

---

## Features

- 📄 Automatic PDF ingestion and text extraction
- ✂️ Recursive document chunking using LangChain
- 🧠 Dense semantic embeddings using **BAAI BGE**
- ⚡ Fast vector search with **FAISS**
- 🎯 Maximal Marginal Relevance (MMR) reranking
- 📚 Parent context expansion for improved answer grounding
- 🤖 Context-aware answer generation using **Gemini**
- ✅ Answer verification against retrieved context
- 📊 Automated benchmark dataset generation
- 📈 Retrieval evaluation using Recall@K, MRR, Page Hit Rate, and latency



## Architecture

```mermaid
flowchart LR

    subgraph Indexing
        A["Research Papers"]
        B["PDF Loader"]
        C["Recursive Chunking"]
        D["BGE Embeddings"]
        E["FAISS Index"]

        A --> B --> C --> D --> E
    end

    subgraph Retrieval
        Q["User Query"]
        QE["Query Embedding"]
        F["FAISS Search"]
        G["MMR Reranking"]
        H["Parent Context Expansion"]
        I["Prompt Builder"]
        J["Gemini"]
        K["Answer Verification"]
        L["Final Response"]

        Q --> QE --> F --> G --> H --> I --> J --> K --> L
    end

    E --> F
```


## Retrieval Pipeline

The retrieval pipeline consists of the following stages:

1. **Document Ingestion**
   - Load research papers from PDF files.
   - Extract page-wise text and metadata.

2. **Chunking**
   - Split documents into overlapping chunks using LangChain's `RecursiveCharacterTextSplitter`.
   - Preserve document name and page number as metadata.

3. **Embedding & Indexing**
   - Generate dense embeddings using **BAAI/bge-base-en-v1.5**.
   - Store embeddings in a **FAISS** vector index for efficient similarity search.

4. **Retrieval**
   - Embed the user query.
   - Retrieve the Top-K most relevant chunks from FAISS.

5. **MMR Reranking**
   - Apply **Maximal Marginal Relevance (MMR)** to improve diversity while maintaining relevance.

6. **Parent Context Expansion**
   - Expand each retrieved chunk with neighboring chunks from the same document to improve answer grounding.

7. **Answer Generation**
   - Build a structured prompt using the expanded context.
   - Generate an answer using **Gemini**.
   - Restrict the model to answer only from the retrieved context.

8. **Verification**
   - Verify whether the generated answer is supported by the retrieved context.
   - Return the answer together with supporting sources.


## Evaluation

ResearchRAG includes an automated evaluation pipeline to measure retrieval quality and system performance.

### Benchmark Dataset Generation

A benchmark dataset is generated automatically from the indexed research papers.

For each document:

- Representative pages are selected automatically.
- Gemini generates high-quality question-answer pairs from the selected pages.
- Each question is annotated with:
  - Source document
  - Source page
  - Difficulty
  - Category

This enables repeatable evaluation without manual labeling.

---

### Evaluation Metrics

The retrieval system is evaluated using the following metrics:

| Metric | Description |
|---------|-------------|
| **Recall@5** | Percentage of queries where the correct source document appears in the retrieved results. |
| **Mean Reciprocal Rank (MRR)** | Measures how highly the correct document is ranked by the retriever. |
| **Page Hit Rate** | Percentage of queries where retrieval reaches the correct page (±1 page tolerance). |
| **Average Retrieval Latency** | Average time required to retrieve relevant context. |

---

### Results

The evaluation was performed on an automatically generated benchmark dataset consisting of **45 questions** from multiple research papers.

| Metric | Score |
|---------|--------:|
| Recall@5 | **97.78%** |
| Mean Reciprocal Rank (MRR) | **0.941** |
| Page Hit Rate | **93.33%** |
| Average Retrieval Latency | **77.69 ms** |

Evaluation results are exported to `results.csv` for further analysis.


## Project Structure

```text
RAG-Research-Assistant/
│
├── data/                     # Research papers
├── index/                    # FAISS index and metadata
├── src/
│   ├── evaluation/
│   │   ├── generate_dataset.py
│   │   ├── evaluate.py
│   │   ├── dataset.json
│   │   └── results.csv
│   │
│   ├── build_index.py
│   ├── chatbot.py
│   ├── config.py
│   ├── embedding.py
│   ├── pdf_loader.py
│   ├── prompt_builder.py
│   ├── retriever.py
│   └── verifier.py
│
├── requirements.txt
├── README.md
└── .env
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<tarunmnc26>/RAG-Research-Assistant.git

cd RAG-Research-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file:

```text
GEMINI_API_KEY=your_api_key_here
```


## Usage

### Build the Vector Index

```bash
python -m src.build_index
```

---

### Start the Chatbot

```bash
python -m src.chatbot
```

Example:

```text
You: What is Retrieval-Augmented Generation?

Bot:
Retrieval-Augmented Generation (RAG) combines dense retrieval
with Large Language Models by retrieving relevant external
knowledge before answer generation.

Sources
------------------------------------------------------------
rag.pdf (Pages 3-5)

Verification
----------------------------------------
✅ Supported
```

---

### Generate Evaluation Dataset

```bash
python -m src.evaluation.generate_dataset
```

---

### Evaluate Retrieval Performance

```bash
python -m src.evaluation.evaluate
```


## Configuration

All configurable parameters are centralized in `src/config.py`.

| Parameter | Description |
|-----------|-------------|
| `EMBEDDING_MODEL` | Sentence embedding model used for indexing and retrieval |
| `LLM_MODEL` | Gemini model used for answer generation |
| `CHUNK_SIZE` | Size of each document chunk |
| `CHUNK_OVERLAP` | Overlap between adjacent chunks |
| `RETRIEVAL_TOP_K` | Initial FAISS retrieval size |
| `MMR_TOP_K` | Number of chunks retained after MMR reranking |
| `MMR_LAMBDA` | Relevance-diversity tradeoff for MMR |
| `SIMILARITY_THRESHOLD` | Minimum similarity score required before answer generation |
| `MIN_PAGE_WORDS` | Minimum words required for page selection during dataset generation |


## Future Improvements

Potential enhancements include:

- Hybrid Retrieval (BM25 + Dense Retrieval)
- Cross-Encoder reranking
- Conversational memory
- Streamlit/Gradio web interface
- Citation highlighting
- Multi-document question answering
- Support for additional document formats
- Automatic hyperparameter tuning


## License

This project is licensed under the MIT License.

