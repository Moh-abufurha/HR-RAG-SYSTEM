# HR Policy RAG System

An end-to-end Retrieval-Augmented Generation (RAG) system for answering questions about HR policies using document-grounded information.

The project focuses not only on generating answers, but also on building, validating, evaluating, and improving the retrieval pipeline before sending context to the LLM.

---

## 🎯 Project Overview

The system processes a collection of HR policy documents, extracts and cleans their content, preserves document structure, creates semantic chunks, generates embeddings, retrieves relevant information, reranks the results, and finally generates grounded answers with source references.

The project was designed around one principle:

> **A reliable RAG system should be measured, not assumed to work.**

---

## 🏗️ Architecture

### Offline Indexing Pipeline

```text
HR Policy Documents
        ↓
Data Extraction
        ↓
Data Cleaning
        ↓
Trusted Dataset
        ↓
Document Structure Detection
        ↓
Section Extraction
        ↓
Section Validation
        ↓
Section-Aware Semantic Chunking
        ↓
Chunk Validation & Filtering
        ↓
314 Final Chunks + Metadata
        ↓
BGE Embeddings
        ↓
384-Dimensional Normalized Vectors
        ↓
FAISS Vector Index
```

### Online Query Pipeline

```text
User Question
        ↓
Query Embedding
        ↓
FAISS Retrieval
        ↓
Top-10 Candidates
        ↓
Cross-Encoder Reranker
        ↓
Top-3 Context Chunks
        ↓
Grounded Prompt
        ↓
Llama 3 via Ollama
        ↓
Answer + Source References
```

---

## ✨ Key Features

- HR document extraction and cleaning
- Document structure detection
- Hierarchical section extraction
- Section-aware semantic chunking
- Chunk validation and filtering
- Metadata preservation
- BGE embeddings
- FAISS vector search
- Cross-Encoder reranking
- Retrieval evaluation
- Reranker evaluation
- Grounded answer generation
- Source attribution
- Local LLM inference using Ollama
- REST API using FastAPI
- Swagger API documentation

---

## 📄 Document Processing

Real-world documents do not always follow the same structure.

The HR documents used in this project contained different:

- Heading patterns
- Section numbering systems
- Hierarchies
- Tables
- Formatting styles
- Extraction issues

Instead of applying fixed-size chunking directly to raw text, the pipeline first identifies the document structure and extracts meaningful sections.

Example hierarchy:

```text
V. Benefits

├── V.B Vacation Benefits
│   ├── V.B.1 Eligibility
│   ├── V.B.2 Accrual
│   └── V.B.3 Administration
│
└── V.H Family Leave
    ├── V.H.1 Eligibility
    └── V.H.2 Permissible Uses
```

This allows the chunking process to preserve semantic boundaries.

---

## 🧩 Section-Aware Semantic Chunking

The project uses section-aware chunking instead of blindly splitting documents every fixed number of characters.

Main configuration:

```text
Maximum chunk size: 800 words
Overlap:            80 words
```

The strategy follows:

```text
Section boundary
      ↓
Paragraph boundary
      ↓
Sentence boundary
      ↓
Word-based split as fallback
```

The main principle is:

> **Structure first, size second.**

Small chunks are not automatically removed. A short chunk is preserved when it contains complete and useful standalone information.

---

## 🧹 Chunk Validation

The chunking pipeline includes validation for:

- Missing required fields
- Empty chunk text
- Duplicate chunk IDs
- Duplicate text
- Oversized chunks
- Invalid chunk indexes
- Very small chunks
- Low-value or incomplete content

Initial chunks:

```text
317
```

After validation and filtering:

```text
314 final chunks
```

Examples of excluded content included incomplete text that depended on unreliable tables and low-value template placeholders.

---

## 🏷️ Metadata

Each chunk keeps metadata describing where the information originated.

Example:

```json
{
  "source": "pto-and-leave-policy.pdf",
  "section_id": "2.2",
  "section_title": "PTO Carryover",
  "page_start": 1,
  "page_end": 1
}
```

Metadata allows the system to map retrieved vectors back to their original:

- Document
- Section
- Title
- Page
- Chunk

This enables source-aware answers.

---

## 🧠 Embeddings

Embedding model:

```text
BAAI/bge-small-en-v1.5
```

Each chunk is transformed into a:

```text
384-dimensional vector
```

Embeddings are normalized before indexing.

Validation results:

```text
Chunks              : 314
Embedding rows      : 314
Embedding dimension : 384
Data type           : float32

Average vector norm : 1.000000
Min vector norm     : 1.000000
Max vector norm     : 1.000000
```

---

## 🔎 Vector Search

The project uses **FAISS** for semantic vector retrieval.

At query time:

```text
Question
   ↓
BGE Query Embedding
   ↓
FAISS
   ↓
Top-10 Candidate Chunks
```

The retriever acts as the fast candidate-generation stage.

---

## 📊 Retrieval Evaluation

Instead of validating retrieval using only a few manually tested questions, a content-grounded evaluation dataset was created.

The evaluation measures whether the expected relevant chunk appears in the retrieved results.

### Retrieval Results

| Metric | Result |
|---|---:|
| Hit@1 | 78% |
| Hit@3 | 88% |
| Hit@5 | 94% |
| Hit@10 | 98% |
| MRR | 0.8435 |

The results showed that the retriever was very good at finding relevant information, but ranking could still be improved.

---

## 🔄 Cross-Encoder Reranking

A second-stage reranker was added:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

Instead of comparing independently generated vectors, the Cross-Encoder evaluates each query-document pair directly.

```text
Query + Candidate 1 → Relevance Score
Query + Candidate 2 → Relevance Score
...
Query + Candidate 10 → Relevance Score

                 ↓

          Sort by relevance

                 ↓

              Top 3
```

This combines:

```text
FAISS
= Fast candidate retrieval

Cross-Encoder
= More precise candidate ranking
```

---

## 📈 Reranker Evaluation

The reranker was evaluated using the same evaluation approach rather than assuming it improved the system.

### Before vs After Reranking

| Metric | Before | After |
|---|---:|---:|
| Hit@1 | 78% | **94%** |
| Hit@3 | 88% | **98%** |
| Hit@5 | 94% | **98%** |
| Hit@10 | 98% | **98%** |
| MRR | 0.8435 | **0.9567** |

The biggest improvement was:

```text
Hit@1
78% → 94%
```

This showed that reranking significantly improved the position of the most relevant result.

---

## 🤖 Answer Generation

After reranking, the top 3 chunks are used to construct the final context.

```text
Top 3 Chunks
      ↓
Context Builder
      ↓
Grounded Prompt
      ↓
Llama 3
      ↓
Final Answer
```

The LLM runs locally through **Ollama** using:

```text
llama3:latest
```

The prompt instructs the model to:

- Answer only from retrieved context
- Avoid unsupported assumptions
- Avoid external knowledge
- Report when information is unavailable
- Reference the relevant source
- Handle conflicting sources carefully

---

## 💬 Example

### Question

```text
How many unused PTO days can I carry over?
```

### Answer

```text
You can carry over a maximum of 5 unused PTO days
(40 hours) into the following calendar year.

Any PTO balance exceeding 5 days on December 31
will be forfeited.
```

### Retrieved Source

```text
File:    pto-and-leave-policy.pdf
Section: 2.2
Title:   PTO Carryover
Page:    1
```

The correct section was ranked **#1** by the reranker.

---

## 🌐 FastAPI

The RAG pipeline is exposed through a REST API built with **FastAPI**.

Available endpoints:

### Health Check

```http
GET /health
```

Example response:

```json
{
  "status": "ok",
  "indexed_chunks": 314,
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
  "llm_model": "llama3:latest"
}
```

### Ask a Question

```http
POST /ask
```

Request:

```json
{
  "question": "How many unused PTO days can I carry over?"
}
```

Example response:

```json
{
  "question": "How many unused PTO days can I carry over?",
  "answer": "You can carry over a maximum of 5 unused PTO days (40 hours) into the following calendar year.",
  "sources": [
    {
      "source": "pto-and-leave-policy.pdf",
      "section_id": "2.2",
      "section_title": "PTO Carryover",
      "page_start": 1,
      "page_end": 1
    }
  ]
}
```

---

## 📚 API Documentation

FastAPI automatically provides Swagger documentation.

After starting the API, open:

```text
http://127.0.0.1:8000/docs
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Embedding Framework | Sentence Transformers |
| Vector Search | FAISS |
| Reranker | ms-marco-MiniLM-L-6-v2 |
| LLM | Llama 3 |
| Local LLM Runtime | Ollama |
| API | FastAPI |
| Server | Uvicorn |
| API Documentation | Swagger / OpenAPI |

---

## 🚀 Running the Project

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd hr-policy-rag
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama and pull Llama 3

```bash
ollama pull llama3
```

Verify that the model is available:

```bash
ollama list
```

### 5. Start the API

```bash
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### 6. Open Swagger

```text
http://127.0.0.1:8000/docs
```

---

## 📁 Project Structure

```text
hr-policy-rag/
│
├── src/
│   ├── api.py
│   ├── chunker.py
│   ├── chunk_validator.py
│   ├── final_chunk_filter.py
│   ├── build_embeddings.py
│   ├── test_retrieval.py
│   ├── retrieval_evaluation.py
│   ├── test_reranker.py
│   ├── reranker_evaluation.py
│   └── ...
│
├── data/
│   ├── chunks/
│   ├── embeddings/
│   ├── faiss/
│   └── evaluation/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 💡 Key Lessons

One of the main lessons from this project was that RAG quality depends heavily on everything surrounding the LLM.

A RAG system is not simply:

```text
Chunk → Embed → Retrieve → Generate
```

A more reliable engineering workflow is:

```text
Understand the Data
        ↓
Clean
        ↓
Validate
        ↓
Chunk
        ↓
Embed
        ↓
Retrieve
        ↓
Measure
        ↓
Identify Failure Modes
        ↓
Improve
        ↓
Measure Again
```

Another important lesson was that evaluation itself must be carefully designed.

Ambiguous or poorly generated evaluation questions can make a good retrieval system appear weak. For this reason, the evaluation dataset was grounded in the actual document content.

---

## 🔮 Future Improvements

Possible next steps include:

- End-to-end answer evaluation
- Faithfulness and groundedness metrics
- Answer relevancy evaluation
- RAGAS / DeepEval integration
- Hybrid retrieval (BM25 + dense retrieval)
- Query rewriting
- Production monitoring
- Frontend interface
- Containerized deployment

---

## 📌 Current Status

```text
Document Processing       ✅
Data Cleaning             ✅
Section Extraction        ✅
Semantic Chunking         ✅
Chunk Validation          ✅
Embeddings                ✅
FAISS Retrieval           ✅
Retrieval Evaluation      ✅
Cross-Encoder Reranking   ✅
Reranker Evaluation       ✅
Llama 3 Generation        ✅
Source Attribution        ✅
FastAPI                   ✅
Swagger API               ✅
```

---

## 📊 Final Result

The project demonstrates an evaluated end-to-end RAG pipeline where retrieval improvements were measured quantitatively rather than assumed.

The addition of Cross-Encoder reranking improved:

```text
Hit@1: 78% → 94%
MRR:    0.8435 → 0.9567
```

while maintaining:

```text
Hit@10: 98%
```

This project was built as a hands-on exploration of designing, debugging, evaluating, and improving a practical Retrieval-Augmented Generation system.
