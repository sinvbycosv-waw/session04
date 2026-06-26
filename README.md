# 🧠 AI Semantic Search Engine

A simple semantic search engine built using **Sentence Transformers** and **ChromaDB**.

## Features

- Semantic search using sentence embeddings
- ChromaDB vector database
- Returns Top 3 most similar results
- Cosine similarity explorer
- Runs completely offline

## Tech Stack

- Python
- Sentence Transformers
- ChromaDB
- NumPy
- Scikit-learn

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python semantic_search_engine.py
```

## Project Structure

```
session04_assignment/
│
├── main.py
├── requirements.txt
└── README.md
```

## Sample Queries

- How do computers recognize pictures?
- How can AI create artwork?
- What stores vectors for similarity search?
- How do machines learn from experience?
- How do computers understand human language?
## Note

This project uses the free local embedding model
`all-MiniLM-L6-v2`
instead of OpenAI's `text-embedding-3-small`
to avoid API costs.

The semantic search pipeline remains identical:
Sentence → Embedding → ChromaDB → Similarity Search.