# PubMed Semantic Search

Semantic search over PubMed using enhanced query expansion, Sentence Transformer embeddings, and FAISS for similarity search.

## Features
- Enhanced query processing: stopwords removal, synonym expansion, MeSH mapping, and boolean structuring
- PubMed retrieval via NCBI E-utilities (esearch + efetch)
- Embedding models via Sentence Transformers (MiniLM, MPNet, Multilingual, BioBERT)
- FAISS inner-product similarity search with L2-normalized vectors
- Streamlit UI with sorting and CSV export

## Requirements
- Python 3.10+
- pip

## Installation
```bash
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```

## Model Selection
Choose the embedding model in the sidebar. Supported:
- sentence-transformers/all-MiniLM-L6-v2
- sentence-transformers/all-mpnet-base-v2
- sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb


git add .
git commit -m "Initial commit: PubMed Semantic Search"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/pubmed-semantic-search.git
git push -u origin main
```
