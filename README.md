# RAG lab

This lab compares keyword and semantic retrieval over fictional community garden documents. It is the retrieval part of a RAG system. Answer generation is a later step.

## Start with keywords

From this directory, run

```bash
python3 rag.py
```

The script splits each file in `docs/` into paragraphs and ranks them by the number of words they share with the question. Press Enter on an empty question to quit.

## Try semantic search

Use Python 3.12 to create an environment and install the dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then compare both methods

```bash
python rag.py --mode compare 'When may I irrigate?'
python rag.py --mode compare
```

The first semantic run downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face. Subsequent runs can use the cached model. Use `--mode semantic` to show only semantic results, or `--mode keyword` for word matching.

## Follow the vectors

The model converts each paragraph and question into a vector of 384 numbers. `SemanticRetriever` encodes the paragraphs once per session. For each question it calculates cosine similarity against the paragraph vectors and returns the two highest scores.

Try `When can I water during a restriction?`, then `When may I irrigate?`. Notice how the keyword scores depend on shared words. Semantic scores measure vector similarity and are not probabilities. This small demo always returns the top two semantic results, even for an unrelated question.
