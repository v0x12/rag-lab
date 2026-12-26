# RAG lab

This lab introduces the retrieval step of retrieval-augmented generation (RAG). It searches a small collection of fictional community garden documents.

## Run locally

Python 3 is the only dependency. From this directory, run

```bash
python3 rag.py
```

Try `When can I water during a restriction?`, then `When may I irrigate?`. Press Enter on an empty question to quit.

You can also pass a question directly.

```bash
python3 rag.py 'Where can I borrow hand tools?'
```

## How it works

The script splits each file in `docs/` into paragraphs. It ranks paragraphs by the number of words they share with the question, after removing common words. Each result includes its source and score.

This version demonstrates retrieval only. It does not yet use a language model to generate an answer. Word matching can miss synonyms such as “irrigate” and “water.”
