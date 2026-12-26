"""A small RAG lab comparing keyword and semantic retrieval."""

import argparse
from pathlib import Path
import re

DOCS = Path(__file__).parent / "docs"
STOP_WORDS = {"a", "an", "the", "is", "are", "do", "does", "can", "i", "my", "to", "of", "in", "for", "on", "at", "when", "what", "how", "where", "from", "and"}
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP_WORDS


def load_chunks():
    chunks = []
    for path in sorted(DOCS.glob("*.txt")):
        for number, paragraph in enumerate(path.read_text().split("\n\n"), 1):
            if paragraph.strip():
                chunks.append((f"{path.name} paragraph {number}", paragraph.strip()))
    return chunks


def retrieve(question, chunks, k=2):
    query_words = words(question)
    scored = [(len(query_words & words(passage)), source, passage)
              for source, passage in chunks]
    return sorted((item for item in scored if item[0] > 0),
                  key=lambda item: item[0], reverse=True)[:k]


class SemanticRetriever:
    def __init__(self, chunks):
        # Keep keyword search dependency free by importing only when needed.
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise SystemExit("Install dependencies with: python -m pip install -r requirements.txt") from exc

        self.chunks = chunks
        self.model = SentenceTransformer(MODEL_NAME)
        self.vectors = self.model.encode(
            [passage for _, passage in chunks], normalize_embeddings=True
        )

    def retrieve(self, question, k=2):
        query_vector = self.model.encode(question, normalize_embeddings=True)
        # The dot product of unit vectors is cosine similarity.
        scores = self.vectors @ query_vector
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(float(scores[i]), *self.chunks[i]) for i in ranked]


def show_results(question, chunks, mode, semantic):
    if mode in ("keyword", "compare"):
        print("\nKeyword search")
        results = retrieve(question, chunks)
        if not results:
            print("No matching passages found.")
        for score, source, passage in results:
            print(f"\n[{source} | matching words: {score}]\n{passage}")
    if mode in ("semantic", "compare"):
        print("\nSemantic search")
        for score, source, passage in semantic.retrieve(question):
            print(f"\n[{source} | cosine similarity: {score:.3f}]\n{passage}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("keyword", "semantic", "compare"), default="keyword")
    parser.add_argument("question", nargs="*", help="Question to ask, or omit for interactive mode")
    args = parser.parse_args()
    chunks = load_chunks()
    if not chunks:
        parser.error("No passages found in docs/*.txt")
    semantic = SemanticRetriever(chunks) if args.mode != "keyword" else None
    if args.question:
        show_results(" ".join(args.question), chunks, args.mode, semantic)
    else:
        print("Ask about the garden. Press Enter to quit.")
        while question := input("\nQuestion: ").strip():
            show_results(question, chunks, args.mode, semantic)
