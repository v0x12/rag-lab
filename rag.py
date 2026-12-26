"""A small RAG lab: first retrieve relevant passages from local documents."""

from pathlib import Path
import re
import sys

DOCS = Path(__file__).parent / "docs"
STOP_WORDS = {"a", "an", "the", "is", "are", "do", "does", "can", "i", "my", "to", "of", "in", "for", "on", "at", "when", "what", "how", "where", "from", "and"}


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


def show_results(question, chunks):
    results = retrieve(question, chunks)
    if not results:
        print("No matching passages found.")
    for score, source, passage in results:
        print(f"\n[{source} | matching words: {score}]\n{passage}")


if __name__ == "__main__":
    chunks = load_chunks()
    if len(sys.argv) > 1:
        show_results(" ".join(sys.argv[1:]), chunks)
    else:
        print("Ask about the garden. Press Enter to quit.")
        while question := input("\nQuestion: ").strip():
            show_results(question, chunks)
