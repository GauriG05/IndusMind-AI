"""EXPERIMENTAL smoke script for Qwen/Qwen3-Embedding-0.6B prototype.

NOTE: BGE-M3 is the finalized embedding model for IndusMind AI.
Run manually from the repository root:
    .\\.venv\\Scripts\\python.exe experiments/embedding_prototype/test_embeddings.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.embedding_prototype.embedding_model import generate_embeddings


def main() -> None:
    sentences = [
        "The industrial pump is overheating.",
        "The motor temperature is rising abnormally.",
        "The employee is eating lunch.",
    ]
    embeddings = generate_embeddings(sentences)
    print("Number of embeddings:", len(embeddings))
    print("Vector dimensions:", embeddings.shape[1])
    print("\nFirst 5 values:")
    print(embeddings[0][:5])


if __name__ == "__main__":
    main()
