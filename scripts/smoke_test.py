#!/usr/bin/env python3
"""Offline smoke test for AI StudyMate (no LM Studio required)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.pdf_reader import EmptyPDFError, PageText, chunk_pages
from modules.retriever import DocumentRetriever
from modules import llm_client
import config


def main() -> int:
    print(f"model={config.MODEL_ID}")
    print(f"base_url={config.LM_STUDIO_BASE_URL}")

    try:
        chunk_pages([PageText(1, ""), PageText(2, "   ")])
        print("FAIL: empty PDF should raise")
        return 1
    except EmptyPDFError:
        print("OK empty PDF handling")

    pages = [
        PageText(1, ("A primary key uniquely identifies each row in a table. ") * 20),
        PageText(
            2,
            (
                "A foreign key references a primary key in another table. "
                "Normalization reduces redundancy. "
            )
            * 20,
        ),
    ]
    chunks = chunk_pages(pages)
    retriever = DocumentRetriever(chunks)
    hits = retriever.retrieve("What is a foreign key?")
    assert hits, "expected retrieval hits"
    print(f"OK retrieve hits={len(hits)} pages={retriever.source_pages(hits)}")

    ok, message = llm_client.check_server()
    print(f"OK lm-studio check ok={ok}")
    print(message.splitlines()[0])

    import app as app_module

    assert callable(app_module.main)
    print("OK app import")
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
