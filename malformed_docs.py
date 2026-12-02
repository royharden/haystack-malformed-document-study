"""Empty and malformed documents against pinned Haystack BM25 retrieval.

This calls InMemoryDocumentStore and InMemoryBM25Retriever. It does not score
ranking quality, and it does not imitate those classes. Synthetic text only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

PHRASE = "The brine pump uses a ceramic seal."
QUERY = "ceramic"

_API: dict | None = None


def _api() -> dict:
    global _API
    if _API is not None:
        return _API
    flag = os.environ.get("HAYSTACK_TELEMETRY_ENABLED", "")
    if flag.lower() not in {"false", "0"}:
        raise AssertionError("refusing to import haystack while telemetry is enabled")
    import haystack.telemetry._telemetry as telemetry_module
    from haystack import Document
    from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
    from haystack.dataclasses import ByteStream
    from haystack.document_stores.errors import DuplicateDocumentError
    from haystack.document_stores.in_memory import InMemoryDocumentStore

    if telemetry_module.telemetry is not None:
        raise AssertionError("telemetry object was constructed")
    _API = {
        "Document": Document,
        "Retriever": InMemoryBM25Retriever,
        "ByteStream": ByteStream,
        "DuplicateDocumentError": DuplicateDocumentError,
        "Store": InMemoryDocumentStore,
    }
    return _API


def _store():
    return _api()["Store"](shared=False)


def _ids(store, query: str = QUERY) -> list[str]:
    found = _api()["Retriever"](document_store=store).run(query=query)["documents"]
    return [doc.id for doc in found]


def non_string_content_is_rejected() -> str:
    document = _api()["Document"]
    for content in (15, b"ceramic", ["ceramic"]):
        try:
            document(id="bad", content=content)
        except ValueError as exc:
            if "content" not in str(exc):
                raise AssertionError(str(exc)) from exc
        else:
            raise AssertionError(f"content {content!r} was accepted")
    return "int, bytes, and list content rejected"


def valid_content_is_not_rejected() -> str:
    """Negative control: the content check must not reject a real string."""
    document = _api()["Document"](id="seal", content=PHRASE)
    if document.id != "seal" or document.content != PHRASE:
        raise AssertionError("well-formed document was altered")
    return "well-formed content accepted"


def non_document_payloads_are_rejected() -> str:
    store = _store()
    for payload in ([{"content": PHRASE, "id": "seal"}], "not-a-list", None):
        try:
            store.write_documents(payload)
        except ValueError as exc:
            if "list of Documents" not in str(exc):
                raise AssertionError(str(exc)) from exc
        else:
            raise AssertionError(f"payload {payload!r} was written")
    if store.count_documents() != 0 or _ids(store) != []:
        raise AssertionError("rejected payloads changed the store")
    return "dict, str, and None payloads rejected"


def empty_corpus_returns_nothing() -> str:
    store = _store()
    if store.write_documents([]) != 0:
        raise AssertionError("empty write returned a count")
    if _ids(store) != []:
        raise AssertionError("empty corpus returned a document")
    return "empty corpus is a miss"


def empty_bodies_are_stored_but_not_retrieved() -> str:
    document = _api()["Document"]
    store = _store()
    docs = [
        document(id="none-body", content=None),
        document(id="empty-body", content=""),
        document(id="blank-body", content=" \n\t"),
        document(id="marks", content="!!!"),
        document(id="seal", content=PHRASE),
    ]
    if store.write_documents(docs) != 5 or store.count_documents() != 5:
        raise AssertionError("empty bodies were not stored")
    if _ids(store) != ["seal"]:
        raise AssertionError(f"retrieval ids {_ids(store)}")
    return "only the text document is retrieved"


def contentless_ids_collide() -> str:
    document = _api()["Document"]
    first = document(content=None)
    second = document(content=None)
    if first.id != second.id or not first.id:
        raise AssertionError("contentless documents did not share a generated id")
    store = _store()
    try:
        store.write_documents([first, second])
    except _api()["DuplicateDocumentError"]:
        pass
    else:
        raise AssertionError("colliding contentless ids were both written")
    if store.count_documents() != 1:
        raise AssertionError("collision changed the stored count")
    return "contentless generated ids collide"


def duplicate_write_preserves_original() -> str:
    """Negative control: a failed duplicate write must not replace the hit."""
    document = _api()["Document"]
    store = _store()
    store.write_documents([document(id="seal", content=PHRASE)])
    try:
        store.write_documents([document(id="seal", content="The ballast tank was repainted.")])
    except _api()["DuplicateDocumentError"]:
        pass
    else:
        raise AssertionError("duplicate id was accepted")
    if _ids(store, "ceramic") != ["seal"]:
        raise AssertionError("original hit was lost")
    if _ids(store, "ballast") != []:
        raise AssertionError("replacement text became retrievable")
    return "duplicate rejection kept the original document"


def blob_only_is_not_retrieved() -> str:
    document = _api()["Document"]
    blob = _api()["ByteStream"](data=b"synthetic-bytes")
    store = _store()
    store.write_documents(
        [
            document(id="blob", content=None, blob=blob),
            document(id="seal", content=PHRASE),
        ]
    )
    if store.count_documents() != 2 or _ids(store) != ["seal"]:
        raise AssertionError("blob-only document affected retrieval")
    return "blob-only document is stored and not retrieved"


def null_meta_breaks_retrieval_serialization() -> str:
    document = _api()["Document"]
    store = _store()
    store.write_documents([document(id="seal", content=PHRASE, meta=None)])
    if store.count_documents() != 1:
        raise AssertionError("null meta was not stored")
    try:
        _ids(store)
    except AttributeError as exc:
        if "items" not in str(exc):
            raise AssertionError(str(exc)) from exc
    else:
        raise AssertionError("null meta retrieved without error")
    return "null meta is stored, then retrieval fails closing the document"


def valid_meta_still_retrieves() -> str:
    """Negative control for the null-meta failure."""
    document = _api()["Document"]
    store = _store()
    store.write_documents([document(id="seal", content=PHRASE, meta={"part": "seal"})])
    if _ids(store) != ["seal"]:
        raise AssertionError("ordinary meta hid a real document")
    return "dict meta retrieves"


def empty_query_is_rejected() -> str:
    document = _api()["Document"]
    store = _store()
    store.write_documents([document(id="seal", content=PHRASE)])
    retriever = _api()["Retriever"](document_store=store)
    for query in ("", None):
        try:
            retriever.run(query=query)
        except ValueError as exc:
            if "non-empty" not in str(exc):
                raise AssertionError(str(exc)) from exc
        else:
            raise AssertionError(f"query {query!r} was accepted")
    if retriever.run(query="   ")["documents"]:
        raise AssertionError("whitespace query returned documents")
    return "empty queries are rejected and whitespace does not hit"


def stores_do_not_share_documents() -> str:
    document = _api()["Document"]
    left = _store()
    right = _store()
    left.write_documents([document(id="seal", content=PHRASE)])
    if _ids(right) != [] or _ids(left) != ["seal"]:
        raise AssertionError("separate stores shared documents")
    return "shared=False stores stay isolated"


def bad_embedding_does_not_hide_text() -> str:
    """The pinned BM25 path does not validate embedding shape."""
    document = _api()["Document"]
    store = _store()
    store.write_documents([document(id="seal", content=PHRASE, embedding="not-a-vector")])
    if _ids(store) != ["seal"]:
        raise AssertionError("a bad embedding changed BM25 retrieval")
    return "BM25 still returns the text document"


def telemetry_is_off_and_import_is_pinned() -> str:
    import haystack

    upstream = Path(os.environ["OSI76_UPSTREAM"]).resolve()
    pin = "8e38c633190ee43b80c136b335f8c9d6c79cc5d6"
    head = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    origin = subprocess.check_output(
        ["git", "-C", str(upstream), "remote", "get-url", "origin"],
        text=True,
    ).strip()
    if head != pin:
        raise AssertionError(f"HEAD {head} does not match pin {pin}")
    if origin != "https://github.com/deepset-ai/haystack.git":
        raise AssertionError(origin)
    location = Path(haystack.__file__).resolve()
    if not location.is_relative_to(upstream):
        raise AssertionError(f"imported haystack from {location}")
    _api()
    return head


CHECKS = [
    ("non_string_content_is_rejected", non_string_content_is_rejected),
    ("valid_content_is_not_rejected", valid_content_is_not_rejected),
    ("non_document_payloads_are_rejected", non_document_payloads_are_rejected),
    ("empty_corpus_returns_nothing", empty_corpus_returns_nothing),
    ("empty_bodies_are_stored_but_not_retrieved", empty_bodies_are_stored_but_not_retrieved),
    ("contentless_ids_collide", contentless_ids_collide),
    ("duplicate_write_preserves_original", duplicate_write_preserves_original),
    ("blob_only_is_not_retrieved", blob_only_is_not_retrieved),
    ("null_meta_breaks_retrieval_serialization", null_meta_breaks_retrieval_serialization),
    ("valid_meta_still_retrieves", valid_meta_still_retrieves),
    ("empty_query_is_rejected", empty_query_is_rejected),
    ("stores_do_not_share_documents", stores_do_not_share_documents),
    ("bad_embedding_does_not_hide_text", bad_embedding_does_not_hide_text),
    ("telemetry_is_off_and_import_is_pinned", telemetry_is_off_and_import_is_pinned),
]


def run_checks() -> list[dict[str, object]]:
    results = []
    for name, func in CHECKS:
        try:
            detail = func()
        except Exception as exc:
            results.append({"detail": f"{type(exc).__name__}: {exc}", "name": name, "ok": False})
        else:
            results.append({"detail": detail, "name": name, "ok": True})
    return results


def main() -> int:
    flag = os.environ.get("HAYSTACK_TELEMETRY_ENABLED", "")
    if flag.lower() not in {"false", "0"}:
        sys.stderr.write("HAYSTACK_TELEMETRY_ENABLED must be false before this process starts\n")
        return 2
    results = run_checks()
    failed = [item["name"] for item in results if not item["ok"]]
    json.dump(
        {"failed": failed, "status": "pass" if not failed else "fail", "checks": results},
        sys.stdout,
        indent=2,
        sort_keys=True,
    )
    sys.stdout.write("\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
