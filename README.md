# Haystack malformed-document retrieval study

This independent study runs 14 checks against Haystack's in-memory document store and BM25 retriever. Synthetic fixtures cover empty documents and queries, duplicate IDs, metadata handling, and a known matching document as a control.

## Run the study

Install [Haystack](https://github.com/deepset-ai/haystack), an Apache-2.0 dependency, in editable mode from a clean checkout at the commit in `PIN.txt`. Install pytest in the same Python environment. Set `OSI76_UPSTREAM` to the checkout path and `HAYSTACK_TELEMETRY_ENABLED` to `false` before running either command from the study directory.

```text
python -m pytest -q
python malformed_docs.py
```

The script emits a JSON summary and exits with a nonzero status if any check fails. The suite checks the checkout's origin and exact commit and verifies that Python imports Haystack from that checkout. The [reference commit](https://github.com/deepset-ai/haystack/tree/8e38c633190ee43b80c136b335f8c9d6c79cc5d6) reports `3.5.0-rc0` in `VERSION.txt`. An installed package version alone cannot establish the source revision.
