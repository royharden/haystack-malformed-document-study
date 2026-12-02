"""Each check calls the pinned Haystack classes. No stand-in retriever."""

import pytest

from malformed_docs import CHECKS


@pytest.mark.parametrize(("name", "func"), CHECKS, ids=[name for name, _func in CHECKS])
def test_pinned_behavior(name: str, func) -> None:
    detail = func()
    assert name
    assert isinstance(detail, str) and detail
