"""Pytest configuration for oa_reactdiff/tests/utils.

Some upstream test modules (e.g. ``tests/model/test_equiv.py``) call
``torch.set_default_dtype(torch.float64)`` at import time, which leaks into other
test files during a combined pytest run.  Reset the default dtype before each test
in this directory so dtype-sensitive assertions are order-independent.
"""

import pytest
import torch


@pytest.fixture(autouse=True)
def _reset_default_dtype():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)
