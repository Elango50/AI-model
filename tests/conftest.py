"""Tests never touch the network clock: anchor the market clock explicitly (the app itself never reads the system clock)."""
import time

import pytest

from core import clock


@pytest.fixture(autouse=True)
def _market_clock(request):
    if request.module.__name__.endswith("test_cockpit"):
        yield                       # that module anchors its own fixed instant
        return
    clock._install_for_tests(time.time())   # test harness only
    yield
