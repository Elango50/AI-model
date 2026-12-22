"""Tests never touch the network clock: anchor the market clock explicitly (the app itself never reads the system clock)."""
import os
import time

import pytest

# The test run must NEVER reach real Telegram or the broker: blank these BEFORE core.config loads .env
# (python-dotenv does not override variables that are already set, even to an empty string).
for _k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
    os.environ[_k] = ""

from core import clock  # noqa: E402


@pytest.fixture(autouse=True)
def _market_clock(request):
    if request.module.__name__.endswith("test_cockpit"):
        yield                       # that module anchors its own fixed instant
        return
    clock._install_for_tests(time.time())   # test harness only
    yield
