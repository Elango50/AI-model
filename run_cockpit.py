"""Local launcher for the Nifty 50 Intraday Trading Cockpit."""
from __future__ import annotations

import uvicorn

from core.config import load_settings


def main() -> None:
    s = load_settings()
    print(f"Starting Nifty 50 Intraday Cockpit at http://{s.server.host}:{s.server.port}")
    uvicorn.run(
        "app.main:app",
        host=s.server.host,
        port=s.server.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
