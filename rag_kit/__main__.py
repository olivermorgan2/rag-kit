"""``python -m rag_kit`` — serve the local web UI.

Binds to 127.0.0.1 only (PRD: localhost is the only supported interface in v1);
the port comes from settings (RAGKIT_PORT / config.yaml, default 8642).
"""

from __future__ import annotations

import uvicorn

from rag_kit.config import load_settings
from rag_kit.web.app import create_app


def main() -> None:
    settings = load_settings()
    app = create_app(settings)
    print(f"rag-kit serving on http://{settings.host}:{settings.port}")
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
