"""
api
---
FastAPI backend package for the Custom Vector Search Engine.
"""

from api.main import SearchService, app, create_app

__all__ = ["SearchService", "app", "create_app"]
