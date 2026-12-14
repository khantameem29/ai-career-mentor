import os

os.environ["OFFLINE_MODE"] = "1"  # tests never call a real LLM

import pytest

from app.config import settings
from app.rag import KnowledgeBase, default_embeddings


@pytest.fixture(scope="session")
def kb() -> KnowledgeBase:
    return KnowledgeBase(default_embeddings(settings.embedding_model))
