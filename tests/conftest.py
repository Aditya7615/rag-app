import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("PINECONE_API_KEY", "test-key")
os.environ.setdefault("COHERE_API_KEY", "test-key")
os.environ.setdefault("LANGSMITH_API_KEY", "test-key")
os.environ.setdefault("APP_ENV", "test")

pytest_plugins = ["pytest_asyncio"]
