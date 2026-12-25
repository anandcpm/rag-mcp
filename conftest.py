import os

# rag_core refuses to import without a key. Always override it, so the tests
# can never spend money on a real one.
os.environ["OPENAI_API_KEY"] = "test-key"
