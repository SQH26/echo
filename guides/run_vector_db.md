# 1. Install dependencies (from backend/ingest/)
uv pip install chromadb sentence-transformers python-dotenv fastapi uvicorn

# 2. Test ingestion
python ingest_local.py

# 3. Test search
python -c "
from search_local import search_documents
results = search_documents('AAPL stock analysis', k=3)
for r in results:
    print(r['score'], r['text'][:80])
"

# 4. Run the researcher service
cd ../researcher
uvicorn server:app --host 0.0.0.0 --port 8001 --reload