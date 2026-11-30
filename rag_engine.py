import json
import time
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langsmith import traceable

load_dotenv()

# 1. Load Banking Knowledge Base from External File
DATA_PATH = Path(__file__).parent / "policies.json"
raw_policies = json.loads(DATA_PATH.read_text(encoding="utf-8"))
documents = [
    Document(
        page_content=item["content"],
        metadata={"source": item["source"], "category": item["category"]},
    )
    for item in raw_policies
]

# 2. Vector Store & Retriever
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="finguard_policies",
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 3. Primary LLM + Retry + Fallback Model
primary_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0).with_retry(
    stop_after_attempt=2,
    wait_exponential_jitter=True,
)
fallback_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
resilient_llm = primary_llm.with_fallbacks([fallback_llm])

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are FinGuard, a banking support assistant. Answer concisely using ONLY the policies below.\n\nPolicies:\n{document}",
        ),
        ("human", "{query}"),
    ]
)
chain = prompt | resilient_llm

# 4. Two-Tier Cache (Exact + Cosine Semantic)
exact_cache: dict[str, str] = {}
semantic_cache = Chroma(
    collection_name="finguard_semantic_cache",
    embedding_function=embeddings,
    collection_metadata={"hnsw:space": "cosine"},
)
SEMANTIC_THRESHOLD = 0.50


@traceable(name="finguard_rag_pipeline", run_type="chain")
def query_rag(query: str) -> dict:
    start = time.perf_counter()

    # Tier 1: Exact Cache
    if query in exact_cache:
        return {
            "answer": exact_cache[query],
            "cache_status": "exact_hit",
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }

    # Tier 2: Semantic Cache
    nearest_dist = None
    if semantic_cache._collection.count() > 0:
        matches = semantic_cache.similarity_search_with_score(query, k=1)
        nearest_dist = matches[0][1]
        if nearest_dist < SEMANTIC_THRESHOLD:
            cached_answer = matches[0][0].metadata["answer"]
            exact_cache[query] = cached_answer
            return {
                "answer": cached_answer,
                "cache_status": f"semantic_hit (dist={nearest_dist:.3f})",
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            }

    # Tier 3: Cache Miss -> Retrieve + Resilient LLM
    docs = retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs)
    response = chain.invoke({"document": context, "query": query})
    answer = response.content

    exact_cache[query] = answer
    semantic_cache.add_documents(
        [Document(page_content=query, metadata={"answer": answer})]
    )

    status = f"miss (nearest_dist={nearest_dist:.3f})" if nearest_dist is not None else "miss"
    return {
        "answer": answer,
        "cache_status": status,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }