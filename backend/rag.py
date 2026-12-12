import os
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from preprocessing import load_all_documents

# Chemins principaux
BACKEND_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BACKEND_DIR / "chroma_db"
ENV_PATH = BACKEND_DIR / ".env"

# Charge les variables d'environnement depuis backend/.env
load_dotenv(ENV_PATH)

# Configuration des modèles et de ChromaDB
EMBEDDING_MODEL_NAME = "gemini-embedding-001"
COLLECTION_NAME = "moroccan_agriculture"
GEMINI_MODEL_ID = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = (
    "You are a Moroccan agriculture assistant. Answer the user's question using only "
    "the provided context retrieved from the agricultural datasets. Do not invent "
    "statistics, dates, units or facts. If the context does not contain enough "
    "information, clearly say that the information is unavailable. Preserve the "
    "original values and units. Mention the source whenever possible. Answer in the "
    "same language as the user."
)

# Variables globales simples pour réutiliser le client et la collection
_genai_client = None
_chroma_client = None
_collection = None


def get_genai_client() -> genai.Client:
    """Initialise et réutilise le client officiel Google Gen AI."""
    global _genai_client
    if _genai_client is None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ValueError(
                "La clé GEMINI_API_KEY est manquante ou invalide dans backend/.env."
            )
        _genai_client = genai.Client(api_key=api_key)
    return _genai_client


def get_collection():
    """Initialise ChromaDB en mode persistant et récupère la collection."""
    global _chroma_client, _collection
    if _chroma_client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if _collection is None:
        # embedding_function=None car on fournit nos propres embeddings Gemini
        _collection = _chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
        )
    return _collection


def embed_texts(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    """Génère les embeddings via l'API Gemini (gemini-embedding-001) par lots."""
    client = get_genai_client()
    all_embeddings = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        while True:
            try:
                response = client.models.embed_content(
                    model=EMBEDDING_MODEL_NAME,
                    contents=batch,
                )
                all_embeddings.extend(emb.values for emb in response.embeddings)
                break
            except errors.ClientError as err:
                if err.code == 429:
                    print("Limite de quota atteinte (429). Pause de 62 secondes...")
                    time.sleep(62)
                else:
                    raise

    return all_embeddings


def index_documents(batch_size: int = 100) -> int:
    """Génère les embeddings et stocke les documents dans ChromaDB (reprise possible)."""
    collection = get_collection()
    documents = load_all_documents()
    total = len(documents)

    # Vérifie les IDs déjà stockés pour reprendre sans doublons ni recalculs
    existing_ids = set(collection.get(include=[])["ids"])
    if len(existing_ids) >= total:
        return len(existing_ids)

    pending_docs = [doc for doc in documents if doc["id"] not in existing_ids]
    print(f"Documents déjà indexés : {len(existing_ids)}/{total}. Restants : {len(pending_docs)}")

    for start in range(0, len(pending_docs), batch_size):
        end = min(start + batch_size, len(pending_docs))
        batch_docs = pending_docs[start:end]

        ids = [doc["id"] for doc in batch_docs]
        texts = [doc["text"] for doc in batch_docs]
        metadatas = [doc["metadata"] for doc in batch_docs]
        embeddings = embed_texts(texts, batch_size=batch_size)

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        done_count = len(existing_ids) + end
        print(f"Indexation ChromaDB : {done_count}/{total} documents traités")

    return collection.count()


def retrieve_documents(question: str, n_results: int = 12) -> list[dict]:
    """Recherche les documents les plus proches sémantiquement de la question."""
    collection = get_collection()
    if collection.count() == 0:
        index_documents()

    query_embedding = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc_text, meta, dist in zip(docs, metas, distances):
        retrieved.append(
            {
                "text": doc_text,
                "metadata": meta,
                "distance": dist,
            }
        )

    return retrieved


def contextualize_question(question: str, history: list[dict[str, str]]) -> str:
    """Reformule une question de suivi en requête autonome grâce à l'historique récent."""
    recent = history[-6:]
    if not recent:
        return question

    client = get_genai_client()
    history_text = "\n".join(
        f"{msg.get('role', 'user')}: {msg.get('content', '')}" for msg in recent
    )
    rewrite_prompt = (
        "À partir de l'historique de conversation ci-dessous et de la dernière question, "
        "reformule la dernière question en une phrase autonome et claire pour rechercher "
        "des données agricoles marocaines (conserve le sujet, le produit et l'année). "
        "Réponds uniquement par la question reformulée, sans explication.\n\n"
        f"Historique :\n{history_text}\n\n"
        f"Dernière question : {question}"
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL_ID,
        contents=rewrite_prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    rewritten = (response.text or "").strip()
    return rewritten if rewritten else question


def _execute_rag(
    question: str,
    history: list[dict[str, str]] | None = None,
    n_results: int = 12,
) -> tuple[str, list[dict]]:
    """Exécute la recherche ChromaDB et la génération Gemini, retourne (réponse, docs)."""
    client = get_genai_client()
    recent_history = (history or [])[-6:]
    search_query = contextualize_question(question, recent_history)
    retrieved_docs = retrieve_documents(search_query, n_results=n_results)

    if not retrieved_docs:
        return (
            "Aucune information pertinente n'a été trouvée dans les datasets.",
            [],
        )

    context_lines = [f"- {item['text']}" for item in retrieved_docs]
    context_text = "\n".join(context_lines)

    history_block = ""
    if recent_history:
        formatted_history = "\n".join(
            f"{msg.get('role', 'user')}: {msg.get('content', '')}"
            for msg in recent_history
        )
        history_block = f"Historique récent de la conversation :\n{formatted_history}\n\n"

    prompt = (
        f"Contexte extrait des datasets agricoles marocains :\n"
        f"{context_text}\n\n"
        f"{history_block}"
        f"Question de l'utilisateur : {question}"
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
        ),
    )

    answer_text = response.text or "Aucune réponse générée."
    return answer_text, retrieved_docs


def query_rag_with_context(question: str, n_results: int = 12) -> tuple[str, list[str]]:
    """Retourne la réponse générée et la liste exacte des morceaux de documents ChromaDB."""
    answer_text, retrieved_docs = _execute_rag(
        question=question,
        history=None,
        n_results=n_results,
    )
    contexts = [item["text"] for item in retrieved_docs]
    return answer_text, contexts


def ask_question(
    question: str,
    history: list[dict[str, str]] | None = None,
    n_results: int = 12,
) -> dict:
    """Exécute le pipeline RAG complet : reformulation, recherche ChromaDB et réponse Gemini."""
    answer_text, retrieved_docs = _execute_rag(
        question=question,
        history=history,
        n_results=n_results,
    )

    # Prépare la liste des sources sans doublons
    sources = []
    seen_sources = set()
    for item in retrieved_docs:
        meta = item.get("metadata", {})
        source_entry = {
            "source": meta.get("source", ""),
            "year": meta.get("year", ""),
            "product": meta.get("product", ""),
        }
        key = (source_entry["source"], source_entry["year"], source_entry["product"])
        if key not in seen_sources:
            seen_sources.add(key)
            sources.append(source_entry)

    return {
        "question": question,
        "answer": answer_text,
        "sources": sources,
    }


if __name__ == "__main__":
    print("Initialisation de l'index ChromaDB avec gemini-embedding-001...")
    total = index_documents()
    print(f"Nombre de documents stockés dans ChromaDB ({CHROMA_DIR}) : {total}")

    test_query = "Quelle était la production des oranges au Maroc en 2020 ?"
    print(f"\nTest de recherche sémantique pour : {test_query}")
    matches = retrieve_documents(test_query, n_results=5)
    for i, m in enumerate(matches, 1):
        print(f"{i}. [dist={m['distance']:.4f}] {m['text']}")
