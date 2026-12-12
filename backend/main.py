from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag import ask_question, get_collection, index_documents


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Vérifie au démarrage que la base ChromaDB contient déjà des documents."""
    if get_collection().count() == 0:
        index_documents()
    yield


app = FastAPI(
    title="Moroccan Agriculture Assistant API",
    description="API RAG pour répondre aux questions sur l'agriculture marocaine.",
    version="1.0.0",
    lifespan=lifespan,
)

# Autorise les requêtes depuis l'application mobile Expo / React Native
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Question sur l'agriculture marocaine")
    history: list[dict[str, str]] = Field(
        default_factory=list,
        description="Historique récent de la conversation (role, content)",
    )


class SourceItem(BaseModel):
    source: str
    year: str
    product: str


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem]


@app.get("/")
def root():
    """Statut général de l'API."""
    return {
        "status": "ok",
        "message": "Moroccan Agriculture Assistant API is running",
    }


@app.get("/health")
def health():
    """Vérifie l'état de l'API et le nombre de documents dans ChromaDB."""
    count = get_collection().count()
    return {
        "status": "healthy",
        "documents_count": count,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Reçoit une question, exécute le pipeline RAG et renvoie la réponse avec ses sources."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide.")

    try:
        result = ask_question(question, history=request.history)
        return result
    except ValueError as err:
        raise HTTPException(status_code=500, detail=str(err))
    except Exception as err:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors du traitement de la question : {err}",
        )
