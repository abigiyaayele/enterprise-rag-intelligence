"""Build the objects that the API needs, once, when it starts."""

from dataclasses import dataclass

from app.core.config import Settings
from app.embeddings.encoder import Embedder, SentenceTransformerEmbedder
from app.generation.assistant import Assistant, ChatService
from app.generation.llm import LanguageModel, OpenAICompatibleModel
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.reranker import CrossEncoderReranker, Reranker
from app.retrieval.retriever import Retriever
from app.retrieval.search import KeywordSearch, SemanticSearch
from app.storage.conversations import ConversationStore
from app.storage.database import Pool, open_pool, prepare_schema
from app.storage.documents import DocumentStore


@dataclass(frozen=True)
class Services:
    settings: Settings
    pool: Pool
    documents: DocumentStore
    conversations: ConversationStore
    ingestion: IngestionPipeline
    retriever: Retriever
    chat: ChatService
    model: LanguageModel


def build_services(
    settings: Settings,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    model: LanguageModel | None = None,
) -> Services:
    """Connect everything. Tests pass their own small stand-ins for the three models."""
    embedder = embedder or SentenceTransformerEmbedder(settings.embedding_model)
    if reranker is None and settings.rerank:
        reranker = CrossEncoderReranker(settings.reranker_model)

    pool = open_pool(settings.database_url)
    try:
        prepare_schema(pool, settings, embedder.dimension)
    except Exception:
        pool.close()
        raise
    documents = DocumentStore(pool)
    conversations = ConversationStore(pool)
    retriever = Retriever(
        semantic=SemanticSearch(pool, embedder),
        keyword=KeywordSearch(pool),
        reranker=reranker,
        mode=settings.search_mode,
        candidates=settings.candidates,
    )
    model = model or OpenAICompatibleModel(settings)
    assistant = Assistant(
        retriever=retriever,
        model=model,
        top_k=settings.top_k,
        min_rerank_score=settings.min_rerank_score,
        max_context_tokens=settings.max_context_tokens,
        max_answer_tokens=settings.max_answer_tokens,
    )
    return Services(
        settings=settings,
        pool=pool,
        documents=documents,
        conversations=conversations,
        ingestion=IngestionPipeline(
            documents, embedder, settings.chunk_tokens, settings.chunk_overlap
        ),
        retriever=retriever,
        chat=ChatService(assistant, conversations, settings.history_messages),
        model=model,
    )
