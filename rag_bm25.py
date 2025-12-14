"""
RAG Simples - Vetorial + BM25 + Reranking
Versão compatível com o COMPARADOR (função ask(query))
"""

import os
import torch

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_community.llms import Ollama
from sentence_transformers import CrossEncoder
from langchain_core.prompts import ChatPromptTemplate


# ==========================
# CONFIG
# ==========================
PDF_DIRECTORY = "./documentos"
VECTOR_DB_PATH = "./faiss_index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3.1:8b"
TOP_K = 100

CHUNKS = []
_initialized = False   # garante inicialização única

reranker = CrossEncoder(
    "BAAI/bge-reranker-base",
    device="cuda" if torch.cuda.is_available() else "cpu"
)

prompt_rag = ChatPromptTemplate.from_template(
"""
Responda usando somente os textos abaixo.

=== TEXTOS ===
{contexto}

=== PERGUNTA ===
{pergunta}

=== RESPOSTA ===
"""
)


# ==========================
# FUNÇÕES DE PROCESSAMENTO
# ==========================
def carregar_docs():
    loader = DirectoryLoader(PDF_DIRECTORY, glob="**/*.pdf", loader_cls=PyPDFLoader)
    docs = loader.load()
    return docs


def chunkear(docs):
    global CHUNKS
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
    CHUNKS = splitter.split_documents(docs)
    return CHUNKS


def criar_ou_carregar_faiss(chunks):
    index_file = os.path.join(VECTOR_DB_PATH, "index.faiss")

    embed = HuggingFaceEmbeddings(model_name=EMBED_MODEL, model_kwargs={'device': 'cpu'})

    if os.path.exists(index_file):
        return FAISS.load_local(VECTOR_DB_PATH, embed, allow_dangerous_deserialization=True)

    db = FAISS.from_documents(chunks, embed)
    db.save_local(VECTOR_DB_PATH)
    return db


def criar_retrievers(db, chunks):
    semantic = db.as_retriever(search_kwargs={"k": TOP_K})
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = TOP_K
    return semantic, bm25


def safe_get_docs(retriever, query):
    if hasattr(retriever, "get_relevant_documents"):
        try:
            return retriever.get_relevant_documents(query)
        except:
            pass
    if hasattr(retriever, "invoke"):
        try:
            docs = retriever.invoke(query)
            if isinstance(docs, dict) and "docs" in docs:
                return docs["docs"]
            return docs
        except:
            pass
    return []


def rerank(query, docs):
    pares = [(query, d.page_content) for d in docs]
    scores = reranker.predict(pares)
    reranked = list(zip(docs, scores))
    reranked.sort(key=lambda x: x[1], reverse=True)
    return [d for d, s in reranked][:30]


# ==========================
# 🔥 FUNÇÃO ask(query)
# ==========================
def ask(pergunta: str) -> str:
    """
    Função obrigatória para o comparador.
    Inicializa o pipeline 1x e responde qualquer pergunta.
    Retorna apenas texto (sem prints).
    """
    global _initialized, semantic, bm25, llm

    # ---- Inicialização única ----
    if not _initialized:
        docs = carregar_docs()
        chunks = chunkear(docs)
        db = criar_ou_carregar_faiss(chunks)
        semantic, bm25 = criar_retrievers(db, chunks)
        llm = Ollama(model=LLM_MODEL, temperature=0.4)
        _initialized = True

    # ---- Retrieval ----
    sem_docs = safe_get_docs(semantic, pergunta)
    lex_docs = safe_get_docs(bm25, pergunta)
    combinados = (sem_docs or []) + (lex_docs or [])

    if not combinados:
        return "Nenhum documento recuperado."

    melhores = rerank(pergunta, combinados)

    contexto = "\n\n---\n\n".join([d.page_content for d in melhores])
    prompt = prompt_rag.format(contexto=contexto, pergunta=pergunta)

    resposta = llm.invoke(prompt)

    # o comparador espera string
    return str(resposta)


# ==========================
# Bloqueia execução da main()
# ==========================
if __name__ == "__main__":
    print("Este módulo agora deve ser executado apenas via ask().")
