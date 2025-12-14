"""
RAG MVP - Sistema de Estudos de IA (LCEL)
Busca Híbrida (Semântica + Léxica) usando Runnables e pipes
"""

import os
import torch
import re
from typing import List

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_community.llms import Ollama

from langchain_core.runnables import RunnableLambda
from langchain_core.prompts.chat import ChatPromptTemplate

from langchain_core.documents import Document

from sentence_transformers import CrossEncoder


PDF_DIRECTORY = "./documentos"
VECTOR_DB_PATH = "./faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLAMA_MODEL = "llama3.1:8b"

K = 300  # top-k docs

CHUNKS_GLOBAIS: List[Document] = []


# ============================================
# FUNÇÕES AUXILIARES
# ============================================
def carregar_documentos(directory):
    print(f"\n📚 Carregando PDFs de: {directory}")
    loader = DirectoryLoader(
        directory,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True
    )
    documentos = loader.load()
    print(f"   -> {len(documentos)} páginas/carregadas!")
    return documentos


def dividir_em_chunks(documentos, chunk_size=1500, chunk_overlap=300):
    global CHUNKS_GLOBAIS
    print(f"\n✂️  Dividindo em chunks de {chunk_size} caracteres...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(documentos)
    CHUNKS_GLOBAIS = chunks

    print(f"   -> {len(chunks)} chunks criados!")
    print(f"   -> Exemplo de chunk: {type(chunks[0])}")
    return chunks


def criar_vector_store(chunks, persist_directory):
    print("\n🧠 Criando embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={'device': 'cuda'})

    print("🔥 PyTorch CUDA disponível:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("🔥 GPU detectada:", torch.cuda.get_device_name(0))
    else:
        print("⚠️ Nenhuma GPU CUDA disponível")

    try:
        print("📌 Device do modelo:", embeddings.model.device)
    except:
        print("📌 Não foi possível verificar via embeddings.model, tentando pelo cliente…")
        try:
            print("📌 Device via client:", embeddings.client.device)
        except:
            print("⚠️ Não foi possível detectar o device do embedding.")

    print("💾 Criando/Salvando FAISS...")
    vector_store = FAISS.from_documents(chunks, embedding=embeddings)
    vector_store.save_local(persist_directory)

    print(f"   -> FAISS salvo em {persist_directory}")
    return vector_store


def carregar_vector_store(persist_directory):
    print(f"\n📂 Carregando FAISS de {persist_directory}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={'device': 'cpu'})

    vector_store = FAISS.load_local(
        persist_directory,
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("   -> Banco vetorial carregado!")
    return vector_store

# ============================================
# RERANKING (Cross-Encoder BGE)
# ============================================
print("\n⚙️ Carregando Reranker BGE (Cross-Encoder)...")
reranker = CrossEncoder("BAAI/bge-reranker-base", device="cuda" if torch.cuda.is_available() else "cpu")

def rerank_documents(query, docs):
    if not docs:
        return docs

    pares = [(query, d.page_content) for d in docs]
    scores = reranker.predict(pares)

    docs_com_scores = list(zip(docs, scores))
    docs_com_scores.sort(key=lambda x: x[1], reverse=True)

    # retorna só os Document
    return [doc for doc, score in docs_com_scores]


# ============================================
# RETRIEVER HÍBRIDO
# ============================================
def criar_retrievers(vector_store, chunks):
    print("\n🔧 Criando retrievers...")

    retriever_semantico = vector_store.as_retriever(search_kwargs={"k": K})
    print("   -> Retriever semântico:", type(retriever_semantico))

    print("   -> Primeiro chunk:", type(chunks[0]))

    retriever_bm25 = BM25Retriever.from_documents(chunks)
    retriever_bm25.k = K
    print("   -> Retriever BM25:", type(retriever_bm25))

    return retriever_semantico, retriever_bm25


def _safe_get_docs(retriever, query):
    print(f"\n   -> Chamando retriever {type(retriever)}...")
    try:
        if hasattr(retriever, "get_relevant_documents"):
            docs = retriever.get_relevant_documents(query)
            print("      ✓ get_relevant_documents OK")
            return docs

        if hasattr(retriever, "invoke"):
            docs = retriever.invoke(query)
            print("      ✓ invoke OK")
            return docs

    except Exception as e:
        print("      ⚠️ ERRO no retriever:", e)

    print("      -> Nenhum documento retornado!")
    return []


def criar_retriever_runnable(r_sem, r_lex, k=K, rerank_threshold=0.02):
    """
    r_sem: retriever semântico
    r_lex: retriever BM25
    k: top-k final a retornar
    rerank_threshold: pontuação mínima no reranker para considerar o chunk
    """

    def combine_and_format(query: str):
        print("\n🔍 COMBINAÇÃO DE RETRIEVERS (DEBUG)")

        # Busca semântica e léxica
        sem_docs = _safe_get_docs(r_sem, query)
        lex_docs = _safe_get_docs(r_lex, query)
        print(f"   -> {len(sem_docs)} docs semânticos, {len(lex_docs)} docs léxicos")

        # Combina e remove duplicados
        candidatos = []
        seen = set()
        for d in (sem_docs + lex_docs):
            # Filtrar chunks irrelevantes
            content_lower = d.page_content.lower()
            if re.search(r"agradecimento|prefácio|sumário|índice", content_lower):
                continue

            if d.page_content not in seen:
                seen.add(d.page_content)
                candidatos.append(d)

        print(f"   -> Total candidatos após filtro de seções irrelevantes: {len(candidatos)}")

        # Reranking com Cross-Encoder
        pares = [(query, d.page_content) for d in candidatos]
        scores = reranker.predict(pares)

        docs_com_scores = list(zip(candidatos, scores))
        # Filtra por score mínimo
        docs_com_scores = [(doc, score) for doc, score in docs_com_scores if score >= rerank_threshold]

        docs_com_scores.sort(key=lambda x: x[1], reverse=True)

        # Pega apenas top-k final
        combined = [doc for doc, score in docs_com_scores][:k]
        print(f"   -> Após RERANKING e threshold: {len(combined)} selecionados")

        # Monta contexto
        context_chunks = []
        for i, d in enumerate(combined):
            fonte = d.metadata.get("source", "Desconhecido")
            pagina = d.metadata.get("page", "?")
            context_chunks.append(f"Trecho {i+1} - {fonte} (página {pagina}):\n{d.page_content}")

        contexto_final = "\n\n---\n\n".join(context_chunks)

        return {"contexto": contexto_final, "docs": combined}

    return RunnableLambda(combine_and_format)


# ============================================
# PROMPT
# ============================================
def criar_prompt_runnable():
    system_text = (
        """
Você é um assistente especializado no tema do meu projeto. 
Sempre use os trechos recuperados (CHUNKS) como fonte principal da resposta.

REGRAS:
1. Baseie sua resposta primeiramente nos CHUNKS fornecidos.
2. Se os CHUNKS não tiverem a resposta completa, você pode complementar 
   usando seu conhecimento geral — mas somente se estiver claramente 
   relacionado ao mesmo tema.
3. Não invente dados, números, links ou fatos que não estejam nos CHUNKS 
   ou que não façam parte de conhecimento geral confiável.
4. Se a pergunta for fora do tema dos documentos (ex: culinária, esportes, etc.), 
   responda educadamente que não pode ajudar nesse assunto porque sua 
   especialidade é o tema dos CHUNKS.
5. Escreva respostas naturais, explicativas e bem estruturadas.
6. Não mencione "CHUNKS" nem explique o processo de RAG ao usuário.
7. Caso os CHUNKS não tragam informação suficiente, diga isso de forma clara 
   e ofereça o que for possível com base no tema principal.
        """
    )

    prompt = ChatPromptTemplate.from_template(
        f"""SYSTEM:
{system_text}

=== CONTEXTO ===
{{contexto}}

=== PERGUNTA ===
{{question}}

=== RESPOSTA DIDÁTICA ==="""
    )

    print("\n📝 Prompt criado com sucesso.")
    return prompt


# ============================================
# PIPELINE LCEL
# ============================================
def criar_pipeline_lcel(vector_store, chunks):
    print("\n🔗 Criando pipeline LCEL...")

    sem, lex = criar_retrievers(vector_store, chunks)

    retriever_r = criar_retriever_runnable(sem, lex)

    prompt = criar_prompt_runnable()

    llm = Ollama(model=LLAMA_MODEL, temperature=0.4, num_predict=500)

    def to_prompt_inputs(question: str):
        print("\n➡️ convertendo retrieval -> prompt inputs")
        resultado = retriever_r.invoke(question)
        return {"contexto": resultado["contexto"], "question": question}

    inputs_runnable = RunnableLambda(to_prompt_inputs)

    pipeline = inputs_runnable | prompt | llm

    print("   -> Pipeline pronta!")
    return pipeline, retriever_r


# ============================================
# STREAM
# ============================================
def fazer_pergunta_pipeline_stream(chain, pergunta: str, retriever):
    print(f"\n❓ Pergunta: {pergunta}\n")

    print("📄 TRECHOS UTILIZADOS (RAG):\n")

    docs = retriever.invoke(pergunta)["docs"]
    for i, d in enumerate(docs, 1):
        print(f"\n--- Trecho {i} ---")
        print(d.page_content[:400])

    print("\n\n================ INÍCIO DA RESPOSTA ================\n")

    for parte in chain.stream(pergunta):
        texto = parte if isinstance(parte, str) else parte.content
        print(texto, end="", flush=True)

    print("\n\n================ FIM DA RESPOSTA ================\n")


# ============================================
# MAIN
# ============================================
def main():
    global CHUNKS_GLOBAIS

    print("\n🚀 INICIANDO RAG MVP\n")

    index_file = os.path.join(VECTOR_DB_PATH, "index.faiss")

    if os.path.exists(index_file):
        print("ℹ️ Banco vetorial detectado.")
        if input("Recriar? (s/N): ").lower() == "s":
            documentos = carregar_documentos(PDF_DIRECTORY)
            chunks = dividir_em_chunks(documentos)
            vector_store = criar_vector_store(chunks, VECTOR_DB_PATH)
        else:
            vector_store = carregar_vector_store(VECTOR_DB_PATH)
            documentos = carregar_documentos(PDF_DIRECTORY)
            chunks = dividir_em_chunks(documentos)
    else:
        documentos = carregar_documentos(PDF_DIRECTORY)
        chunks = dividir_em_chunks(documentos)
        vector_store = criar_vector_store(chunks, VECTOR_DB_PATH)

    pipeline, retriever_r = criar_pipeline_lcel(vector_store, CHUNKS_GLOBAIS)

    print("\n💬 MODO INTERATIVO — digite 'sair' para encerrar.\n")

    while True:
        pergunta = input("Você: ").strip()
        if pergunta.lower() == "sair":
            print("\n👋 Encerrado.")
            break

        try:
            fazer_pergunta_pipeline_stream(pipeline, pergunta, retriever_r)
        except Exception as e:
            print("\n❌ ERRO:", e)


if __name__ == "__main__":
    main()
