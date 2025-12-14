# ==============================================================
# RAG Vetorial Simples – Local, usando FAISS + Ollama
# ==============================================================

import time
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from pypdf import PdfReader
import os

# ==============================================================
# 1) Carregar documentos
# ==============================================================

def carregar_textos(pasta):
    textos = []
    print("📁 Pasta dos documentos:", os.path.abspath(pasta))

    arquivos = os.listdir(pasta)
    print(f"📄 Arquivos encontrados: {len(arquivos)} -> {arquivos}")

    for arquivo in arquivos:
        caminho = os.path.join(pasta, arquivo)

        # TXT
        if arquivo.lower().endswith(".txt"):
            print("➡️ Lendo TXT:", arquivo)
            with open(caminho, "r", encoding="utf-8") as f:
                textos.append(f.read())

        # PDF
        if arquivo.lower().endswith(".pdf"):
            print("➡️ Lendo PDF:", arquivo)
            try:
                reader = PdfReader(caminho)
                texto = ""
                for page in reader.pages:
                    texto += page.extract_text() or ""
                textos.append(texto)
            except Exception as e:
                print("❌ Erro ao ler PDF:", arquivo, e)

    print("📘 Total de documentos carregados:", len(textos))
    return textos


# =============== TEMPO: Carregar documentos ====================
t0 = time.time()
docs = carregar_textos("documentos/LivrosIA")
t1 = time.time()
print(f"⏱️ Tempo para carregar documentos: {t1 - t0:.2f} s\n")


# ==============================================================
# 2) Chunking
# ==============================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300
)

print("🔍 Tamanho total de texto carregado:", sum(len(d) for d in docs))

t2 = time.time()
chunks = splitter.create_documents(docs)
t3 = time.time()

print("🔍 Total de chunks criados:", len(chunks))
print(f"⏱️ Tempo para criar chunks: {t3 - t2:.2f} s\n")


# ==============================================================
# 3) Embeddings
# ==============================================================

t4 = time.time()
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
t5 = time.time()

print(f"⏱️ Tempo para carregar embeddings: {t5 - t4:.2f} s\n")


# ==============================================================
# 4) FAISS
# ==============================================================

faiss_path = "faiss_index"

t6 = time.time()

if os.path.exists(faiss_path):
    print("🟢 Carregando FAISS existente...")
    faiss_db = FAISS.load_local(faiss_path, embeddings, allow_dangerous_deserialization=True)
else:
    print("🟡 Criando novo FAISS...")
    faiss_db = FAISS.from_documents(chunks, embeddings)
    faiss_db.save_local(faiss_path)

t7 = time.time()
print(f"⏱️ Tempo para carregar/criar FAISS: {t7 - t6:.2f} s\n")

retriever = faiss_db.as_retriever(search_kwargs={"k": 300})


# ==============================================================
# 5) LLM (Ollama)
# ==============================================================

llm = OllamaLLM(
    model="llama3.1:8b",
    temperature=0.2
)


# ==============================================================
# 6) Função de geração de resposta com tempo
# ==============================================================

def ask(query):
    t8 = time.time()

    docs = retriever.invoke(query)
    contexto = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
    Use SOMENTE as informações do contexto abaixo para responder.

    CONTEXTO:
    {contexto}

    PERGUNTA:
    {query}

    Responda de forma objetiva. Se não houver informação suficiente, diga isso.
    """

    resposta = llm.invoke(prompt)

    t9 = time.time()
    print(f"\n⏱️ Tempo para responder a consulta: {t9 - t8:.2f} s")

    return resposta


# ==============================================================
# TESTE
# ==============================================================

print(ask("O que são Transformers?"))
