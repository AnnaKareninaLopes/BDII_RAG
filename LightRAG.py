# ==============================================================
# LightRAG – VERSÃO OTIMIZADA (Vetorial + Grafo Local)
# ==============================================================
import os
import time
import numpy as np
import networkx as nx
from pypdf import PdfReader
from sklearn.cluster import KMeans
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM


# ==============================================================
# 1) Carregar PDFs e TXTs
# ==============================================================

def carregar_textos(pasta):
    textos = []
    print("📁 Pasta:", os.path.abspath(pasta))

    for arquivo in os.listdir(pasta):
        caminho = os.path.join(pasta, arquivo)

        if arquivo.lower().endswith(".txt"):
            print("➡️ Lendo TXT:", arquivo)
            with open(caminho, "r", encoding="utf-8") as f:
                textos.append(f.read())

        elif arquivo.lower().endswith(".pdf"):
            print("➡️ Lendo PDF:", arquivo)
            try:
                reader = PdfReader(caminho)
                texto = ""
                for page in reader.pages:
                    texto += page.extract_text() or ""
                textos.append(texto)
            except Exception as e:
                print("❌ Erro PDF:", arquivo, e)

    print("📘 Total documentos carregados:", len(textos))
    return textos


docs = carregar_textos("documentos/LivrosIA")


# ==============================================================
# 2) Chunking
# ==============================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300
)

print("🔍 Criando chunks...")
chunks = splitter.create_documents(docs)
print("🔍 Total chunks:", len(chunks))


# ==============================================================
# 3) Embeddings (model document-mode)
# ==============================================================

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")


# ==============================================================
# 4) FAISS (Carrega ou cria)
# ==============================================================

faiss_path = "faiss_index"

if os.path.exists(faiss_path):
    print("🟢 Carregando FAISS...")
    faiss_db = FAISS.load_local(faiss_path, embeddings, allow_dangerous_deserialization=True)
else:
    print("🟡 Criando FAISS...")
    faiss_db = FAISS.from_documents(chunks, embeddings)
    faiss_db.save_local(faiss_path)

retriever = faiss_db.as_retriever(search_kwargs={"k": 40})   # Melhor valor para LightRAG


# ==============================================================
# 5) Função de Cosine Similarity (Melhoria Importante)
# ==============================================================

def cosine(a, b):
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ==============================================================
# 6) Criar subgrafo local (com embeddings completos)
# ==============================================================

def construir_subgrafo(docs):
    G = nx.Graph()

    print("📎 Construindo subgrafo com", len(docs), "documentos...")

    # Embeddings em batch para clusterização
    X = [embeddings.embed_documents([d.page_content])[0] for d in docs]

    # Clusterização local (opcional, mas melhora bastante)
    labels = KMeans(n_clusters=5, random_state=42).fit_predict(X)

    for d, label, embed_vec in zip(docs, labels, X):
        doc_id = hash(d.page_content)
        d.metadata["id"] = doc_id
        d.metadata["cluster"] = int(label)
        d.metadata["embed"] = embed_vec
        G.add_node(doc_id, text=d.page_content, cluster=label)

    # Criar edges com base na similaridade cosine
    for i, a in enumerate(docs):
        for j, b in enumerate(docs):
            if i < j:
                sim = cosine(a.metadata["embed"], b.metadata["embed"])
                if sim > 0.40:    # threshold otimizado
                    G.add_edge(a.metadata["id"], b.metadata["id"], weight=sim)

    print("📌 Subgrafo criado:", G.number_of_nodes(), "nós,", G.number_of_edges(), "arestas")
    return G


# ==============================================================
# 7) Rerank híbrido Vetorial + Grafo + penalidade PageRank
# ==============================================================

def rerank_hibrido(docs):
    if not docs:
        return docs

    G = construir_subgrafo(docs)

    print("📈 Calculando PageRank local...")
    pr = nx.pagerank(G, weight="weight")

    # Penalizar nós com poucas conexões (grafo mais inteligente)
    for n in G.nodes():
        if G.degree(n) < 2:
            pr[n] *= 0.5

    resultados = []
    for d in docs:
        doc_id = d.metadata["id"]
        score_vec = d.metadata.get("score", 1)
        score_graph = pr.get(doc_id, 0)

        # Combinação equilibrada Vetorial + Grafo
        score_final = 0.7 * score_vec + 0.3 * score_graph
        resultados.append((score_final, d))

    resultados.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in resultados]


# ==============================================================
# 8) LLM
# ==============================================================

llm = OllamaLLM(
    model="llama3.1:8b",
    temperature=0.2
)


# ==============================================================
# 9) LightRAG – Consulta final (prompt aprimorado)
# ==============================================================

def ask(query):
    print("\n====================")
    print("🔎 Consulta:", query)
    print("====================")

    inicio = time.time()

    print("➡️ Recuperando vetorial...")
    docs_vet = retriever.invoke(query)

    print("➡️ Fazendo rerank híbrido...")
    docs_final = rerank_hibrido(docs_vet)[:15]

    contexto = "\n\n".join([d.page_content for d in docs_final])

    prompt = f"""
Responda de forma objetiva e aprofundada usando EXCLUSIVAMENTE as informações do contexto abaixo.

ORGANIZE A RESPOSTA EM:
1. Definição  
2. Explicação técnica  
3. Detalhes importantes  
4. Exemplo (se existir no contexto)

Se não houver informação suficiente, diga claramente.

---------------------
CONTEXTO:
{contexto}
---------------------

PERGUNTA:
{query}
"""

    print("➡️ Chamando LLM...")
    resposta = llm.invoke(prompt)

    print(f"\n⏱ Tempo total: {time.time() - inicio:.2f} segundos")
    print("====================\n")

    return resposta


# ==============================================================
# TESTE
# ==============================================================

if __name__ == "__main__":
    print(ask("O que são Transformers?"))
