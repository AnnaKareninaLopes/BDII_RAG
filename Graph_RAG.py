# Graph_RAG.py
# ==============================================================#
# Graph RAG – LOCAL com OLLAMA (LLAMA 3.1:8b)
# - Constrói grafo uma vez (build_graph) e salva em grafo.pkl
# - load_graph carrega o grafo salvo sem reconstruir
# - ask(query) usa grafo carregado e chama LLM para formatar resposta
# - Import seguro: NÃO roda a construção automaticamente ao importar
# ==============================================================#

import os
import time
import pickle
import networkx as nx
from typing import List, Optional
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaLLM

PDF_DIR = "documentos/LivrosIA"
GRAFO_FILE = "grafo.pkl"
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 300
LLM_MODEL = "llama3.1:8b"
LLM_TEMPERATURE = 0.0

_llm_instance: Optional[OllamaLLM] = None

def _get_llm():
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = OllamaLLM(model=LLM_MODEL, temperature=LLM_TEMPERATURE)
    return _llm_instance


# -------------------------
# Helpers: carregar PDFs e chunking
# -------------------------
def _read_pdfs(pdf_dir: str) -> List[str]:
    textos: List[str] = []
    if not os.path.isdir(pdf_dir):
        raise FileNotFoundError(f"Pasta não encontrada: {pdf_dir}")

    for arquivo in sorted(os.listdir(pdf_dir)):
        if arquivo.lower().endswith(".pdf"):
            caminho = os.path.join(pdf_dir, arquivo)
            print("📄 Lendo PDF:", caminho)
            try:
                reader = PdfReader(caminho)
                texto = ""
                for page in reader.pages:
                    texto += page.extract_text() or ""
                textos.append(texto)
            except Exception as e:
                print("⚠️ Erro ao ler PDF:", caminho, e)
    return textos


def _make_chunks(texts: List[str], chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = splitter.create_documents(texts)
    return docs


# -------------------------
# Extrair entidades/relacoes (usa LLM)
# -------------------------
def _extract_from_chunk(chunk_text: str) -> str:
    """
    Retorna string com formato:
    ENTIDADES: A, B, C
    RELAÇÕES:
    A -> B (tipo)
    ...
    """
    llm = _get_llm()
    prompt = f"""
Você é um extrator de conhecimento. 
Identifique ENTIDADES importantes e RELAÇÕES entre elas.

Formato obrigatório:

ENTIDADES: A, B, C, D
RELAÇÕES:
A -> B (tipo_da_relacao)
B -> C (tipo_da_relacao)

EXTRAIA SOMENTE O QUE ESTÁ NO TEXTO (não invente).

TEXTO:
{chunk_text}
"""
    return llm.invoke(prompt)


# -------------------------
# Construção do grafo
# -------------------------
def build_graph(pdf_dir: str = PDF_DIR, save_path: str = GRAFO_FILE, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, verbose=True):
    """
    Constrói grafo a partir dos PDFs e salva em save_path.
    Retorna (G, metadata) onde metadata relaciona node ids a textos (opcional).
    """
    if verbose:
        print("🔧 Iniciando build_graph")
        start_total = time.time()

    texts = _read_pdfs(pdf_dir)
    if verbose:
        print(f"📘 Documentos carregados: {len(texts)}")

    chunks = _make_chunks(texts, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if verbose:
        print(f"✂️ Chunks gerados: {len(chunks)}")

    G = nx.DiGraph()
    node_text_map = {}  # id -> text

    start = time.time()
    for i, chunk in enumerate(chunks, start=1):
        t0 = time.time()
        try:
            resp = _extract_from_chunk(chunk.page_content)
        except Exception as e:
            print(f"⚠️ Erro LLM no chunk {i}: {e}")
            continue

        # parse resposta simples
        linhas = [l.strip() for l in resp.splitlines() if l.strip() != ""]
        entidades = []
        relacoes = []
        for linha in linhas:
            if linha.lower().startswith("entidades:"):
                left = linha.split(":", 1)[1]
                entidades = [e.strip() for e in left.split(",") if e.strip()]
            elif "->" in linha:
                relacoes.append(linha)

        # adicionar nós (usar o nome texto como id primário)
        for ent in entidades:
            if ent:
                G.add_node(ent)
                # guardar trecho de evidência (primeiros 300 chars)
                if ent not in node_text_map:
                    node_text_map[ent] = chunk.page_content[:300]

        for r in relacoes:
            if "(" in r and "->" in r:
                try:
                    origem = r.split("->")[0].strip()
                    destino = r.split("->")[1].split("(")[0].strip()
                    tipo = r.split("(")[1].replace(")", "").strip()
                    G.add_edge(origem, destino, tipo=tipo)
                except Exception:
                    # parsing tolerante
                    continue

        t1 = time.time()
        if verbose and i % 50 == 0:
            print(f"  processed {i}/{len(chunks)} chunks — last took {t1 - t0:.2f}s")

    total = time.time() - start_total if verbose else None

    # salvar
    with open(save_path, "wb") as f:
        pickle.dump({"graph": G, "meta": node_text_map, "created_at": time.time()}, f)

    if verbose:
        print(f"✅ Grafo salvo em {save_path}")
        print(f"⏳ Tempo total build_graph: {time.time() - start_total:.2f} s")

    return G, node_text_map


# -------------------------
# Load salvo (rápido)
# -------------------------
def load_graph(path: str = GRAFO_FILE):
    if not os.path.exists(path):
        return None, None
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data.get("graph"), data.get("meta")


# -------------------------
# Busca simples no grafo + resposta LLM
# -------------------------
def ask(query: str, grafo_path: str = GRAFO_FILE, top_n: int = 10):
    """
    Busca melhorada usando fuzzy matching.
    Não reconstrói o grafo. Apenas melhora a busca.
    """
    import difflib

    G, meta = load_graph(grafo_path)
    if G is None:
        return ("ERRO_GRAFO_NAO_EXISTE",
                f"O grafo salvo em '{grafo_path}' não existe. "
                "Execute build_graph() antes.")

    q = query.lower()

    # -------------------------------
    # 1) BUSCA EXATA (caso exista)
    # -------------------------------
    encontrados = [n for n in G.nodes if q in n.lower()]

    # -------------------------------
    # 2) BUSCA NO TEXTO DE EVIDÊNCIA
    # -------------------------------
    if not encontrados and meta:
        encontrados = [n for n, txt in meta.items()
                       if txt and q in txt.lower()]

    # -------------------------------
    # 3) FUZZY MATCH (NOVO!)
    # - Mesmo que não apareça substring exata,
    #   encontra nós semânticamente próximos.
    # -------------------------------
    if not encontrados:
        nomes_nodes = list(G.nodes)
        nomes_lower = [n.lower() for n in nomes_nodes]

        similares = difflib.get_close_matches(q, nomes_lower, n=10, cutoff=0.3)

        encontrados = [nomes_nodes[nomes_lower.index(s)] for s in similares]

    # -------------------------------
    # Nada encontrado → resposta padrão
    # -------------------------------
    if not encontrados:
        return ("SEM_RESULTADOS",
                f"Não encontrei nós relacionados a '{query}' no grafo.")

    # Montagem do contexto (arestas)
    contexto = []
    count = 0
    for n in encontrados:
        for u, v, data in G.out_edges(n, data=True):
            contexto.append(f"{u} -> {v} ({data.get('tipo','')})")
            count += 1
            if count >= top_n:
                break
        if count >= top_n:
            break

    contexto_text = "\n".join(contexto) if contexto else "Sem arestas relacionadas."

    # Chamada ao LLM
    prompt = f"""
Considere SOMENTE as relações abaixo extraídas do grafo de conhecimento:

{contexto_text}

Pergunta: {query}

Responda de forma objetiva e baseada APENAS no grafo.
Se não houver informação suficiente, diga isso.
"""
    llm = _get_llm()
    try:
        resposta = llm.invoke(prompt)
    except Exception as e:
        return ("ERRO_LLM", f"Erro ao chamar LLM: {e}")

    return ("OK", resposta)


# -------------------------
# Execução como script: build + salvar
# -------------------------
if __name__ == "__main__":
    print("⚠️ Você está executando Graph_RAG.py como script e irá (re)construir o grafo — isso pode levar MUITO tempo.")
    confirma = input("Deseja continuar e (re)construir o grafo agora? (s/N): ").strip().lower()
    if confirma == "s":
        build_graph()
    else:
        print("Saindo sem construir o grafo. Para construir rode build_graph() programaticamente.")
