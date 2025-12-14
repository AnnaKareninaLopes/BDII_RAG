# comparacao_rags.py
# ==============================================================#
# - Executa cada script/módulo em ordem controlada
# - Tenta várias formas de invocação (ask, ask_graph, main)
# - Captura exceções e stdout (assim não perde resultados)
# - Gera CSVs e gráficos, mesmo que alguns métodos falhem
# ==============================================================#

import os
import time
import importlib.util
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from contextlib import redirect_stdout
import io
import traceback

METODOS = {
    "rag_bm25": "rag_bm25.py",
    "RAG_Simples": "RAG_Simples.py",
    "LightRAG": "LightRAG.py",
    "Graph_RAG": "Graph_RAG.py"
}

PERGUNTAS = [
    "O que são transformers?",
    "O que é um modelo generativo?",
    "Explique o que é RAG.",
    "O que é um embedding?"
]

PASTA_SAIDA = "comparacao_saida"
os.makedirs(PASTA_SAIDA, exist_ok=True)

# Importador seguro
def importar_modulo(path_script):
    name = os.path.basename(path_script).replace(".py", "")
    spec = importlib.util.spec_from_file_location(name, path_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def executar_pergunta_no_modulo(modulo, pergunta, timeout=None):
    """
    Tenta, na ordem:
     - módulo.ask(pergunta)
     - módulo.ask_graph(pergunta)
     - módulo.responder(pergunta, ...) -> não suportado em geral
     - módulo.main() (captura stdout)
    Retorna dict com: success(bool), result(str), error(str), elapsed(float)
    """
    start = time.time()
    result_text = ""
    error_text = None
    success = False

    # 1) ask / ask_graph
    try:
        if hasattr(modulo, "ask"):
            maybe = modulo.ask(pergunta)
            # se ask retorna tupla (status, text) no Graph, normalize
            if isinstance(maybe, tuple) and len(maybe) == 2 and maybe[0] in ("OK", "ERRO_GRAFO_NAO_EXISTE", "SEM_RESULTADOS", "ERRO_LLM"):
                status, text = maybe
                result_text = text
                success = (status == "OK")
            else:
                result_text = maybe
                success = True
            elapsed = time.time() - start
            return {"success": success, "result": str(result_text), "error": None, "elapsed": elapsed}
    except Exception as e:
        error_text = f"ask() error: {e}\n{traceback.format_exc()}"

    # 2) ask_graph
    try:
        if hasattr(modulo, "ask_graph"):
            maybe = modulo.ask_graph(pergunta)
            result_text = maybe
            elapsed = time.time() - start
            return {"success": True, "result": str(result_text), "error": None, "elapsed": elapsed}
    except Exception as e:
        error_text = (error_text or "") + f"\nask_graph() error: {e}\n{traceback.format_exc()}"

    # 3) function named 'responder' that maybe expects fixed internals: skip (hard to call)
    # 4) main() — roda e captura stdout
    try:
        if hasattr(modulo, "main"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                try:
                    modulo.main()
                except SystemExit:
                    # alguns mains chamam sys.exit
                    pass
            output = buf.getvalue()
            elapsed = time.time() - start
            return {"success": True, "result": str(output), "error": None, "elapsed": elapsed}
    except Exception as e:
        error_text = (error_text or "") + f"\nmain() error: {e}\n{traceback.format_exc()}"

    # se chegou aqui, falhou em tudo
    elapsed = time.time() - start
    return {"success": False, "result": "", "error": error_text or "Nenhum método de execução compatível encontrado", "elapsed": elapsed}

resultados = []

for metodo, arquivo in METODOS.items():
    path = os.path.abspath(arquivo)
    print("\n" + "="*50)
    print(f"🔵 Rodando método: {metodo} ({arquivo})")
    print("="*50 + "\n")

    t0 = time.time()
    try:
        modulo = importar_modulo(path)
        import_time = time.time() - t0
    except Exception as e:
        import_time = time.time() - t0
        print(f"❌ Erro ao importar {arquivo}: {e}")
        for pergunta in PERGUNTAS:
            resultados.append({
                "metodo": metodo,
                "arquivo": arquivo,
                "pergunta": pergunta,
                "tempo_import": import_time,
                "tempo_resposta": None,
                "tamanho_resposta": 0,
                "resposta": "",
                "erro": f"ImportError: {e}",
                "timestamp": datetime.now().isoformat()
            })
        continue

    print(f"⏳ Tempo de importação: {import_time:.2f} s")

    for pergunta in PERGUNTAS:
        print(f"👉 Executando pergunta: {pergunta}")
        try:
            out = executar_pergunta_no_modulo(modulo, pergunta)
            tempo = out["elapsed"]
            resp_text = out["result"] or ""
            erro = out["error"]
            sucesso = out["success"]
            tamanho = len(resp_text)

            if not sucesso:
                print(f"⚠️ Falha ao executar pergunta no método {metodo}: {erro}")

            print(f"⏱️ Tempo resposta: {tempo:.2f}s — tamanho: {tamanho}")

            resultados.append({
                "metodo": metodo,
                "arquivo": arquivo,
                "pergunta": pergunta,
                "tempo_import": import_time,
                "tempo_resposta": tempo,
                "tamanho_resposta": tamanho,
                "resposta": resp_text,
                "erro": erro,
                "timestamp": datetime.now().isoformat()
            })
        except Exception as e:
            print(f"❌ Erro inesperado ao executar pergunta: {e}\n{traceback.format_exc()}")
            resultados.append({
                "metodo": metodo,
                "arquivo": arquivo,
                "pergunta": pergunta,
                "tempo_import": import_time,
                "tempo_resposta": None,
                "tamanho_resposta": 0,
                "resposta": "",
                "erro": f"UnexpectedError: {e}",
                "timestamp": datetime.now().isoformat()
            })

df = pd.DataFrame(resultados)
csv_path = os.path.join(PASTA_SAIDA, "resultados_novos.csv")
df.to_csv(csv_path, index=False)
print(f"\n✅ Resultados salvos em {csv_path}")

for metodo in df["metodo"].unique():
    dados = df[df["metodo"] == metodo]
    # ignorar linhas sem tempo
    dados_plot = dados.dropna(subset=["tempo_resposta"])
    if dados_plot.empty:
        continue
    plt.figure(figsize=(8, 3.5))
    plt.bar(dados_plot["pergunta"], dados_plot["tempo_resposta"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Tempo (s)")
    plt.title(f"Tempo por Pergunta — {metodo}")
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_SAIDA, f"grafico_{metodo}.png"))
    plt.close()

pivot = df.pivot_table(index="pergunta", columns="metodo", values="tempo_resposta", aggfunc="mean")
if not pivot.empty:
    plt.figure(figsize=(12, 5))
    pivot.plot(kind="bar")
    plt.ylabel("Tempo (s)")
    plt.title("Comparação de tempo entre métodos por pergunta")
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_SAIDA, "comparativo_por_pergunta.png"))
    plt.close()

medias = df.groupby("metodo")["tempo_resposta"].mean()
if not medias.empty:
    plt.figure(figsize=(8, 5))
    plt.bar(medias.index, medias.values)
    plt.ylabel("Tempo (s)")
    plt.title("Tempo médio por método")
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_SAIDA, "comparativo_medias.png"))
    plt.close()
    medias.to_csv(os.path.join(PASTA_SAIDA, "resumo_por_metodo.csv"))

if not medias.empty:
    labels = medias.index.tolist()
    stats = medias.values
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    stats = np.concatenate((stats, [stats[0]]))
    angles += angles[:1]
    plt.figure(figsize=(6, 6))
    plt.polar(angles, stats)
    plt.fill(angles, stats, alpha=0.3)
    plt.xticks(angles[:-1], labels)
    plt.title("Radar — Comparação de tempos médios dos métodos")
    plt.savefig(os.path.join(PASTA_SAIDA, "comparativo_radar.png"))
    plt.close()

print("\n✅ FINALIZADO! CSVs e gráficos (parciais) salvos em:", os.path.abspath(PASTA_SAIDA))
