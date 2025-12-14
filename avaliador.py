import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import json
from langchain_community.chat_models import ChatOllama

# ------------------------------
# CONFIGURAÇÃO DO MODELO OLLAMA
# ------------------------------
llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0.0
)

# ------------------------------
# CARREGAR CSV
# ------------------------------
df = pd.read_csv("comparacao_saida/todos_resultados.csv")

print("Colunas detectadas:", df.columns)

# Garantir que as colunas importantes existem
for col in ["metodo", "pergunta", "resposta"]:
    if col not in df.columns:
        raise ValueError(f"❌ ERRO: A coluna obrigatória '{col}' não está no CSV!")

# ------------------------------
# AVALIADOR VIA LLM
# ------------------------------
def avaliar(pergunta, resposta):

    prompt = f"""
Avalie a resposta abaixo para a pergunta dada.

Retorne APENAS o seguinte JSON:

{{
"clareza": <0-10>,
"relevancia": <0-10>,
"precisao": <0-10>,
"completude": <0-10>,
"final": <0-10>,
"justificativa": "<texto curto>"
}}

Pergunta:
{pergunta}

Resposta:
{resposta}
"""

    out = llm.invoke(prompt).content.strip()

    try:
        # Extrair JSON com regex
        json_text = re.search(r"\{.*\}", out, re.DOTALL).group(0)
        data = json.loads(json_text)

        # converter tudo para número
        for key in ["clareza", "relevancia", "precisao", "completude", "final"]:
            data[key] = float(data[key])

        return data

    except Exception:
        print("⚠ Erro ao interpretar resposta LLM:")
        print(out)
        return {
            "clareza": 0,
            "relevancia": 0,
            "precisao": 0,
            "completude": 0,
            "final": 0,
            "justificativa": "Erro ao interpretar saída."
        }


# ------------------------------
# LOOP DE AVALIAÇÃO
# ------------------------------
avaliacoes = []

print("\n⏳ Avaliando respostas RAG...\n")

for _, row in df.iterrows():
    notas = avaliar(row["pergunta"], row["resposta"])
    notas["metodo"] = row["metodo"]
    notas["pergunta"] = row["pergunta"]  # <-- CORREÇÃO CRÍTICA
    avaliacoes.append(notas)

df_av = pd.DataFrame(avaliacoes)
df_av.to_csv("avaliacao_llm.csv", index=False)

print("🏁 Avaliação concluída! Arquivo 'avaliacao_llm.csv' salvo.")


# ------------------------------
# GERAÇÃO DE GRÁFICOS
# ------------------------------

print("\n📊 Gerando gráficos...\n")

# GRÁFICO A
plt.figure(figsize=(8, 5))

if df_av["final"].notnull().sum() > 0:
    sns.histplot(df_av["final"], bins=10)
else:
    print("⚠ Aviso: Nenhuma nota final válida para plotar.")

plt.title("Distribuição das Notas Finais")
plt.xlabel("Nota Final")
plt.ylabel("Frequência")
plt.tight_layout()
plt.savefig("grafico_distribuicao_notas.png")
plt.close()

# GRÁFICO B
plt.figure(figsize=(10, 6))
sns.boxplot(data=df_av, x="metodo", y="final")
plt.title("Comparação de Qualidade por Método RAG")
plt.xlabel("Método")
plt.ylabel("Nota Final")
plt.tight_layout()
plt.savefig("grafico_comparacao_metodos.png")
plt.close()

# GRÁFICO C — tabela
plt.figure(figsize=(14, len(df_av) * 0.4))
fig, ax = plt.subplots(figsize=(14, len(df_av) * 0.4))
ax.axis("off")

tbl = ax.table(
    cellText=df_av[["metodo", "pergunta", "final"]].values,
    colLabels=["Método", "Pergunta", "Nota Final"],
    loc="center",
)

tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1, 1.5)

plt.savefig("tabela_avaliacao.png", bbox_inches="tight")
plt.close()

print("📊 Gráficos gerados com sucesso:")
print("- grafico_distribuicao_notas.png")
print("- grafico_comparacao_metodos.png")
print("- tabela_avaliacao.png")
