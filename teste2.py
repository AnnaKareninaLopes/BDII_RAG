from Graph_RAG import load_graph, graph_query

G, meta = load_graph()

pergunta = "O que é um transformer em IA?"
res = graph_query(G, pergunta)

print("RESPOSTAS DO GRAPH-RAG:")
print(res)
