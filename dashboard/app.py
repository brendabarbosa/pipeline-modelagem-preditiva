"""Dashboard do modelo final (bônus da Entrega Final de IA004).

Carrega o modelo serializado na seção 7 do notebook (modelo_final.joblib) e devolve a
probabilidade de adoção para os valores escolhidos na página, a cada mudança.

Uso, na raiz do repositório e com o mesmo ambiente Python do notebook
(o scikit-learn precisa ser da mesma versão que salvou o modelo):

    python dashboard/app.py

e abrir http://localhost:8000 no navegador. Só usa a biblioteca padrão, pandas e scikit-learn.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import __main__
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import recall_score

PASTA = Path(__file__).resolve().parent
RAIZ  = PASTA.parent
SEED  = 67
PORTA = 8000


# O Pipeline salvo guarda referências a duas funções definidas no notebook (no módulo __main__):
# mi_score (seleção de atributos, 2.1) e pior_recall (critério do limiar, 5.6). Elas precisam
# existir com o mesmo nome para o joblib conseguir carregar o modelo. As cópias abaixo são iguais
# às do notebook. Na previsão, nenhuma das duas é chamada: o seletor e o limiar já estão ajustados.
def mi_score(X, y):
    discretas = np.array([len(np.unique(X[:, j])) <= 100 for j in range(X.shape[1])])
    return mutual_info_classif(X, y, discrete_features=discretas, random_state=SEED)


def pior_recall(y_true, y_pred):
    return recall_score(y_true, y_pred, average=None).min()


__main__.mi_score = mi_score          # garante os nomes em __main__ mesmo se o arquivo for importado
__main__.pior_recall = pior_recall

modelo = joblib.load(PASTA / "modelo_final.joblib")
info   = json.loads((PASTA / "opcoes.json").read_text(encoding="utf-8"))
COLUNAS = info["colunas"]
INTEIRAS = [c for c in info["faixas"] if c != "age_upon_intake_(days)"]
trava  = threading.Lock()             # uma previsão por vez (o servidor atende em threads)


def tipar(df):
    """Mesmos tipos do CSV de treino: idade float (pode faltar), demais numéricas int, o resto texto."""
    df = df[COLUNAS].copy()
    df["age_upon_intake_(days)"] = pd.to_numeric(df["age_upon_intake_(days)"], errors="coerce")
    for col in INTEIRAS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(info["padrao"][col]).astype(int)
    for col in COLUNAS:
        if col not in info["faixas"]:
            df[col] = df[col].where(df[col].notna() & (df[col] != ""), np.nan)
    return df


def prob(df):
    with trava:
        return modelo.predict_proba(tipar(df))[:, 1]


# ---------------------------------------------------------------- dados de referência (só treino)
treino = pd.read_csv(RAIZ / "X_train_raw.csv", index_col="animal_id_intake")

# Raças e cores por espécie: a página mostra só as que existem para cães ou para gatos
por_especie = {col: {esp: d[col].value_counts().index.tolist() for esp, d in treino.groupby("animal_type")}
               for col in ["breed_main", "color_main"]}

# "Animal típico" de cada espécie: moda nas categóricas e mediana nas numéricas, só do treino.
# É a referência do gráfico "o que mais pesa": cada atributo do animal é trocado pelo valor típico.
tipicos = {}
for esp, d in treino.groupby("animal_type"):
    t = {}
    for col in COLUNAS:
        if col in info["faixas"] and col not in ("breed_mix", "color_multi"):
            t[col] = float(d[col].median())
        else:
            t[col] = d[col].mode()[0]
    t["animal_type"] = esp
    tipicos[esp] = {k: (v.item() if hasattr(v, "item") else v) for k, v in t.items()}

prob_tipico = {esp: float(p) for esp, p in zip(tipicos, prob(pd.DataFrame(list(tipicos.values()))))}

# Atributos que entram no gráfico de efeitos (hora e dia da semana não são usados pelo modelo)
EFEITOS = ["age_upon_intake_(days)", "intake_condition", "intake_type", "breed_main", "breed_mix",
           "color_main", "color_multi", "sex", "neutered", "intake_year", "intake_month", "prior_stays"]

# ---------------------------------------------------------------- contexto: previsões no teste
# O mesmo modelo final, aplicado ao teste já avaliado na seção 6 (nada é escolhido aqui):
# serve só para mostrar onde o animal digitado fica entre os animais reais do teste.
X_teste = pd.read_csv(RAIZ / "X_test_raw.csv", index_col="animal_id_intake")
y_teste = pd.read_csv(RAIZ / "y_test.csv")["adopted"].to_numpy()
p_teste = prob(X_teste)
BORDAS  = np.linspace(0, 1, 26)       # 25 faixas de 4 pontos percentuais
histograma = {
    "bordas":      BORDAS.tolist(),
    "adotado":     np.histogram(p_teste[y_teste == 1], BORDAS)[0].tolist(),
    "nao_adotado": np.histogram(p_teste[y_teste == 0], BORDAS)[0].tolist(),
    "n":           int(len(y_teste)),
}
p_ordenado = np.sort(p_teste)

# Grade de idades (em dias) para a curva "probabilidade × idade": 0 a 20 anos, de 3 em 3 meses
IDADES = np.arange(0, 20.01, 0.25) * 365


def prever(valores):
    atual = {col: valores.get(col, info["padrao"][col]) for col in COLUNAS}
    tipico = tipicos.get(atual["animal_type"], tipicos["Dog"])

    linhas = [atual]
    # Curva: o mesmo animal com idades diferentes
    linhas += [{**atual, "age_upon_intake_(days)": d} for d in IDADES]
    # Efeitos: o mesmo animal com UM atributo trocado pelo valor típico da espécie
    linhas += [{**atual, col: tipico[col]} for col in EFEITOS]
    p = prob(pd.DataFrame(linhas))   # uma única chamada ao modelo

    p0 = float(p[0])
    curva = p[1:1 + len(IDADES)]
    troca = p[1 + len(IDADES):]
    return {
        "prob":    p0,
        "classe":  int(p0 >= info["limiar"]),   # mesmo critério do predict() com o limiar ajustado
        "limiar":  info["limiar"],
        # Fração dos animais do teste com probabilidade menor que a deste animal
        "percentil": float(np.searchsorted(p_ordenado, p0) / len(p_ordenado)),
        "curva":   [[float(d) / 365, float(q)] for d, q in zip(IDADES, curva)],
        "efeitos": [{"col": col, "tipico": tipico[col], "prob_tipico": float(q), "delta": p0 - float(q)}
                    for col, q in zip(EFEITOS, troca)],
    }


class Handler(BaseHTTPRequestHandler):
    def _responder(self, corpo, tipo, status=200):
        dados = corpo.encode("utf-8") if isinstance(corpo, str) else corpo
        self.send_response(status)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._responder((PASTA / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/opcoes":
            corpo = {**info, "por_especie": por_especie, "tipicos": tipicos,
                     "prob_tipico": prob_tipico, "histograma": histograma}
            self._responder(json.dumps(corpo, ensure_ascii=False), "application/json; charset=utf-8")
        else:
            self._responder("Não encontrado", "text/plain; charset=utf-8", 404)

    def do_POST(self):
        if self.path != "/prever":
            self._responder("Não encontrado", "text/plain; charset=utf-8", 404)
            return
        try:
            tamanho = int(self.headers.get("Content-Length", 0))
            valores = json.loads(self.rfile.read(tamanho) or b"{}")
            self._responder(json.dumps(prever(valores)), "application/json; charset=utf-8")
        except Exception as erro:          # devolve o erro para a página em vez de derrubar o servidor
            self._responder(json.dumps({"erro": str(erro)}), "application/json; charset=utf-8", 400)

    def log_message(self, *args):          # sem uma linha de log por requisição
        pass


if __name__ == "__main__":
    servidor = ThreadingHTTPServer(("127.0.0.1", PORTA), Handler)
    print(f"Modelo: {info['modelo']} | limiar {info['limiar']:.2f}")
    print(f"Dashboard em http://localhost:{PORTA}  (Ctrl+C para parar)")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
