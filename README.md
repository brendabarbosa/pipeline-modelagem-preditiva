# Previsão de adoção de cães e gatos

Trabalho prático da disciplina IA004 — Aprendizado de Máquina Supervisionado (UFRGS).

**Grupo:** Brenda Anghinoni Barbosa e Mayra Camargo Cademartori

## Sobre o projeto

O modelo estima, no momento em que um cão ou gato entra no abrigo, a probabilidade de ele ser adotado. A ideia é ajudar a equipe a identificar quem tem menos chance e precisa de apoio extra, como divulgação ou lar temporário. Ele não deve ser usado para decidir o destino de um animal.

- **Dados:** [Austin Animal Center Shelter Intakes and Outcomes](https://www.kaggle.com/datasets/aaronschlegel/austin-animal-center-shelter-intakes-and-outcomes) (Kaggle), de 2013 a 2018. Após o recorte, são 52.890 animais: 42.276 no treino e 10.614 no teste.
- **Alvo:** `adopted` (55,7% adotados).
- **Modelo final:** média das probabilidades (*soft voting*) de um Random Forest e um HistGradientBoosting, em um `Pipeline` único do scikit-learn, com limiar de decisão de 0,60.
- **Escolha do modelo:** 9 modelos comparados por validação cruzada, 6 deles otimizados com validação cruzada aninhada, com testes de Friedman e Wilcoxon.

| Resultado no teste | Valor |
|---|---|
| AUC-ROC | 0,737 |
| Acurácia balanceada | 0,675 |
| Recall dos não adotados | 0,656 |
| Recall dos adotados | 0,694 |

O desempenho é moderado e varia entre grupos (por exemplo, entre cães e gatos). A análise por grupo, as limitações e os cuidados de uso estão no [model card](model_card/Model_Card_IA004.pdf).

## Vídeo da apresentação

A apresentação do trabalho está no YouTube: <https://youtu.be/CS7m_xfihEA>

## Como rodar o dashboard

O dashboard roda no seu computador e já usa o modelo treinado: não é preciso executar o notebook antes. Requer **Python 3.12 ou mais recente**.

1. Baixe o repositório e entre na pasta:

   ```bash
   git clone https://github.com/brendabarbosa/pipeline-modelagem-preditiva.git
   cd pipeline-modelagem-preditiva
   ```

2. Crie e ative um ambiente virtual:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # no Windows: .venv\Scripts\activate
   ```

3. Instale as dependências. O scikit-learn precisa ser a versão 1.10.0, a mesma que salvou o modelo:

   ```bash
   pip install scikit-learn==1.10.0 pandas==3.1.1
   ```

4. Inicie o dashboard:

   ```bash
   python dashboard/app.py
   ```

5. Quando o terminal mostrar `Dashboard em http://localhost:8000`, abra <http://localhost:8000> no navegador.

Na página, preencha os dados do animal na entrada. A cada mudança, ela atualiza a probabilidade de adoção, o que mais pesa na previsão, o efeito da idade e a posição do animal em relação aos do teste.


- **Erro ao carregar o modelo:** confira se o ambiente virtual está ativo e se a versão do scikit-learn é a 1.10.0.
- **`Address already in use`:** a porta 8000 está ocupada. Feche o outro programa ou mude `PORTA` em `dashboard/app.py`.

## Como rodar o notebook

O notebook [IA004_Entrega_Final_Completa.ipynb](IA004_Entrega_Final_Completa.ipynb) já está salvo com os resultados. Para executá-lo de novo:

- **Google Colab:** basta abrir o notebook e executar as células. A primeira baixa o repositório e ajusta a versão do scikit-learn.
- **No computador:** no mesmo ambiente virtual do dashboard, instale também:

  ```bash
  pip install jupyter kagglehub matplotlib seaborn scipy statsmodels
  ```

Os dados brutos são baixados do Kaggle pelo próprio notebook. A etapa mais demorada é a validação cruzada aninhada (seção 5.2 da Parte 2), que levou cerca de 17 minutos na nossa execução. Executar tudo sobrescreve os arquivos gerados, inclusive o modelo do dashboard.

## Estrutura do repositório

| Arquivo ou pasta | Conteúdo |
|---|---|
| `IA004_Entrega_Final_Completa.ipynb` | Trabalho completo: análise exploratória, pré-processamento, modelagem, otimização e avaliação |
| `dashboard/` | Servidor (`app.py`), página (`index.html`), modelo treinado (`modelo_final.joblib`) e opções do formulário (`opcoes.json`) |
| `model_card/` | Model card em PDF e HTML |
| `X_*_raw.csv`, `y_*.csv` | Conjuntos de treino e teste; o dashboard também os usa |
| `X_*_prep.csv`, `preprocessor.pkl` | Dados pré-processados e pré-processador da Parte 1 |
| `split_entrega_parcial.csv`, `split_ids.csv` | Divisão treino/teste da entrega parcial e da final |
| `IA004 - Enunciado - Trabalho Prático.pdf` | Enunciado do trabalho |
