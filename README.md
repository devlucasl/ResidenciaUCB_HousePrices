# Machine Learning (Regressão) — House Prices

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devlucasl/ResidenciaUCB_HousePrices/blob/main/ResidenciaUCB_HousePrices_%5BLucasGabriel%5D.ipynb)

Projeto de **Machine Learning para regressão**, desenvolvido a partir do dataset **House Prices: Advanced Regression Techniques**, disponibilizado no Kaggle.

O objetivo é construir um modelo capaz de prever o valor de venda de imóveis (`SalePrice`) a partir de características como área, qualidade da construção, localização, número de cômodos, garagem, ano de construção, entre outras informações.

---

## Objetivo

O projeto tem como principal objetivo aplicar técnicas de **Análise de Dados e Machine Learning** para estimar o preço de venda de imóveis.

O notebook contempla todo o fluxo de desenvolvimento de um modelo preditivo:

* carregamento e exploração dos dados;
* análise estatística e visual;
* identificação de dados ausentes;
* análise de correlação entre as variáveis;
* tratamento e transformação das features;
* tratamento da assimetria dos dados;
* codificação de variáveis categóricas;
* treinamento de modelos de regressão;
* validação cruzada;
* comparação dos modelos;
* combinação das previsões;
* geração do arquivo final para submissão.

---

## 📊 Dataset

O projeto utiliza o conjunto de dados da competição:

**Kaggle — House Prices: Advanced Regression Techniques**

https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

O dataset é baseado em informações de imóveis residenciais de **Ames, Iowa, Estados Unidos**.

### Dados de treinamento

* **1.460 registros**
* **81 colunas**
* variável alvo: `SalePrice`

### Dados de teste

* **1.459 registros**
* **80 colunas**

A variável `SalePrice` não está presente no conjunto de teste e deve ser prevista pelo modelo.

---

## Análise Exploratória dos Dados

O notebook realiza uma análise exploratória para entender o comportamento das variáveis antes da etapa de modelagem.

Entre as análises realizadas estão:

* dimensões dos datasets;
* tipos das variáveis;
* estatísticas descritivas;
* distribuição da variável `SalePrice`;
* análise de correlação;
* visualização das principais relações entre features e preço;
* identificação de possíveis outliers;
* análise de valores ausentes;
* análise da distribuição das variáveis numéricas.

As visualizações são construídas principalmente com **Matplotlib** e **Seaborn**.

---

## Pré-processamento

Antes do treinamento dos modelos são realizadas diversas etapas de preparação dos dados.

### Valores ausentes

Os valores nulos são analisados tanto no conjunto de treinamento quanto no conjunto de teste, permitindo identificar as features que precisam de tratamento antes da modelagem.

### Transformação da variável alvo

Como `SalePrice` apresenta uma distribuição assimétrica, é aplicada uma transformação logarítmica:

```python
df_train["SalePrice"] = np.log1p(df_train["SalePrice"])
```

Essa transformação ajuda a aproximar a distribuição dos preços de uma distribuição normal e reduz a influência de valores extremos.

### Tratamento da assimetria

As variáveis numéricas são analisadas quanto ao nível de **skewness**.

No processamento realizado pelo notebook, **34 features numéricas** apresentaram assimetria elevada e foram consideradas para transformação.

São utilizadas ferramentas do **SciPy**, incluindo transformações baseadas em Box-Cox.

### One-Hot Encoding

As variáveis categóricas são convertidas para representação numérica utilizando:

```python
pd.get_dummies()
```

Após a codificação, o conjunto combinado de treino e teste possui **222 features**.

---

## 🤖 Modelos de Machine Learning

### Lasso Regression

Regressão linear com regularização **L1**, utilizada em conjunto com `RobustScaler`.

```python
Lasso(alpha=0.0005)
```

### ElasticNet

Combina regularização **L1 e L2**, também utilizando `RobustScaler`.

```python
ElasticNet(
    alpha=0.0005,
    l1_ratio=0.9
)
```

### Kernel Ridge Regression

Modelo de regressão utilizando Kernel Ridge com kernel polinomial.

```python
KernelRidge(
    alpha=0.6,
    kernel="polynomial",
    degree=2,
    coef0=2.5
)
```

### Gradient Boosting Regressor

Modelo baseado em boosting, utilizando múltiplas árvores sequenciais para reduzir os erros das previsões.

```python
GradientBoostingRegressor(
    n_estimators=3000,
    learning_rate=0.05,
    max_depth=4,
    max_features="sqrt",
    min_samples_leaf=15,
    min_samples_split=10,
    loss="huber"
)
```

O notebook também contém:

* XGBoost;
* LightGBM;
* Ridge Regression;
* Random Forest.

---

## 📏 Validação dos modelos

A avaliação é realizada utilizando **validação cruzada com 5 folds** através do `KFold`.

```python
KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

A métrica utilizada é baseada no erro quadrático médio aplicado aos valores transformados em log.

Como a variável alvo já está em escala logarítmica, o RMSE sobre `log(SalePrice)` corresponde ao conceito utilizado pelo **RMSLE — Root Mean Squared Logarithmic Error**.

---

## 📈 Resultados

Os resultados registrados durante a execução atual do notebook foram:

| Modelo            | RMSLE médio | Desvio padrão |
| ----------------- | ----------: | ------------: |
| Lasso             |  **0.1237** |        0.0172 |
| ElasticNet        |  **0.1238** |        0.0172 |
| Gradient Boosting |  **0.1245** |        0.0110 |

Os valores podem variar caso o processamento, os hiperparâmetros ou os dados utilizados sejam alterados.

---

## 🔗 Combinação dos modelos

Em vez de utilizar apenas um modelo para a previsão final, o projeto combina as previsões de:

* Lasso;
* ElasticNet;
* Gradient Boosting.

Após o treinamento, as previsões são convertidas novamente da escala logarítmica para a escala original por meio de:

```python
np.expm1()
```

A previsão final é obtida através da média simples dos três modelos:

```python
final_predictions = (
    lasso_pred +
    ENet_pred +
    Gboost_pred
) / 3
```

Essa estratégia busca aproveitar características diferentes dos modelos e reduzir a dependência de uma única técnica de regressão.

---

## 🛠️ Tecnologias utilizadas

O projeto utiliza principalmente:

* **Python**
* **Google Colab / Jupyter Notebook**
* **Pandas**
* **NumPy**
* **Matplotlib**
* **Seaborn**
* **SciPy**
* **Scikit-Learn**

Bibliotecas:

* **XGBoost**
* **LightGBM**

---


