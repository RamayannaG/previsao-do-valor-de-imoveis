🏠 Projeto Integrador - Unifacisa

Grupo: Ramayanna Cunha e Rayonnara Cunha
Questão 6 (Avançado) — Previsão do Valor de Imóveis

📘 Descrição do Projeto

Uma imobiliária deseja prever o valor de imóveis com base em características como localização, número de quartos, tamanho do terreno, entre outros.

🎯 Objetivos:

Utilizar um dataset de preços de imóveis (California Housing do Scikit-Learn).

Aplicar técnicas de feature engineering para melhorar o desempenho do modelo.

Testar diferentes algoritmos de regressão:

Regressão Linear

XGBoost

Rede Neural Artificial (ANN)

Avaliar os modelos com métricas como RMSE e R².

❓Pergunta:

Qual modelo teve menor erro de previsão? Como otimizar ainda mais o desempenho?

🧰 Bibliotecas Utilizadas
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

📊 1. Carregamento e Exploração dos Dados
# Carregamos o dataset California Housing
data = fetch_california_housing(as_frame=True)
df = data.frame

# Visualização inicial do dataset
print("Visualização inicial do dataset:")
display(df.head())

# Informações gerais
print("\nInformações do dataset:")
print(df.info())

# Estatísticas descritivas
print("\nEstatísticas descritivas:")
display(df.describe())

🔍 Visualização das correlações
# Mapa de calor das correlações
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlação entre as variáveis')
plt.show()

# Relação entre variáveis (amostra pequena para performance)
sns.pairplot(df.sample(500))
plt.show()

⚙️ 2. Engenharia de Atributos e Pré-processamento
# Criamos novas features para enriquecer o modelo
df['MedInc_Log'] = np.log(df['MedInc'] + 1)
df['Rooms_per_House'] = df['AveRooms'] / df['HouseAge']
df['Bedrooms_per_Room'] = df['AveBedrms'] / df['AveRooms']

# Separação das variáveis independentes (X) e alvo (y)
X = df.drop(columns=['MedHouseVal'])
y = df['MedHouseVal']

# Divisão em dados de treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Padronização dos dados
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

🧮 3. Modelagem e Treinamento
🔹 Regressão Linear
# Treinamento do modelo de Regressão Linear
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

# Previsões e métricas
y_pred_lr = lr_model.predict(X_test_scaled)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)

print(f"Regressão Linear - RMSE: {rmse_lr:.4f}, R²: {r2_lr:.4f}")

🔹 Rede Neural Artificial (MLPRegressor)
# Modelo de Rede Neural Multicamadas
ann_model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
ann_model.fit(X_train_scaled, y_train)

# Avaliação
y_pred_ann = ann_model.predict(X_test_scaled)
rmse_ann = np.sqrt(mean_squared_error(y_test, y_pred_ann))
r2_ann = r2_score(y_test, y_pred_ann)

print(f"Rede Neural (ANN) - RMSE: {rmse_ann:.4f}, R²: {r2_ann:.4f}")

🔹 XGBoost Regressor
# Modelo baseado em árvores de decisão otimizadas
xgb_model = XGBRegressor(
    random_state=42,
    n_estimators=200,      # número de árvores
    learning_rate=0.1,     # taxa de aprendizado
    max_depth=4,           # profundidade das árvores
    subsample=0.8,         # fração de amostras usadas por árvore
    colsample_bytree=0.8   # fração de colunas usadas por árvore
)

# Treinamento
xgb_model.fit(X_train_scaled, y_train)

# Avaliação
y_pred_xgb = xgb_model.predict(X_test_scaled)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
r2_xgb = r2_score(y_test, y_pred_xgb)

print(f"XGBoost - RMSE: {rmse_xgb:.4f}, R²: {r2_xgb:.4f}")

📈 4. Comparação dos Modelos
# Tabela comparativa com os resultados
resultados = pd.DataFrame({
    'Modelo': ['Regressão Linear', 'Rede Neural (MLP)', 'XGBoost'],
    'RMSE': [rmse_lr, rmse_ann, rmse_xgb],
    'R²': [r2_lr, r2_ann, r2_xgb]
})

# Ordenar do menor erro para o maior
resultados.sort_values(by='RMSE', ascending=True, inplace=True)
print("Comparativo dos Modelos:\n")
display(resultados)

# Visualização gráfica
plt.figure(figsize=(8,5))
sns.barplot(data=resultados, x='Modelo', y='RMSE')
plt.title('Comparação de Desempenho - RMSE por Modelo')
plt.ylabel('Erro Médio Quadrático (RMSE)')
plt.xlabel('Modelo')
plt.show()

💾 5. Salvando o Melhor Modelo (.pkl)
# Identificar e salvar o modelo com melhor desempenho
melhor_modelo_nome = resultados.iloc[0]['Modelo']

# Escolher o modelo correspondente
if melhor_modelo_nome == 'Regressão Linear':
    melhor_modelo_obj = lr_model
elif melhor_modelo_nome == 'Rede Neural (MLP)':
    melhor_modelo_obj = ann_model
else:
    melhor_modelo_obj = xgb_model

# Salvar o modelo em arquivo .pkl
joblib.dump(melhor_modelo_obj, 'melhor_modelo.pkl')
print(f"Modelo '{melhor_modelo_nome}' salvo como 'melhor_modelo.pkl' com sucesso!")

📤 6. Carregando o Modelo Salvo (opcional)
# Recarregar o modelo salvo e fazer previsões
modelo_carregado = joblib.load('melhor_modelo.pkl')

# Fazer previsões de teste
y_pred_teste = modelo_carregado.predict(X_test_scaled[:5])

print("Previsões do modelo carregado:")
print(y_pred_teste)

🧠 7. Conclusões e Sugestões de Melhoria

Modelo com melhor desempenho:

🏆 XGBoost

Métricas de desempenho:

RMSE: 0.4857

R²: 0.8200

🔧 Possíveis Otimizações Futuras:

Ajustar hiperparâmetros (GridSearchCV ou RandomizedSearchCV).

Criar novas variáveis derivadas (feature engineering).

Aplicar normalizações mais adequadas.

Aumentar o número de estimadores no XGBoost e usar early stopping.

Implementar cross-validation para validações mais robustas.

📎 Arquivos Gerados

melhor_modelo.pkl → Modelo treinado salvo em formato binário.

README.md → Documentação do projeto.

🧩 Tecnologias Utilizadas

Python 3.10+

Scikit-Learn

XGBoost

Matplotlib / Seaborn

Joblib
