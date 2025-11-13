import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Charger le dataset depuis le fichier CSV
df = pd.read_csv('dataset_laptop.csv')

# 2. Séparer les caractéristiques (X) et les étiquettes (y)
X = df[['Cpu_num', 'Ram_num', 'Gpu_num']]  # Caractéristiques
y = df['Label']  # Étiquettes

# 3. Diviser les données en ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---- Random Forest ----
# 4. Définir les paramètres pour GridSearchCV pour Random Forest
param_grid_rf = {
    'n_estimators': [50, 100, 200],  # Nombre d'arbres dans la forêt
    'max_depth': [None, 10, 20, 30],  # Profondeur maximale de l'arbre
    'min_samples_split': [2, 5, 10],  # Nombre minimum d'échantillons pour diviser un nœud
    'min_samples_leaf': [1, 2, 4]  # Nombre minimum d'échantillons pour être une feuille
}

# 5. Initialiser GridSearchCV pour RandomForest
rf_grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=42),
                              param_grid=param_grid_rf,
                              cv=4,  # Validation croisée à 4 plis
                              scoring='accuracy')

# 6. Entraîner avec GridSearchCV
rf_grid_search.fit(X_train, y_train)

# 7. Afficher les meilleurs paramètres et les résultats de la validation croisée
print("Best parameters for Random Forest: ", rf_grid_search.best_params_)
print("Best cross-validation score for Random Forest: ", rf_grid_search.best_score_)

# ---- K-Nearest Neighbors ----
# 4. Définir les paramètres pour GridSearchCV pour KNN
param_grid_knn = {
    'n_neighbors': [3, 5, 7, 9],  # Nombre de voisins à utiliser
    'weights': ['uniform', 'distance'],  # Poids des voisins
    'metric': ['euclidean', 'manhattan']  # Métriques de distance
}

# 5. Initialiser GridSearchCV pour KNN
knn_grid_search = GridSearchCV(estimator=KNeighborsClassifier(),
                               param_grid=param_grid_knn,
                               cv=4,  # Validation croisée à 4 plis
                               scoring='accuracy')

# 6. Entraîner avec GridSearchCV
knn_grid_search.fit(X_train, y_train)

# 7. Afficher les meilleurs paramètres et les résultats de la validation croisée
print("\nBest parameters for KNN: ", knn_grid_search.best_params_)
print("Best cross-validation score for KNN: ", knn_grid_search.best_score_)

# ---- Prédictions avec les meilleurs modèles ----
# Meilleur modèle Random Forest
rf_best_model = rf_grid_search.best_estimator_
y_pred_rf = rf_best_model.predict(X_test)

# Afficher les résultats pour Random Forest
print("\nRandom Forest Classification Report:\n", classification_report(y_test, y_pred_rf))
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))

# Meilleur modèle KNN
knn_best_model = knn_grid_search.best_estimator_
y_pred_knn = knn_best_model.predict(X_test)

# Afficher les résultats pour KNN
print("\nK-Nearest Neighbors Classification Report:\n", classification_report(y_test, y_pred_knn))
print("K-Nearest Neighbors Accuracy:", accuracy_score(y_test, y_pred_knn))




# ---- Afficher les matrices de confusion ----
# Matrice de confusion pour Random Forest
conf_matrix_rf = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix_rf, annot=True, fmt='d', cmap='Blues', xticklabels=df['Label'].unique(), yticklabels=df['Label'].unique())
plt.title("Confusion Matrix - Random Forest")
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.show()

# Matrice de confusion pour KNN
conf_matrix_knn = confusion_matrix(y_test, y_pred_knn)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix_knn, annot=True, fmt='d', cmap='Blues', xticklabels=df['Label'].unique(), yticklabels=df['Label'].unique())
plt.title("Confusion Matrix - K-Nearest Neighbors")
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.show()

# ---- Récapitulatif des performances ----
# Résumé sous forme de tableau
performance_data = {
    'Model': ['Random Forest', 'K-Nearest Neighbors'],
    'Best Parameters': [rf_grid_search.best_params_, knn_grid_search.best_params_],
    'Best Cross-Validation Score': [rf_grid_search.best_score_, knn_grid_search.best_score_],
    'Test Accuracy': [accuracy_score(y_test, y_pred_rf), accuracy_score(y_test, y_pred_knn)]
}

performance_df = pd.DataFrame(performance_data)
print("\nPerformance Summary:")
print(performance_df)

# 7. Exemple de prédiction avec de nouvelles données
new_data = pd.DataFrame({
    'Cpu_num': [28, 2, 10,11],
    'Ram_num': [4, 6, 2,6],
    'Gpu_num': [27, 4, 10,11]
})

# Prédictions avec Random Forest
predictions_rf = rf_best_model.predict(new_data)
print("\nPredictions for new data with Random Forest:", predictions_rf)

# Prédictions avec KNN
predictions_knn = knn_best_model.predict(new_data)
print("Predictions for new data with KNN:", predictions_knn)