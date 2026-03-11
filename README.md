# -*- coding: utf-8 -*-
"""
Análisis exploratorio del Titanic
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración de visualización
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

# 1. Cargar datos
print("Cargando dataset...")
titanic = sns.load_dataset('titanic')
print("Primeras filas:")
print(titanic.head())

# 2. Información general
print("\nInformación del dataset:")
titanic.info()

# 3. Estadísticas descriptivas
print("\nEstadísticas descriptivas:")
print(titanic.describe(include='all'))

# 4. Valores nulos
print("\nValores nulos por columna:")
print(titanic.isnull().sum())

# 5. Limpieza básica: rellenar edad con la mediana
titanic['age'].fillna(titanic['age'].median(), inplace=True)

# 6. Análisis de supervivencia
print("\n--- Análisis de supervivencia ---")
print("Porcentaje de supervivencia global:")
print(titanic['survived'].value_counts(normalize=True) * 100)

# 7. Visualizaciones
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Supervivencia por género
sns.countplot(x='sex', hue='survived', data=titanic, ax=axes[0,0])
axes[0,0].set_title('Supervivencia por género')

# Supervivencia por clase
sns.countplot(x='class', hue='survived', data=titanic, ax=axes[0,1])
axes[0,1].set_title('Supervivencia por clase')

# Distribución de edades por supervivencia
sns.histplot(x='age', hue='survived', data=titanic, kde=True, ax=axes[1,0])
axes[1,0].set_title('Distribución de edad según supervivencia')

# Tarifa pagada por clase
sns.boxplot(x='class', y='fare', data=titanic, ax=axes[1,1])
axes[1,1].set_title('Tarifa por clase')

plt.tight_layout()
plt.savefig('../graficos.png')  # Guarda la figura en la raíz
plt.show()

# 8. Matriz de correlación
plt.figure(figsize=(8,6))
# Seleccionamos solo variables numéricas
corr = titanic[['survived', 'pclass', 'age', 'sibsp', 'parch', 'fare']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Matriz de correlación')
plt.savefig('../correlacion.png')
plt.show()

# 9. Conclusiones
print("\n--- CONCLUSIONES ---")
print("1. Las mujeres tuvieron mayor tasa de supervivencia.")
print("2. Los pasajeros de primera clase sobrevivieron más que los de tercera.")
print("3. Los niños (edad baja) tienen mayor supervivencia en general.")
print("4. La tarifa está correlacionada con la clase (lógico).")
