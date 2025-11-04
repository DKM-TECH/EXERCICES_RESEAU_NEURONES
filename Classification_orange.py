import numpy as np
import matplotlib.pyplot as plt


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# === Données d'entraînement ===
X = np.array([
    [120, 8.5],
    [130, 9.0],
    [125, 8.7],
    [90, 5.0],
    [85, 4.5],
    [95, 5.5]
])
y = np.array([1, 1, 1, 0, 0, 0])

# === Création du modèle ===
modele = Sequential()
modele.add(Dense(4, input_dim=2, activation='relu'))
modele.add(Dense(1, activation='sigmoid'))

# === Compilation ===
modele.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# === Entraînement ===
modele.fit(X, y, epochs=100, verbose=0)

# === Prédiction sur une nouvelle orange ===
nouvelle_orange = np.array([[100, 6.8]])
prediction = modele.predict(nouvelle_orange)
prob_bonne = prediction[0][0]
classe = "Bonne" if prob_bonne >= 0.5 else "Pourrie"

print("Probabilité que l'orange soit bonne :", prob_bonne)
print("Classe prédite :", classe)

# === Affichage graphique ===
# On crée les deux parties du cercle : bonne (jaune), pourrie (rouge)
labels = ['Bonne', 'Pourrie']
sizes = [prob_bonne, 1 - prob_bonne]
colors = ['yellow', 'red']

fig, ax = plt.subplots()
ax.pie(sizes, labels=labels, colors=colors, startangle=90, autopct='%1.1f%%')

# Cercle au centre pour un look "donut"
centre_cercle = plt.Circle((0, 0), 0.70, fc='white')
fig.gca().add_artist(centre_cercle)

# Titre selon la classe prédite
plt.title(f"Classe prédite : {classe}", fontsize=14)
plt.axis('equal')  # Assure un cercle parfait
plt.show()
