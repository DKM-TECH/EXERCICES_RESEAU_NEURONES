from tensorflow import keras 
from tensorflow.keras.models import  Sequential 
from tensorflow.keras.layers import Dense 
import numpy as np 
# Architecture du réseau 
modele = Sequential() 
 
# Couches de neurones 



modele.add(Dense(2, input_dim=1, activation='relu')) 
modele.add(Dense(1, activation='relu')) 

modele.summary() 

# Fixation des poids # Couche 0 

coeff = np.array([[1.,-0.5]])
biais = np.array([-1,1]) 
poids = [coeff,biais] 
modele.layers[0].set_weights(poids) 
# Couche 1 
coeff = np.array([[1.0],[1.0]])  
biais = np.array([0]) 
poids = [coeff,biais] 
modele.layers[1].set_weights(poids) 

 
#Evaluation Si x=@3 
entree = np.array([[3.0]])
sortie = modele.predict(entree)  
print('Entrée :',entree,'Sortie :',sortie) 
