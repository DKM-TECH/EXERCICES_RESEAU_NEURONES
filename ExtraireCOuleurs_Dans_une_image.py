import cv2
import numpy as np
import matplotlib.pyplot as plt


def extraire_bleu(image_path):
    # Lire l'image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convertir en HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Définir les plages pour le bleu
    bas_bleu = np.array([100, 100, 100])
    haut_bleu = np.array([140, 255, 255])

    # Masque pour le bleu
    masque = cv2.inRange(hsv, bas_bleu, haut_bleu)

    # Appliquer le masque
    image_bleu = cv2.bitwise_and(image_rgb, image_rgb, mask=masque)

    # Affichage
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(image_rgb)
    plt.title('Image originale')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(image_bleu)
    plt.title('Objets bleus extraits')
    plt.axis('off')
    plt.show()

extraire_bleu("C:/Users/PC/Pictures/image.PNG")