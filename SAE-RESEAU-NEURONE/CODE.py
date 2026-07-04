#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 15 16:32:46 2025

@author: hind
"""

#PARTIE 1 : APPROCHE CLASSIQUE (MLP) - VERSION AVANCEE#


# Objectif : Classification des images Wang via descripteurs (Excel)
# Architecture : MLP Optimisé (BatchNormalization + Dropout + AdamW)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.optimizers.schedules import CosineDecayRestarts

#1. CHARGEMENT DES DONNEES 
print("ETAPE 1 : Chargement des Donnees (Excel)")

    # Lecture sans header car la 1ere ligne contient deja des donnees
df = pd.read_excel('WangSignatures.xls', header=None)

# 2. PRETRAITEMENT 
print("ETAPE 2 : Pretraitement & Labels ")

# Extraction des Labels via le nom du fichier (Colonne 0)
def numero_classe(filename):
 
    return int(str(filename).split('.')[0])

# On renomme la colonne 0 pour clarifier
df = df.rename(columns={0: 'filename'})

# On applique la fonction pour recuperer l'ID image
ids = df['filename'].apply(numero_classe).values

# On deduit le label (0-9) a partir de l'ID (0-99 -> Class 0, etc.)
# RAPPORT 1.1.1 : "Plutôt que d'étiqueter manuellement... nous avons appliqué une règle mathématique simple : La Division Entière par 100."
labels = ids // 100
df['labels'] = labels

# On trie le dataframe par labels pour avoir l'ordre 0->9 (Comme dans votre script)
df = df.sort_values(by='labels')

# On retire la colonne filename et la derniere colonne (souvent vide/inutile dans ce dataset specifique)
# La derniere colonne est l'indice 192 (si 193 colonnes au total) ou -1
X = df.iloc[:, 1:-1].values # On exclut filename (0) et labels (-1)
y = df['labels'].values

# Verification des classes
print("Classes trouvées :", np.unique(y))

# Normalisation
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Separation Train/Test avec Stratify (Important pour l'equilibre des classes)
# stratify=y garantit d'avoir la meme proportion de chaque classe dans train et test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# Encodage One-Hot pour Keras
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# 3. ARCHITECTURE DU MODELE 
print(" ETAPE 3 : Construction du MLP (Inspiration 'User') ")
# QUESTION PDF 2.2 : Architecture ?
# REPONSE : Ici on utilise une architecture moderne avec BatchNormalization.
# BatchNormalization stabilise l'apprentissage et permet des LR plus élevés.

input_space = X_train.shape[1]
model = Sequential([
    # Entree
    BatchNormalization(input_shape=(input_space,)),
    Dropout(rate=0.2), # QUESTION PDF : Contre le sur-apprentissage
    
    # Couche 1
    # RAPPORT : "Une version Moyenne (64 neurones) offrait le meilleur rendement, atteignant 83%."
    # (vs 32 neurones=76% et 128 neurones=79.5% qui sur-apprend)
    Dense(64, activation='relu', use_bias=True),
    BatchNormalization(),
    Dropout(rate=0.2), # "Agissant comme régularisateur en désactivant aléatoirement certaines connexions"
    
    # Couche  2
    Dense(32, activation='relu', use_bias=True),
    Dropout(rate=0.2),
    
    # Sortie
    Dense(10, activation='softmax')
])

#4. OPTIMISEUR AVANCE (AdamW + CosineDecay)
# Scheduler : Le Learning Rate va descendre et remonter (Restart) pour sortir des minimums locaux.
lr_schedule = CosineDecayRestarts(
    initial_learning_rate=1e-3,  # LR de départ
    first_decay_steps=100,       # Nb d'updates avant 1er redémarrage
    t_mul=2.0,                   # Chaque cycle est 2x plus long
    m_mul=0.9,                   # L'amplitude diminue a chaque cycle
    alpha=1e-5                   # LR minimum
)

# AdamW : Adam avec Weight Decay 
optimizer = AdamW(learning_rate=lr_schedule, weight_decay=1e-4)

model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])
model.summary()

#  5. ENTRAINEMENT
print("ETAPE 4 : Apprentissage")
history = model.fit(
    X_train, y_train_cat,
    epochs=50, # On augmente les epochs car CosineDecay a besoin de temps
    batch_size=32,
    validation_split=0.1, # Validation interne au train
    verbose=1,
    shuffle=True
)

# 6. EVALUATION 

# 6. EVALUATION DETAILLEE
print("\n--- ETAPE 5 : Evaluation et Metriques ---")
from sklearn.metrics import confusion_matrix, accuracy_score

# 1. Scores (R2 Equivalent for Classification -> Accuracy)
# On recupere les predictions (probabilites -> classe 0-9)
y_pred_train_prob = model.predict(X_train, verbose=0)
y_pred_test_prob = model.predict(X_test, verbose=0)

y_pred_train = np.argmax(y_pred_train_prob, axis=1)
y_pred_test = np.argmax(y_pred_test_prob, axis=1)

acc_train = accuracy_score(y_train, y_pred_train)
acc_test = accuracy_score(y_test, y_pred_test)

print(f"\n--- SCORES (Equivalent R2 pour Classification) ---")
print(f"Precision Apprentissage (Train) : {acc_train*100:.2f}%")
print(f"Precision Test (Inconnu)        : {acc_test*100:.2f}%")

# 2. Taux d'Erreur
error_rate = 1 - acc_test
print(f"Taux d'erreur (Test)            : {error_rate:.4f} (soit {error_rate*100:.2f}%)")

# 3. Matrice de Confusion
print(f"\n--- MATRICE DE CONFUSION ---")
cm = confusion_matrix(y_test, y_pred_test)
print(cm)
print("\nLecture : Lignes=Realité, Colonnes=Prediction")
print("Diagonale = Bonnes predictions.")


# RAPPORT RESULTATS :
# "Ce résultat valide la pertinence des descripteurs FCTH pour ce type de classification."
# - Matrice de confusion : "Une Diagonale Dominante... preuve que pour la majorité des classes, la prédiction correspond à la réalité."
# - Erreurs Logiques : "Plages et Montagnes... Dinosaures vs Éléphants... tant que les textures se ressemblent, il confond."



# Plot
# --- GRAPHIQUES SEPARES (MLP) ---
print("\n--- GENERATION DES GRAPHIQUES MLP (SEPARES) ---")
import seaborn as sns

# Configuration du style
sns.set_theme(style="whitegrid", context="talk")
labels = ['Jungle', 'Plage', 'Monuments', 'Bus', 'Dinosaures', 
          'Elephants', 'Fleurs', 'Chevaux', 'Montagne', 'Plats']

# 1. IMAGE MATRICE DE CONFUSION
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
            xticklabels=labels, yticklabels=labels,
            linewidths=1, linecolor='white', cbar=False)
plt.title('MLP : Matrice de Confusion', fontweight='bold', pad=20)
plt.xlabel('Prédiction')
plt.ylabel('Réalité')
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig('mlp_confusion_matrix.png', dpi=300)
print("Image 'mlp_confusion_matrix.png' générée !")

# 2. IMAGE COURBE DE PRECISION
plt.figure(figsize=(10, 6))
plt.plot(history.history['accuracy'], label='Train Précision', color="#e74c3c", linewidth=3)
plt.plot(history.history['val_accuracy'], label='Test Précision', color="#2ecc71", linewidth=3, linestyle='--')
plt.title('MLP : Evolution de la Précision', fontweight='bold')
plt.ylabel('Précision (0-1)')
plt.xlabel('Époques')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig('mlp_accuracy_curve.png', dpi=300)
print("Image 'mlp_accuracy_curve.png' générée !")




#PARTIE 2 : APPROCHE DEEP (Basee Data) 

# Objectif : Classification via convolution (Pas de descripteurs manuels)
# Architecture : Simple CNN (Conv2D -> ReLU -> MaxPool -> Dense)

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Activation, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import os

import pandas as pd
import seaborn as sns # Pour les heatmaps

#1. CONFIGURATION
IMG_HEIGHT = 256 #input_shape=(256, 256, 3)
IMG_WIDTH = 256
BATCH_SIZE = 32
DIR_IMAGES = 'Wang/Wang' 

# Verification dossier
if not os.path.exists(DIR_IMAGES):
    print(f"ERREUR : Le dossier {DIR_IMAGES} n'existe pas.")
    exit()

# Listage et preparation DataFrame 
all_files = [f for f in os.listdir(DIR_IMAGES) if f.endswith('.jpg')]
filenames = []
categories = []
for f in all_files:
    try:
        img_id = int(str(f).split('.')[0])
        label = str(img_id // 100)
        filenames.append(f)
        categories.append(label)
    except:
        pass

df = pd.DataFrame({'filename': filenames, 'category': categories})

#2. PREPARATION DES DONNEES 

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2, # 80% Train, 20% Val
    rotation_range=40, 
    width_shift_range=0.3, 
    height_shift_range=0.3, 
    zoom_range=0.3, 
    horizontal_flip=True,
    shear_range=0.2,
    fill_mode='nearest'
)

train_generator = datagen.flow_from_dataframe(
    df, directory=DIR_IMAGES, x_col='filename', y_col='category',
    target_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE,
    class_mode='categorical', subset='training', shuffle=True
)

val_generator = datagen.flow_from_dataframe(
    df, directory=DIR_IMAGES, x_col='filename', y_col='category',
    target_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE,
    class_mode='categorical', subset='validation', shuffle=True
)

# Generator pour la Matrice de Confusion (SANS melange)
test_generator = datagen.flow_from_dataframe(
    df, directory=DIR_IMAGES, x_col='filename', y_col='category',
    target_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE,
    class_mode='categorical', subset='validation', shuffle=False
)



#3. ARCHITECTURE OPTIMISEE (Approche Deep - 3 Blocs)
print("\n--- ETAPE 3 : Creation du Modele (Approche Deep Optimisee) ---")

model = Sequential()

# Bloc 1 : Extraction de features bas niveau (Contours)
model.add(Conv2D(32, (3, 3), padding='same', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)))
model.add(layers.BatchNormalization()) # Stabilisation
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Bloc 2 : Extraction de features moyen niveau (Formes)
model.add(Conv2D(64, (3, 3), padding='same'))
model.add(layers.BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Bloc 3 : Extraction de features haut niveau (Objets complexes)
model.add(Conv2D(128, (3, 3), padding='same'))
model.add(layers.BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Bloc Classification (Full Connected)
model.add(Flatten())

# Couche dense avec Dropout pour eviter le sur-apprentissage
model.add(Dense(128)) 
model.add(layers.BatchNormalization())
model.add(Activation('relu'))
model.add(layers.Dropout(0.6)) 

model.add(Dense(10, activation='softmax')) # 10 classes

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

#4. ENTRAINEMENT
print("\n--- ETAPE 4 : Apprentissage ---")


# "Etudier l'influence des parametres... evolution de la fonction de cout"
history = model.fit(
    train_generator,
    epochs=50, 
    validation_data=val_generator
   
)

#5. RESULTATS & EVALUATION DETAILLEE
print("\n--- ETAPE 5 : Evaluation et Metriques ---")
from sklearn.metrics import confusion_matrix, accuracy_score
import numpy as np

# 1. Scores (R2 Equivalent for Classification -> Accuracy)
print("Calcul des metriques (Train vs Test)...")

# Pour avoir les scores exacts, on recupere l'historique final pour le Train (déjà calculé)
# Pour le test, on evalue
val_loss, acc_test = model.evaluate(val_generator, verbose=0)
acc_train = history.history['accuracy'][-1]

print(f"\n--- SCORES (Equivalent R2 pour Classification) ---")
print(f"Precision Apprentissage (Train) : {acc_train*100:.2f}%")
print(f"Precision Test (Inconnu)        : {acc_test*100:.2f}%")

# 2. Taux d'Erreur
error_rate = 1 - acc_test
print(f"Taux d'erreur (Test)            : {error_rate:.4f} (soit {error_rate*100:.2f}%)")

# 3. Matrice de Confusion (CNN)
print(f"\n--- MATRICE DE CONFUSION (Comparaison CNN) ---")
# On utilise test_generator pour avoir l'ordre correct
y_pred_prob = model.predict(test_generator, verbose=0)
y_pred_classes = np.argmax(y_pred_prob, axis=1)
y_true = test_generator.classes

cm_cnn = confusion_matrix(y_true, y_pred_classes)

# --- 5.bis GENERATION D'UN DASHBOARD "PREMIUM" ---
print("\n--- GENERATION DU RAPPORT VISUEL ESTHETIQUE ---")

import seaborn as sns
import matplotlib.pyplot as plt

# Configuration du style global
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14

# Creation de la figure (Taille A4 Paysage environ)
fig = plt.figure(figsize=(20, 10))
gs = fig.add_gridspec(2, 2)

# Couleurs personnalisées (Palette "Cool" et pro)
colors_acc = ["#e74c3c", "#2ecc71"] # Rouge/Vert
colors_loss = ["#f39c12", "#8e44ad"] # Orange/Violet

# 1. COURBE DE PRECISION (Haut Gauche)
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(history.history['accuracy'], label='Train Compétence', color=colors_acc[0], linewidth=3)
ax1.plot(history.history['val_accuracy'], label='Test Compétence', color=colors_acc[1], linewidth=3, linestyle='--')
ax1.set_title('Progression de la Précision', fontweight='bold')
ax1.set_ylabel('Précision (0-1)')
ax1.set_xlabel('Époques')
ax1.legend(frameon=True, shadow=True)
ax1.grid(True, linestyle=':', alpha=0.6)

# 2. COURBE DE PERTES (Haut Droite)
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(history.history['loss'], label='Erreur Train', color=colors_loss[0], linewidth=3)
ax2.plot(history.history['val_loss'], label='Erreur Test', color=colors_loss[1], linewidth=3, linestyle='--')
ax2.set_title('Diminution de l\'Erreur (Loss)', fontweight='bold')
ax2.set_ylabel('Perte')
ax2.set_xlabel('Époques')
ax2.legend(frameon=True, shadow=True)
ax2.grid(True, linestyle=':', alpha=0.6)

# 3. MATRICE DE CONFUSION (Bas : Prend toute la largeur)
ax3 = fig.add_subplot(gs[1, :])
labels = ['Jungle', 'Plage', 'Monuments', 'Bus', 'Dinosaures', 'Elephants', 'Fleurs', 'Chevaux', 'Montagne', 'Plats']

# Heatmap sophistiquée
sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='RdYlGn', ax=ax3,
            xticklabels=labels, yticklabels=labels,
            linewidths=1, linecolor='white', cbar=False)

ax3.set_title('Analyse Finale : Matrice de Confusion', fontweight='bold', pad=20)
ax3.set_xlabel('Prédiction du Modèle', labelpad=10)
ax3.set_ylabel('Vraie Classe', labelpad=10)
plt.setp(ax3.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# Titre Global
plt.suptitle(f'Rapport de Performance CNN Optimisé - Précision Finale : {acc_test*100:.2f}%', fontsize=20, fontweight='bold', y=0.98)

# Sauvegarde
plt.tight_layout()
plt.subplots_adjust(top=0.90) # Espace pour le titre
plt.savefig('resultats_design_pro.png', dpi=300, bbox_inches='tight')
print("Image 'resultats_design_pro.png' générée avec succès !")
