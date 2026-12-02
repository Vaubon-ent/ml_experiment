# ML Experiment — Autograd & Modèles de Langage from Scratch

Ce repo regroupe, sous forme de notebooks, l'exploration des fondations du deep learning menée en suivant la série [*Neural Networks: Zero to Hero*](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) d'**[Andrej Karpathy](https://github.com/karpathy)**. Il consolide deux projets précédemment développés en scripts Python séparés (`littlegrad` et `name_generator`), réécrits et enrichis en version notebook.

---

## Contenu

### `gradient_descent.ipynb` — Autograd engine
Implémentation d'un moteur d'**autodifférenciation scalaire** from scratch (sans PyTorch) : surcharge d'opérateurs, calcul du graphe de calcul, backpropagation via tri topologique, visualisation avec Graphviz.

### `bigram_name_gen.ipynb` — Modèle bigramme par comptage
Construction d'une matrice de bigrammes (fréquences de transitions entre caractères) sur un dataset de prénoms français, visualisation de la distribution, échantillonnage de nouveaux prénoms à partir des probabilités comptées.

### `nn_name_gen.ipynb` — Modèle bigramme neuronal
Transition du modèle de comptage vers un réseau de neurones à une couche : encodage one-hot, forward pass avec softmax manuelle, loss en negative log-likelihood, gradient descent manuel (sans `torch.nn` ni `torch.optim`).

### `prenoms-2025-nat.csv`
Dataset des prénoms français (statistiques nationales), utilisé comme corpus d'entraînement pour les modèles de génération de prénoms.

---

## Stack technique

| Outil | Usage |
|---|---|
| Python 3.x | Langage principal |
| PyTorch | Tenseurs + autograd |
| NumPy | Opérations matricielles |
| Matplotlib | Visualisation des distributions |
| Graphviz | Visualisation du graphe de calcul |

---

## Lancer le projet

```bash
pip install torch numpy matplotlib graphviz jupyter
jupyter notebook
```

---

## Ce que j'ai appris

- Comment PyTorch construit son graphe de calcul dynamiquement à chaque forward pass, et comment implémenter la rétropropagation soi-même
- Différence entre un modèle de comptage (bigrammes statistiques) et un modèle neuronal entraînable
- Implémentation manuelle de softmax, NLL loss et gradient descent — sans frameworks haut niveau
- Encodage one-hot et produit matriciel comme couche linéaire

---

*Projet personnel d'exploration des fondations du deep learning.*
