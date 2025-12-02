# 🎬 Deepfake Detection - Système Complet

Détection de deepfakes avec interface web, explication Grad-CAM, et évaluation multi-époque.

## 🚀 Démarrage rapide

### 1. Installer les dépendances
```bash
cd D:\cloud
D:/cloud/venv/Scripts/python.exe -m pip install -r requirements.txt
```

### 2. Lancer le serveur web
```bash
D:/cloud/venv/Scripts/python.exe web_server.py
```

### 3. Ouvrir dans le navigateur
```
http://127.0.0.1:5000
```

**Identifiants de test**: `tester` / `password`

---

## 📊 Scripts disponibles

### 🎯 Tester le modèle

| Script | Description | Commande |
|--------|-------------|----------|
| **web_server.py** | Serveur Flask avec interface de login et prédiction | `python web_server.py` |
| **evaluate.py** | Évaluation sur le dataset de validation | `python evaluate.py` |
| **evaluate_all_checkpoints.py** | Évaluer toutes les époques | `python evaluate_all_checkpoints.py` |
| **evaluate_on_dataset.py** | Évaluer sur un dataset externe | `python evaluate_on_dataset.py --checkpoint checkpoints/model_best.pt --dataset-root D:/data --csv data.csv` |

### 🔍 Analyser les erreurs

| Script | Description | Commande |
|--------|-------------|----------|
| **diagnose.py** | Rapport par classe (Precision/Recall/F1) | `python diagnose.py` |
| **analyze_errors.py** | Lister les images mal classées | `python analyze_errors.py` |
| **visualize_errors.py** | Créer galerie HTML des erreurs | `python visualize_errors.py` |

### 🛠️ Utilitaires

| Script | Description | Commande |
|--------|-------------|----------|
| **make_dataset_csv.py** | Générer CSV depuis dossier d'images | `python make_dataset_csv.py --dataset-root D:/data --out data.csv` |
| **fix_labels.py** | Corriger les labels inversés dans CSV | `python fix_labels.py` |

### 🎓 Entraînement

| Script | Description | Commande |
|--------|-------------|----------|
| **train.py** | Entraîner le modèle (30 époques) | `python train.py` |

---

## 🌐 Interface Web

### Pages
- **`/login`** - Page de connexion
- **`/test`** - Page de test (après login)
- **`/predict`** - API pour prédiction rapide (POST)
- **`/explain`** - API pour explication Grad-CAM (POST)
- **`/logout`** - Déconnexion

### Fonctionnalités

#### 🔍 Prédiction rapide
Récoit une image en upload, retourne :
```json
{
  "prediction": "Real",
  "pred_index": 1,
  "probabilities": {
    "Real": 0.95,
    "Fake": 0.05
  }
}
```

#### 💡 Explication avec heatmap (Grad-CAM)
Génère une heatmap montrant les zones influentes :
```json
{
  "prediction": "Fake",
  "confidence": 0.92,
  "heatmap_base64": "iVBORw0KGgo...",
  "explanation": "Les zones rouges montrent..."
}
```

---

## 📁 Structure du projet

```
D:\cloud\
├── train.py                      # Script d'entraînement
├── dataset.py                    # DataLoader personnalisé
├── evaluate.py                   # Évaluation
├── evaluate_all_checkpoints.py   # Éval multi-époque
├── evaluate_on_dataset.py        # Éval sur données externes
├── web_server.py                 # Serveur Flask
├── explainer.py                  # Grad-CAM pour explication
├── diagnose.py                   # Diagnostic par classe
├── analyze_errors.py             # Analyse des erreurs
├── visualize_errors.py           # Galerie HTML des erreurs
├── make_dataset_csv.py           # Générateur CSV
├── fix_labels.py                 # Correcteur de labels
├── requirements.txt              # Dépendances
├── GUIDE_UTILISATEUR.md          # Guide complet
├── README.md                     # Ce fichier
│
├── templates/                    # Templates Flask HTML
│   ├── login.html
│   └── test.html
│
├── checkpoints/                  # Modèles sauvegardés
│   ├── model_epoch_0.pt
│   ├── model_epoch_1.pt
│   ├── ...
│   └── model_best.pt
│
├── logs/                         # Résultats et logs
│   ├── training_history.json
│   ├── evaluation_results.json
│   ├── diagnostic.json
│   ├── mispredictions.json
│   └── misprediction_gallery/    # Galerie HTML des erreurs
│
└── archive/                      # Dataset
    ├── train.csv
    ├── valid.csv
    └── rvf10k/
        ├── train/
        │   ├── real/
        │   └── fake/
        └── valid/
            ├── real/
            └── fake/
```

---

## 📊 Performances

### Modèle: ResNet50 + Transfer Learning

| Métrique | Valeur |
|----------|--------|
| **Accuracy** | 97.23% |
| **Precision (Real)** | 96.10% |
| **Recall (Real)** | 98.47% |
| **F1-Score (Real)** | 97.27% |
| **Precision (Fake)** | 98.43% |
| **Recall (Fake)** | 96.00% |
| **F1-Score (Fake)** | 97.20% |
| **AUC-ROC** | 99.72% |

### Erreurs par classe
- **Faux Positifs** (Real→Fake): 1.53% (23/1500)
- **Faux Négatifs** (Fake→Real): 4.00% (60/1500)

---

## 🔧 Configuration

### Port du serveur
Éditer `web_server.py` (ligne finale):
```python
app.run(host='127.0.0.1', port=5000, debug=True)
```

### Utilisateurs autorisés
Éditer `web_server.py` (variable `USERS`):
```python
USERS = {
    'tester': 'password',
    'admin': 'admin',
    'monnom': 'monmotdepasse'
}
```

### Dataset
Éditer `train.py` ou `evaluate.py` (variable `config`):
```python
config = {
    'dataset_path': 'archive/rvf10k',  # Racine des images
    'train_csv': 'archive/train.csv',
    'valid_csv': 'archive/valid.csv',
}
```

---

## 🎓 Workflow d'utilisation

### Pour un utilisateur normal
1. Exécute `python web_server.py`
2. Ouvre http://127.0.0.1:5000
3. Se connecte avec `tester`/`password`
4. Upload une image
5. Clique "Prédire" ou "Expliquer"

### Pour un chercheur/développeur
1. Exécute `python train.py` pour entraîner
2. Exécute `python evaluate_all_checkpoints.py` pour comparer les époque
3. Exécute `python diagnose.py` pour rapport détaillé
4. Exécute `python visualize_errors.py` pour galerie des erreurs
5. Utilise les APIs `/predict` et `/explain` pour intégration

---

## 🐛 Troubleshooting

| Problème | Solution |
|----------|----------|
| Port 5000 occupé | Change le port dans `web_server.py` |
| Modèle pas chargé | Vérifie `checkpoints/model_best.pt` existe |
| Erreur "No module" | Exécute `pip install -r requirements.txt` |
| Prédictions mauvaises | Vérifie que le CSV a les bons labels |
| Heatmap trop lente | Normal (5-10 sec), attends |

---

## 📚 Dépendances

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pandas>=2.0.0
Pillow>=10.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
requests>=2.30.0
Flask>=2.2.0
opencv-python>=4.7.0
```

---

## 🚀 Améliorations futures

- [ ] Authentification avec JWT tokens
- [ ] Base de données (SQLite/PostgreSQL) pour utilisateurs
- [ ] Historique des prédictions par utilisateur
- [ ] Export des résultats (PDF/JSON)
- [ ] Batch processing (plusieurs images)
- [ ] Support vidéos (extraction frames + prédiction)
- [ ] Deployment sur serveur cloud (Heroku, AWS, GCP)
- [ ] Interface React/Vue.js plus avancée
- [ ] Modèles supplémentaires à comparer

---

## 📝 License

Projet de détection de deepfakes pour usage éducatif.

---

**Questions ?** Consulte `GUIDE_UTILISATEUR.md` pour plus de détails.
