"""
Utilitaires de chargement et prétraitement des données
"""

import os
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


class DeepfakeDataset(Dataset):
    """Dataset pour la détection de deepfakes"""
    
    def __init__(self, csv_file, img_dir, transform=None):
        """
        Args:
            csv_file: Chemin vers le fichier CSV (train.csv ou valid.csv)
            img_dir: Répertoire contenant les images
            transform: Transformations à appliquer aux images
        """
        self.csv_file = csv_file
        self.img_dir = Path(img_dir)
        self.transform = transform
        
        # Charger le CSV
        self.df = pd.read_csv(csv_file)
        
        # Afficher les stats
        print(f"📄 Chargement du CSV: {csv_file}")
        print(f"  Nombre de lignes: {len(self.df)}")
        if 'label_str' in self.df.columns:
            print(f"  Distribution des labels:")
            print(self.df['label_str'].value_counts().to_string().replace('\n', '\n    '))
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """Retourne une image et son label"""
        
        # Récupérer la ligne du CSV
        row = self.df.iloc[idx]
        
        # Construire le chemin de l'image
        img_filename = row['path']
        img_path = self.img_dir / img_filename
        
        # Charger l'image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"⚠️ Erreur lors du chargement de l'image {img_path}: {e}")
            # Retourner une image noire en cas d'erreur
            image = Image.new('RGB', (224, 224))
        
        # Récupérer le label (1 = real, 0 = fake)
        label = int(row['label'])
        
        # Appliquer les transformations
        if self.transform:
            image = self.transform(image)
        
        return image, label
