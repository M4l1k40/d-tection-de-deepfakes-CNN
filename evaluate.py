"""
Script d'évaluation du modèle de détection de deepfakes
Calcule les métriques: accuracy, precision, recall, F1-score, AUC-ROC
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns
import json

from dataset import DeepfakeDataset
from train import DeepfakeDetectionModel


class DeepfakeEvaluator:
    """Classe pour évaluer le modèle"""
    
    def __init__(self, model_path, config):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = config
        self.log_dir = Path(config['log_dir'])
        self.log_dir.mkdir(exist_ok=True)
        
        # Charger le modèle
        self.model = DeepfakeDetectionModel(num_classes=2, pretrained=False)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ Modèle chargé depuis: {model_path}")
    
    def load_test_data(self, csv_file, batch_size=32):
        """Charge les données de test"""
        val_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        dataset = DeepfakeDataset(
            csv_file=csv_file,
            img_dir=self.config['dataset_path'],
            transform=val_transforms
        )
        
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        return dataloader, len(dataset)
    
    def evaluate(self, dataloader):
        """Évalue le modèle et retourne les prédictions"""
        
        all_labels = []
        all_predictions = []
        all_probs = []
        
        print("\n🔍 Évaluation en cours...")
        
        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc="Évaluation"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                
                # Récupérer les prédictions
                _, predicted = torch.max(outputs.data, 1)
                
                # Sauvegarder les résultats
                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())  # Probabilité de "fake"
        
        return np.array(all_labels), np.array(all_predictions), np.array(all_probs)
    
    def compute_metrics(self, labels, predictions, probs):
        """Calcule les métriques d'évaluation"""
        
        metrics = {
            'accuracy': accuracy_score(labels, predictions),
            'precision': precision_score(labels, predictions),
            'recall': recall_score(labels, predictions),
            'f1': f1_score(labels, predictions),
            'auc_roc': roc_auc_score(labels, probs)
        }
        
        return metrics
    
    def print_report(self, labels, predictions, metrics):
        """Affiche un rapport détaillé"""
        
        print("\n" + "="*60)
        print("📊 RAPPORT D'ÉVALUATION")
        print("="*60)
        
        print("\n📈 Métriques principales:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")
        
        print("\n🎯 Matrice de confusion:")
        cm = confusion_matrix(labels, predictions)
        print(f"  TN (Vrais Négatifs):  {cm[0, 0]}")
        print(f"  FP (Faux Positifs):   {cm[0, 1]}")
        print(f"  FN (Faux Négatifs):   {cm[1, 0]}")
        print(f"  TP (Vrais Positifs):  {cm[1, 1]}")
        
        print("\n📋 Rapport de classification:")
        print(classification_report(
            labels, predictions,
            target_names=['Real', 'Fake'],
            digits=4
        ))
        
        print("="*60)
    
    def plot_confusion_matrix(self, labels, predictions):
        """Trace la matrice de confusion"""
        cm = confusion_matrix(labels, predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Real', 'Fake'],
                    yticklabels=['Real', 'Fake'])
        plt.title('Matrice de Confusion')
        plt.ylabel('Label réel')
        plt.xlabel('Prédiction')
        plt.tight_layout()
        
        plot_path = self.log_dir / 'confusion_matrix.png'
        plt.savefig(plot_path, dpi=100)
        print(f"✅ Matrice de confusion sauvegardée: {plot_path}")
        plt.close()
    
    def plot_roc_curve(self, labels, probs):
        """Trace la courbe ROC"""
        fpr, tpr, _ = roc_curve(labels, probs)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Taux de Faux Positifs')
        plt.ylabel('Taux de Vrais Positifs')
        plt.title('Courbe ROC-AUC')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_path = self.log_dir / 'roc_curve.png'
        plt.savefig(plot_path, dpi=100)
        print(f"✅ Courbe ROC sauvegardée: {plot_path}")
        plt.close()
    
    def plot_predictions_distribution(self, probs, labels):
        """Trace la distribution des probabilités"""
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Histogramme des probabilités
        axes[0].hist(probs[labels == 0], bins=50, alpha=0.7, label='Real (label=0)')
        axes[0].hist(probs[labels == 1], bins=50, alpha=0.7, label='Fake (label=1)')
        axes[0].set_xlabel('Probabilité de Fake')
        axes[0].set_ylabel('Fréquence')
        axes[0].set_title('Distribution des probabilités')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Box plot
        data_to_plot = [probs[labels == 0], probs[labels == 1]]
        axes[1].boxplot(data_to_plot, labels=['Real', 'Fake'])
        axes[1].set_ylabel('Probabilité de Fake')
        axes[1].set_title('Box Plot des probabilités')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.log_dir / 'predictions_distribution.png'
        plt.savefig(plot_path, dpi=100)
        print(f"✅ Distribution des prédictions sauvegardée: {plot_path}")
        plt.close()
    
    def save_results(self, labels, predictions, probs, metrics):
        """Sauvegarde les résultats"""
        
        results = {
            'metrics': metrics,
            'confusion_matrix': confusion_matrix(labels, predictions).tolist(),
            'num_samples': len(labels),
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        results_path = self.log_dir / 'evaluation_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✅ Résultats sauvegardés: {results_path}")


def main():
    """Fonction principale"""
    
    # Configuration
    config = {
        # Les images sont stockées sous archive/rvf10k/... (voir structure du workspace)
        # Utiliser ce dossier comme racine pour que les chemins dans le CSV se résolvent.
        'dataset_path': 'archive/rvf10k',
        'valid_csv': 'archive/valid.csv',
        'log_dir': 'logs'
    }
    
    # Chemin du meilleur modèle
    model_path = Path('checkpoints') / 'model_best.pt'
    
    if not model_path.exists():
        print(f"❌ Modèle non trouvé: {model_path}")
        print("Veuillez d'abord entraîner le modèle avec: python train.py")
        return
    
    # Initialiser l'evaluator
    evaluator = DeepfakeEvaluator(model_path, config)
    
    # Charger les données de validation
    dataloader, num_samples = evaluator.load_test_data(config['valid_csv'], batch_size=32)
    
    # Évaluer le modèle
    labels, predictions, probs = evaluator.evaluate(dataloader)
    
    # Calculer les métriques
    metrics = evaluator.compute_metrics(labels, predictions, probs)
    
    # Afficher le rapport
    evaluator.print_report(labels, predictions, metrics)
    
    # Tracer les graphiques
    print("\n📊 Génération des graphiques...")
    evaluator.plot_confusion_matrix(labels, predictions)
    evaluator.plot_roc_curve(labels, probs)
    evaluator.plot_predictions_distribution(probs, labels)
    
    # Sauvegarder les résultats
    evaluator.save_results(labels, predictions, probs, metrics)
    
    print(f"\n✅ Évaluation terminée!")
    print(f"📁 Résultats sauvegardés dans: {evaluator.log_dir}")


if __name__ == "__main__":
    main()
