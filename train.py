"""
Script d'entraînement pour la détection de deepfakes (Face Spoofing Detection)
Utilise un modèle ResNet50 pré-entraîné avec fine-tuning
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet50
import pandas as pd
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

from dataset import DeepfakeDataset


class DeepfakeDetectionModel(nn.Module):
    """Modèle de détection de deepfakes basé sur ResNet50"""
    
    def __init__(self, num_classes=2, pretrained=True):
        super(DeepfakeDetectionModel, self).__init__()
        
        # Charger ResNet50 pré-entraîné
        self.resnet = resnet50(pretrained=pretrained)
        
        # Nombre de features de ResNet50
        num_features = self.resnet.fc.in_features
        
        # Remplacer la couche de classification finale
        self.resnet.fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.resnet(x)


class DeepfakeTrainer:
    """Classe pour gérer l'entraînement du modèle"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️ Device utilisé: {self.device}")
        
        # Créer le dossier de checkpoints
        self.checkpoint_dir = Path(config['checkpoint_dir'])
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        # Créer le dossier de logs
        self.log_dir = Path(config['log_dir'])
        self.log_dir.mkdir(exist_ok=True)
        
        # Historique d'entraînement
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
    
    def build_model(self):
        """Construit et initialise le modèle"""
        print("\n🤖 Construction du modèle ResNet50...")
        self.model = DeepfakeDetectionModel(num_classes=2, pretrained=True)
        self.model.to(self.device)
        
        # Afficher le nombre de paramètres
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"  Paramètres totaux: {total_params:,}")
        print(f"  Paramètres entraînables: {trainable_params:,}")
        
        return self.model
    
    def load_data(self):
        """Charge les données d'entraînement et validation"""
        print("\n📊 Chargement des données...")
        
        # Transformations pour l'entraînement (avec augmentation)
        train_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Transformations pour la validation (sans augmentation)
        val_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Charger les datasets
        train_dataset = DeepfakeDataset(
            csv_file=self.config['train_csv'],
            img_dir=self.config['dataset_path'],
            transform=train_transforms
        )
        
        val_dataset = DeepfakeDataset(
            csv_file=self.config['valid_csv'],
            img_dir=self.config['dataset_path'],
            transform=val_transforms
        )
        
        # Créer les dataloaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=0,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        print(f"  ✅ Dataset d'entraînement: {len(train_dataset)} images")
        print(f"  ✅ Dataset de validation: {len(val_dataset)} images")
        print(f"  📦 Taille des batches: {self.config['batch_size']}")
    
    def setup_training(self):
        """Configure l'optimiseur et la loss function"""
        # Loss function (classification binaire)
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimiseur avec weight decay pour régularisation
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=1e-5
        )
        
        # Scheduler pour réduire le learning rate
        # Note: some PyTorch builds may not accept the `verbose` kwarg here.
        # Remove verbose to maximize compatibility.
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        print("\n⚙️ Configuration de l'entraînement:")
        print(f"  Loss: CrossEntropyLoss")
        print(f"  Optimiseur: Adam (lr={self.config['learning_rate']})")
        print(f"  Scheduler: ReduceLROnPlateau")
    
    def train_epoch(self):
        """Entraîne le modèle pour une époque"""
        self.model.train()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        pbar = tqdm(self.train_loader, desc="Entraînement")
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Statistiques
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_correct += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            
            pbar.set_postfix({
                'loss': total_loss / (pbar.n + 1),
                'acc': total_correct / total_samples
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_acc = total_correct / total_samples
        
        return avg_loss, avg_acc
    
    def validate(self):
        """Évalue le modèle sur le set de validation"""
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Statistiques
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_correct += (predicted == labels).sum().item()
                total_samples += labels.size(0)
                
                pbar.set_postfix({
                    'loss': total_loss / (pbar.n + 1),
                    'acc': total_correct / total_samples
                })
        
        avg_loss = total_loss / len(self.val_loader)
        avg_acc = total_correct / total_samples
        
        return avg_loss, avg_acc
    
    def save_checkpoint(self, epoch, is_best=False):
        """Sauvegarde le modèle"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }
        
        checkpoint_path = self.checkpoint_dir / f'model_epoch_{epoch}.pt'
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = self.checkpoint_dir / 'model_best.pt'
            torch.save(checkpoint, best_path)
            print(f"  💾 Meilleur modèle sauvegardé: {best_path}")
    
    def plot_history(self):
        """Trace les courbes d'entraînement"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss
        ax1.plot(self.history['train_loss'], label='Train Loss')
        ax1.plot(self.history['val_loss'], label='Val Loss')
        ax1.set_xlabel('Époque')
        ax1.set_ylabel('Loss')
        ax1.set_title('Courbe de Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy
        ax2.plot(self.history['train_acc'], label='Train Acc')
        ax2.plot(self.history['val_acc'], label='Val Acc')
        ax2.set_xlabel('Époque')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Courbe de Précision')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plot_path = self.log_dir / 'training_history.png'
        plt.savefig(plot_path, dpi=100)
        print(f"  📊 Graphique sauvegardé: {plot_path}")
        plt.close()
    
    def train(self, num_epochs=None):
        """Entraîne le modèle"""
        if num_epochs is None:
            num_epochs = self.config['num_epochs']
        
        print(f"\n🚀 Démarrage de l'entraînement ({num_epochs} époques)...\n")
        
        best_val_acc = 0.0
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\n{'='*60}")
            print(f"Époque {epoch+1}/{num_epochs}")
            print(f"{'='*60}")
            
            # Entraînement
            train_loss, train_acc = self.train_epoch()
            print(f"\n✅ Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
            
            # Validation
            val_loss, val_acc = self.validate()
            print(f"✅ Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
            
            # Sauvegarder l'historique
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Scheduler
            self.scheduler.step(val_loss)
            
            # Sauvegarder le meilleur modèle
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_checkpoint(epoch, is_best=True)
                print(f"🏆 Nouveau meilleur modèle! Acc: {val_acc:.4f}")
            else:
                self.save_checkpoint(epoch, is_best=False)
        
        # Tracer l'historique
        self.plot_history()
        
        # Sauvegarder l'historique en JSON
        history_path = self.log_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"\n🎉 Entraînement terminé!")
        print(f"📁 Checkpoints sauvegardés dans: {self.checkpoint_dir}")
        print(f"📊 Historique sauvegardé dans: {self.log_dir}")
        print(f"🏆 Meilleure validation accuracy: {best_val_acc:.4f}")


def main():
    """Fonction principale"""
    
    # Configuration
    config = {
        # Données
        'train_csv': 'archive/train.csv',
        'valid_csv': 'archive/valid.csv',
        # The actual image files are stored under archive/rvf10k/...
        # Use that folder as the dataset root so paths in the CSV resolve correctly.
        'dataset_path': 'archive/rvf10k',
        
        # Modèle
        'num_classes': 2,  # Real vs Fake
        
        # Entraînement
        'num_epochs': 30,
        'batch_size': 32,
        'learning_rate': 1e-4,
        
        # Chemins
        'checkpoint_dir': 'checkpoints',
        'log_dir': 'logs'
    }
    
    print("🚀 Détection de Deepfakes (Face Spoofing Detection)")
    print("=" * 60)
    print(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📁 Dataset: {config['dataset_path']}")
    print(f"🔧 Modèle: ResNet50 + Custom Classifier")
    print("=" * 60)
    
    # Initialiser le trainer
    trainer = DeepfakeTrainer(config)
    
    # Construire le modèle
    trainer.build_model()
    
    # Charger les données
    trainer.load_data()
    
    # Configurer l'entraînement
    trainer.setup_training()
    
    # Entraîner le modèle
    trainer.train()


if __name__ == "__main__":
    main()
