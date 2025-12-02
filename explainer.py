"""
Module pour expliquer les prédictions du modèle via Grad-CAM (Class Activation Mapping).
Génère une heatmap montrant les régions de l'image qui ont le plus influencé la décision.
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2


class GradCAM:
    """
    Implémente Grad-CAM pour visualiser l'importance des pixels.
    https://arxiv.org/abs/1610.02055
    """
    
    def __init__(self, model, target_layer):
        """
        Args:
            model: Le modèle PyTorch
            target_layer: La couche dont on veut extraire les features (ex: model.resnet.layer4)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Enregistrer hooks pour capturer gradients et activations
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)
    
    def _forward_hook(self, module, input, output):
        self.activations = output.detach()
    
    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, class_idx):
        """
        Génère la heatmap Grad-CAM pour une classe donnée.
        
        Args:
            input_tensor: Tensor d'entrée (batch_size, 3, H, W)
            class_idx: Index de la classe (0=Real, 1=Fake)
        
        Returns:
            cam: Numpy array (H, W) avec valeurs 0-255
        """
        # Forward pass
        output = self.model(input_tensor)
        self.model.zero_grad()
        
        # Backward pass pour la classe cible
        class_score = output[0, class_idx]
        class_score.backward()
        
        # Calculer Grad-CAM
        gradients = self.gradients[0]  # (channels, h, w)
        activations = self.activations[0]  # (channels, h, w)
        
        # Moyenne des gradients par channel
        weights = gradients.mean(dim=(1, 2))  # (channels,)
        
        # Combinaison pondérée des activations
        cam = torch.zeros(activations.shape[1:], device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
        
        # ReLU pour ne garder que les activations positives
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        
        # Normaliser 0-255
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        cam = (cam * 255).astype(np.uint8)
        
        return cam


def overlay_heatmap(image_array, heatmap, alpha=0.4):
    """
    Superpose une heatmap coloriée sur une image.
    
    Args:
        image_array: Image numpy (H, W, 3) en RGB, valeurs 0-255
        heatmap: Heatmap numpy (H, W), valeurs 0-255
        alpha: Transparence de la heatmap
    
    Returns:
        Image superposée numpy (H, W, 3)
    """
    # Convertir en BGR pour OpenCV (heatmap -> couleur)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)  # (H, W, 3) BGR
    
    # Convertir image RGB -> BGR pour cohérence
    image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    
    # Superposition
    result = cv2.addWeighted(image_bgr, 1 - alpha, heatmap_color, alpha, 0)
    
    # Reconvertir BGR -> RGB
    result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    
    return result


def explain_prediction(model, image_tensor, device, class_names=['Fake', 'Real']):
    """
    Explique une prédiction en générant une heatmap et des attributs.
    
    Args:
        model: Le modèle ResNet50
        image_tensor: Tensor (1, 3, 224, 224) normalisé
        device: torch device
        class_names: Noms des classes
    
    Returns:
        dict contenant:
            - 'prediction': classe prédite (str)
            - 'confidence': confiance (float 0-1)
            - 'heatmap_base64': heatmap encodée en base64 pour l'HTML
            - 'explanation': texte explicatif
    """
    image_tensor = image_tensor.to(device)
    
    # Forward pass
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
    
    pred_idx = np.argmax(probs)
    confidence = float(probs[pred_idx])
    
    # Générer Grad-CAM
    gradcam = GradCAM(model, model.resnet.layer4)
    heatmap = gradcam.generate_cam(image_tensor, pred_idx)
    
    # Redimensionner heatmap à 224x224 (elle peut être 7x7 depuis ResNet)
    if heatmap.shape != (224, 224):
        heatmap = cv2.resize(heatmap, (224, 224))
    
    # Créer une image pour affichage (dénormaliser le tensor)
    inv_normalize = transforms.Compose([
        transforms.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
                           std=[1/0.229, 1/0.224, 1/0.225])
    ])
    img_denorm = inv_normalize(image_tensor[0]).cpu().numpy()
    img_denorm = np.transpose(img_denorm, (1, 2, 0))
    img_denorm = np.clip(img_denorm * 255, 0, 255).astype(np.uint8)
    
    # Superposer heatmap
    overlay = overlay_heatmap(img_denorm, heatmap, alpha=0.4)
    
    # Encoder en base64 pour HTML
    import base64
    from io import BytesIO
    img_pil = Image.fromarray(overlay)
    buf = BytesIO()
    img_pil.save(buf, format='PNG')
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    
    # Texte explicatif (générique pour tous les modèles)
    explanation = (
        f"<b>Prédiction: {class_names[pred_idx]}</b> (confiance: {confidence:.1%})<br/>"
        f"<br/>"
        f"<b>Interprétation:</b><br/>"
        f"Les zones <span style='color:red'>chaudes (rouges)</span> indiquent les régions "
        f"qui ont le plus influencé la décision du modèle. "
        f"Le modèle a repéré des <b>motifs caractéristiques</b> du visage "
        f"(<b>artefacts, compression, distortions, textures artificielles</b>) pour classer l'image.<br/>"
        f"<br/>"
        f"<b>Confiance:</b> Plus proche de 100%, plus certain du verdict."
    )
    
    return {
        'prediction': class_names[pred_idx],
        'confidence': confidence,
        'heatmap_base64': img_base64,
        'explanation': explanation
    }


# Import pour utiliser dans explainer.py
import torchvision.transforms as transforms
