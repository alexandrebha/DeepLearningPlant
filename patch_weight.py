import torch
import torch.nn.functional as F
from dataloader import HerbariumDataset
from torchvision import transforms
import matplotlib.pyplot as plt

def compute_patch_weights(mask, patch_size=16):
    """
    Transforme un masque binaire (B, 1, H, W) en poids par patch (B, N_patches).
    Args:
        mask: Tensor (Batch, 1, 224, 224) avec des 0 et des 1
        patch_size: Taille du patch (ex: 16 pour la branche Large, 12 pour Small)
    Returns:
        weights: Tensor (Batch, N_patches)
    """
    # 1. On utilise un Average Pooling pour calculer la moyenne de pixels "plante" par patch
    # Si le patch fait 16x16 pixels, et qu'il y a 50% de plante, le résultat sera 0.5
    r_p = F.avg_pool2d(mask, kernel_size=patch_size, stride=patch_size)
    
    # r_p est maintenant de taille (Batch, 1, 14, 14) pour patch_size=16
    
    # 2. Application de la fonction f(r) [cite: 50-54]
    # Exemple : Linéaire w = 0.1 + r (On garde toujours un petit poids 0.1 pour le fond)
    epsilon = 0.1
    w_p = epsilon + r_p
    
    # 3. Aplatir pour avoir une liste de patchs (Batch, 196)
    # On enlève les dimensions inutiles
    w_p_flat = w_p.flatten(1) 
    
    return w_p_flat, r_p

# --- TEST SUR TON CPU ---
if __name__ == "__main__":
    # 1. Charger une image
    tx = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    # Utilise ton dataloader existant
    ds = HerbariumDataset("dataset.csv", ".", transform=tx)
    
    # Prenons la 1ère image
    sample = ds[0]
    mask = sample['mask'].unsqueeze(0) # Ajoute dimension Batch -> (1, 1, 224, 224)
    
    print(f"Taille du masque original : {mask.shape}")
    
    # 2. Calculer les poids pour un Patch de 16 (Branche Large)
    weights_flat, weights_grid = compute_patch_weights(mask, patch_size=16)
    
    print(f"Taille de la grille de poids : {weights_grid.shape}")
    print(f"Poids du premier patch : {weights_flat[0, 0]:.4f}")
    print(f"Poids moyen sur l'image : {weights_flat.mean():.4f}")
    
    # 3. Petit affichage graphique (optionnel, si tu as matplotlib)
    # Ça te permet de voir si la grille "ressemble" à la plante
    try:
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        plt.title("Masque Original")
        plt.imshow(mask[0, 0], cmap='gray')
        
        plt.subplot(1, 2, 2)
        plt.title("Poids par Patch (14x14)")
        plt.imshow(weights_grid[0, 0], cmap='hot') # 'hot' : plus c'est rouge/blanc, plus le poids est fort
        
        plt.savefig("visu_poids.png")
        print("Image 'visu_poids.png' sauvegardée ! Regarde-la pour vérifier.")
    except Exception as e:
        print("Pas de visualisation graphique (matplotlib manquant ou erreur).")