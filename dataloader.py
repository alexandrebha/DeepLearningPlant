import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class HerbariumDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        """
        Args:
            csv_file (string): Chemin vers le fichier csv.
            root_dir (string): Dossier racine.
            transform (callable, optional): Transformations à appliquer aux IMAGES RGB seulement.
        """
        # 1. Lecture avec header=1 pour sauter la ligne "Data_mazene..."
        self.df = pd.read_csv(csv_file, header=1)
        
        # 2. Nettoyage : on s'assure qu'on a bien des 0 et des 1
        # On garde les lignes où 'epines' n'est pas vide (NaN)
        self.df = self.df.dropna(subset=['epines'])
        
        self.root_dir = root_dir
        self.transform = transform
        self.orig_dir = "mission_herbonaute_2000"
        self.seg_dir = "mission_herbonaute_2000_seg_black"

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # --- 1. Gestion des noms de fichiers ---
        # Le nom de l'image vient de la colonne 'code'
        img_code = str(row['code']).replace('.0', '') # Enlève le .0 si c'est lu comme un float
        if not img_code.endswith('.jpg'):
            img_name = f"{img_code}.jpg"
        else:
            img_name = img_code
            
        # --- 2. Gestion du label ---
        label_val = int(row['epines'])

        # --- 3. Chargement des images ---
        orig_path = os.path.join(self.root_dir, self.orig_dir, img_name)
        seg_path = os.path.join(self.root_dir, self.seg_dir, img_name)

        try:
            image_orig = Image.open(orig_path).convert("RGB")
            image_seg = Image.open(seg_path).convert("RGB")
        except (FileNotFoundError, OSError):
            # En cas d'erreur, on passe à l'image suivante
            return self.__getitem__((idx + 1) % len(self.df))

        # --- 4. Création du masque ---
        # Convertir en gris -> Seuil -> Masque binaire
        # Tout ce qui n'est pas noir (>10) devient blanc (255)
        mask = image_seg.convert("L").point(lambda p: 255 if p > 10 else 0)

        # --- 5. Application des transformations (LA CORRECTION EST ICI) ---
        
        # A) Pour les IMAGES RGB (Originale et Segmentée)
        # On applique la transformation passée en argument (Resize + Normalize etc.)
        if self.transform:
            image_orig = self.transform(image_orig)
            image_seg = self.transform(image_seg)

        # B) Pour le MASQUE
        # On le traite À PART. On veut juste le redimensionner et le mettre en Tensor.
        # On n'applique SURTOUT PAS la Normalisation couleur.
        
        # Resize : Nearest pour garder des valeurs nettes (0 ou 1) sans flou
        mask_transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor()
        ])
        mask = mask_transform(mask)

        return {
            "original": image_orig,
            "segmented": image_seg,
            "mask": mask,
            "label": torch.tensor(label_val, dtype=torch.long)
        }

# --- BLOC DE TEST ---
if __name__ == "__main__":
    # Simulation de la transformation utilisée dans train.py
    tx = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Création du dataset
    ds = HerbariumDataset("dataset.csv", ".", transform=tx)
    
    print(f"Dataset chargé avec {len(ds)} images.")
    
    if len(ds) > 0:
        sample = ds[0]
        print("Taille image originale (Normalisée):", sample['original'].shape) # Doit être [3, 224, 224]
        print("Taille masque (Non normalisé):", sample['mask'].shape)         # Doit être [1, 224, 224]
        print("Label:", sample['label'])