import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from sklearn.metrics import accuracy_score

# Importation de tes modules
from dataloader import HerbariumDataset
from model import SimpleCrossViT

# --- PARAMÈTRES ---
CONFIG = "A"          # "A", "B", "C1", "C2"
USE_WEIGHTING = True  # Active la pondération par patch (Partie 3)
BATCH_SIZE = 4        # <--- Modifié pour ton CPU (était 16)
LR = 1e-4
EPOCHS = 1            # <--- Modifié pour ton CPU (était 2 ou 5)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE} | Config: {CONFIG} | Pondération (Partie 3): {USE_WEIGHTING}")

# --- 1. PRÉPARATION ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

full_dataset = HerbariumDataset("dataset.csv", ".", transform=transform)

train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 2. SETUP ---
model = SimpleCrossViT(num_classes=2).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR)

# --- 3. FONCTIONS UTILITAIRES ---
def get_inputs(batch):
    """ Prépare les entrées selon la Config A/B/C1/C2 et charge le masque """
    imgs_orig = batch['original'].to(DEVICE)
    imgs_seg = batch['segmented'].to(DEVICE)
    
    # On charge le masque uniquement si la pondération est activée
    mask = batch['mask'].to(DEVICE) if USE_WEIGHTING else None 
    
    # [cite_start]Logique des configurations [cite: 12-18]
    if CONFIG == "A":   input_s, input_l = imgs_orig, imgs_orig
    elif CONFIG == "B": input_s, input_l = imgs_seg, imgs_seg
    elif CONFIG == "C1": input_s, input_l = imgs_orig, imgs_seg
    elif CONFIG == "C2": input_s, input_l = imgs_seg, imgs_orig
    
    return input_s, input_l, mask

def train_one_epoch(epoch_index):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []

    for i, batch in enumerate(train_loader):
        # On utilise la fonction utilitaire pour être propre
        input_s, input_l, mask = get_inputs(batch)
        labels = batch['label'].to(DEVICE)

        optimizer.zero_grad()
        
        # --- APPEL DU MODÈLE (Avec ou Sans Masque) ---
        # C'est ici que la magie de la Partie 3 opère
        outputs = model(input_s, input_l, mask=mask)
        
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / len(train_loader)
    acc = accuracy_score(all_labels, all_preds)
    print(f"Epoch {epoch_index+1} | Train Loss: {avg_loss:.4f} | Train Acc: {acc:.4f}")

def validate(epoch_index):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in val_loader:
            input_s, input_l, mask = get_inputs(batch)
            labels = batch['label'].to(DEVICE)

            # En validation aussi, on utilise le masque !
            outputs = model(input_s, input_l, mask=mask)
            
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / len(val_loader)
    acc = accuracy_score(all_labels, all_preds)
    print(f"Epoch {epoch_index+1} | Val Loss:   {avg_loss:.4f} | Val Acc:   {acc:.4f}")
    print("-" * 50)

# --- START ---
if __name__ == "__main__":
    print("Démarrage du protocole expérimental...")
    for epoch in range(EPOCHS):
        train_one_epoch(epoch)
        validate(epoch)
    print("Test terminé avec succès.")