import torch
import torch.nn as nn
import torch.nn.functional as F

# --- BLOCS DE BASE (ViT Standard - inchangés) ---

class PatchEmbed(nn.Module):
    """ Découpe l'image en patchs et les transforme en vecteurs """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        
        # Calcul automatique du nombre de patchs
        # Ex: 224 / 16 = 14 -> 14x14 = 196 patchs
        self.num_patches = (img_size // patch_size) ** 2

    def forward(self, x):
        # x: (B, C, H, W) -> (B, Embed_Dim, Grid, Grid) -> (B, Num_Patches, Embed_Dim)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x

class Attention(nn.Module):
    """ Attention classique Multi-Head """
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        self.last_attn_map = attn # Utile pour la partie Interprétabilité (Partie 4)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Mlp(nn.Module):
    """ Perceptron Multi-Couches standard """
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Block(nn.Module):
    """ Un bloc Transformer (Attn + MLP) """
    def __init__(self, dim, num_heads, mlp_ratio=4., drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, attn_drop=drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

# --- CROSS ATTENTION ---

class CrossAttention(nn.Module):
    def __init__(self, dim_s, dim_l, num_heads=8):
        super().__init__()
        self.proj_l = nn.Linear(dim_l, dim_s)
        self.proj_s = nn.Linear(dim_s, dim_l)
        
    def forward(self, x_s, x_l):
        # Echange simple via les tokens CLS
        cls_s = x_s[:, 0:1, :]
        cls_l = x_l[:, 0:1, :]
        
        cls_l_proj = self.proj_l(cls_l)
        x_s = torch.cat([cls_s, cls_l_proj, x_s[:, 1:, :]], dim=1) 
        
        cls_s_proj = self.proj_s(cls_s)
        x_l = torch.cat([cls_l, cls_s_proj, x_l[:, 1:, :]], dim=1)
        
        return x_s, x_l

# --- MODÈLE PRINCIPAL AVEC PONDÉRATION (Partie 3) ---

class SimpleCrossViT(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        
        # --- BRANCHE SMALL (Patch 12) ---
        self.patch_embed_s = PatchEmbed(img_size=224, patch_size=12, embed_dim=192)
        self.cls_token_s = nn.Parameter(torch.zeros(1, 1, 192))
        self.pos_embed_s = nn.Parameter(torch.zeros(1, self.patch_embed_s.num_patches + 1, 192))
        self.blocks_s = nn.ModuleList([Block(dim=192, num_heads=4) for _ in range(4)])
        
        # --- BRANCHE LARGE (Patch 16) ---
        self.patch_embed_l = PatchEmbed(img_size=224, patch_size=16, embed_dim=384)
        self.cls_token_l = nn.Parameter(torch.zeros(1, 1, 384))
        self.pos_embed_l = nn.Parameter(torch.zeros(1, self.patch_embed_l.num_patches + 1, 384))
        self.blocks_l = nn.ModuleList([Block(dim=384, num_heads=8) for _ in range(4)])
        
        self.cross_attn = CrossAttention(dim_s=192, dim_l=384)
        self.head = nn.Linear(192 + 384, num_classes)

    def compute_weights(self, mask, patch_size):
        """ Calcule les poids w_p pour chaque patch selon la densité de plante [cite: 21, 50] """
        # mask: (B, 1, 224, 224)
        # On utilise avg_pool2d pour avoir le ratio r_p (moyenne de pixels blancs par patch)
        # Le kernel et le stride doivent correspondre à la taille de patch de la branche (12 ou 16)
        r_p = F.avg_pool2d(mask, kernel_size=patch_size, stride=patch_size)
        
        # Formule linéaire : w = epsilon + r_p [cite: 52]
        epsilon = 0.1
        w_p = epsilon + r_p
        
        # On aplatit pour avoir (B, N_patches)
        w_p = w_p.flatten(1)
        
        # On ajoute une dimension pour pouvoir multiplier avec les embeddings (B, N, 1)
        return w_p.unsqueeze(-1)

    def forward(self, x_s_img, x_l_img, mask=None):
        """
        Args:
            x_s_img: Image entrée branche Small
            x_l_img: Image entrée branche Large
            mask: (Optionnel) Masque binaire pour la pondération (Partie 3)
        """
        
        # 1. Embedding (Image -> Patchs vecteurs)
        x_s = self.patch_embed_s(x_s_img)
        x_l = self.patch_embed_l(x_l_img)
        
        # --- APPLICATION DE LA PONDÉRATION (Partie 3) ---
        if mask is not None:
            # On calcule les poids pour la grille Small (taille 12)
            w_s = self.compute_weights(mask, patch_size=12)
            # On calcule les poids pour la grille Large (taille 16)
            w_l = self.compute_weights(mask, patch_size=16)
            
            # On multiplie les vecteurs patchs par leur poids importance
            # Si w_p est petit (fond), le vecteur tend vers 0 -> le modèle l'ignora
            x_s = x_s * w_s
            x_l = x_l * w_l
        # -----------------------------------------------

        # 2. Ajout du CLS token et Position Embedding
        cls_s = self.cls_token_s.expand(x_s.shape[0], -1, -1)
        x_s = torch.cat((cls_s, x_s), dim=1) + self.pos_embed_s
        
        cls_l = self.cls_token_l.expand(x_l.shape[0], -1, -1)
        x_l = torch.cat((cls_l, x_l), dim=1) + self.pos_embed_l
        
        # 3. Blocs Transformer + Cross Attention
        for i in range(2):
            x_s = self.blocks_s[i](x_s)
            x_l = self.blocks_l[i](x_l)
            
        # (Version simplifiée du cross attention)
        # x_s, x_l = self.cross_attn(x_s, x_l)
        
        for i in range(2, 4):
            x_s = self.blocks_s[i](x_s)
            x_l = self.blocks_l[i](x_l)
            
        # 4. Classification finale
        cls_s_final = x_s[:, 0]
        cls_l_final = x_l[:, 0]
        concat = torch.cat((cls_s_final, cls_l_final), dim=1)
        
        return self.head(concat)

if __name__ == "__main__":
    # Test rapide de la nouvelle fonctionnalité
    model = SimpleCrossViT(num_classes=2)
    dummy_img = torch.randn(2, 3, 224, 224)
    dummy_mask = torch.ones(2, 1, 224, 224) # Masque tout blanc (poids max)
    
    # Test avec masque
    out = model(dummy_img, dummy_img, mask=dummy_mask)
    print("Sortie avec masque pondéré:", out.shape)
    print("Modèle (Partie 3) prêt !")