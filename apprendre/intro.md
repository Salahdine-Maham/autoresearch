# AUTORESEARCH — Cours complet

## 1. LA GRANDE IDEE (le "pourquoi")

Ce projet de Karpathy repose sur une idee simple mais puissante :

> **Et si un agent IA faisait lui-meme la recherche en deep learning pendant que tu dors ?**

Normalement, un chercheur ML fait :
1. Il a une idee ("et si j'augmente le learning rate ?")
2. Il modifie le code
3. Il lance l'entrainement (5 min)
4. Il lit les resultats
5. Si c'est mieux -> garde. Sinon -> annule.
6. Retour a l'etape 1.

**Autoresearch automatise ce cycle.** L'agent IA (Claude, Codex...) fait les etapes 1-6 en boucle infinie. Tu dors 8h -> il fait ~100 experiences.

---

## 2. L'ARCHITECTURE DU PROJET (3 fichiers)

```
prepare.py   <- FIXE, ne touche pas. Donnees + tokenizer + evaluation
train.py     <- L'agent modifie CE fichier. Modele + optimiseur + boucle
program.md   <- Instructions pour l'agent IA. L'humain modifie CE fichier
```

La separation est **intentionnelle** :
- `prepare.py` est le "terrain de jeu fixe" — les regles du jeu ne changent pas
- `train.py` est le "joueur" — l'agent peut tout changer dedans
- `program.md` est le "coach" — toi, l'humain, qui donne les directives

---

## 3. LES CONSTANTES FIXES (`prepare.py`)

```python
MAX_SEQ_LEN = 2048       # chaque sequence = 2048 tokens
TIME_BUDGET = 300        # 5 minutes d'entrainement, pas plus
EVAL_TOKENS = 40 * 524288  # ~20M tokens pour l'evaluation
VOCAB_SIZE = 8192        # taille du vocabulaire
```

**Pourquoi ces choix ?**
- **MAX_SEQ_LEN = 2048** : longueur du contexte. Le modele voit 2048 tokens a la fois. Comme GPT-2. Plus c'est grand, plus il comprend le contexte long, mais plus c'est couteux en memoire (O(n^2) pour l'attention).
- **TIME_BUDGET = 300s** : le "terrain de jeu". Tout le monde a 5 min, quel que soit le GPU. Ca rend les experiences comparables.
- **VOCAB_SIZE = 8192** : petit vocabulaire. GPT-4 utilise ~100K tokens. Ici 8K car le modele est petit.

---

## 4. LE TOKENIZER (comment le texte devient des nombres)

### Concept cle : BPE (Byte Pair Encoding)

Un LLM ne comprend pas du texte. Il comprend des **nombres** (token IDs). Le tokenizer fait la traduction.

```
"Hello world" -> [1547, 892]    (encode)
[1547, 892]   -> "Hello world"  (decode)
```

**BPE** fonctionne ainsi :
1. Commence avec les 256 octets bruts (a, b, c, espace, ...)
2. Cherche la paire de caracteres la plus frequente dans le corpus ("th" par exemple)
3. Fusionne cette paire en un nouveau token
4. Repete jusqu'a atteindre `VOCAB_SIZE`

Dans le code (`prepare.py:141-203`) :
```python
tokenizer = rustbpe.Tokenizer()
tokenizer.train_from_iterator(text_iterator(), vocab_size_no_special, pattern=SPLIT_PATTERN)
```

- `rustbpe` = implementation Rust (rapide) de BPE
- `SPLIT_PATTERN` = regex GPT-4 style qui pre-decoupe le texte (separations naturelles : mots, nombres, ponctuation)
- 4 tokens speciaux reserves dont `<|reserved_0|>` = **BOS** (Beginning Of Sequence)

### token_bytes : la table de conversion

```python
token_bytes_list.append(len(token_str.encode("utf-8")))
```

Chaque token correspond a un certain nombre d'octets UTF-8. C'est crucial pour la metrique **BPB** (Bits Per Byte) — on veut mesurer la compression par rapport aux octets bruts, pas aux tokens (sinon changer le vocab fausserait la comparaison).

---

## 5. LE DATALOADER (comment les donnees arrivent au modele)

### Le dataset : ClimbMix-400B

C'est un dataset de Karpathy — du texte web nettoye, decoupe en "shards" Parquet (~6500 fichiers). On en telecharge 10 pour l'entrainement + 1 pour la validation.

### Le dataloader (`prepare.py:276-337`)

C'est un **packing dataloader** — concept important :

```
Methode naive :   [doc1 PAD PAD PAD] [doc2 PAD PAD] [doc3 PAD PAD PAD PAD]
                  -> beaucoup de gaspillage (padding)

Methode packing : [BOS doc1 BOS doc2 doc3] [BOS doc4 BOS doc5 BOS doc6...]
                  -> 100% d'utilisation, zero padding
```

Le code fait du **best-fit packing** :
1. Pour chaque ligne du batch (de taille `T+1` = 2049 tokens)
2. Il cherche dans un buffer le plus grand document qui **tient entier**
3. S'il n'en trouve pas -> il coupe le plus petit pour remplir exactement
4. Chaque document commence par un **BOS token**

Pourquoi T+1 ? Parce qu'on a besoin de `inputs[0:T]` et `targets[1:T+1]` — la cible est le token suivant, donc il faut 1 token de plus.

```python
cpu_inputs.copy_(row_buffer[:, :-1])   # tokens 0 a T-1
cpu_targets.copy_(row_buffer[:, 1:])   # tokens 1 a T
```

C'est le **next-token prediction** : le modele voit le token i et doit predire le token i+1.

### Le transfert CPU -> GPU

```python
cpu_buffer = torch.empty(..., pin_memory=True)   # memoire "epinglee" = transfert DMA rapide
gpu_buffer.copy_(cpu_buffer, non_blocking=True)   # copie asynchrone
```

`pin_memory` + `non_blocking` = le CPU prepare le batch suivant pendant que le GPU calcule. C'est du **pipelining**.

---

## 6. LE MODELE GPT (`train.py` — le coeur)

### 6.1 GPTConfig — la carte d'identite du modele

```python
@dataclass
class GPTConfig:
    sequence_len: int = 2048    # longueur du contexte
    vocab_size: int = 32768     # taille du vocabulaire
    n_layer: int = 12           # nombre de couches (profondeur)
    n_head: int = 6             # nombre de tetes d'attention
    n_kv_head: int = 6          # tetes pour K et V (GQA si < n_head)
    n_embd: int = 768           # dimension du modele
    window_pattern: str = "SSSL" # pattern de fenetre d'attention
```

**Comment DEPTH controle tout :**
```python
ASPECT_RATIO = 64
base_dim = depth * ASPECT_RATIO     # DEPTH=8 -> base_dim=512
model_dim = arrondi au HEAD_DIM     # 512 (deja multiple de 128)
num_heads = model_dim // HEAD_DIM   # 512/128 = 4 tetes
```

Donc `DEPTH` est **le seul knob** : il controle a la fois la profondeur ET la largeur. Plus de depth = plus de couches ET un modele plus large.

| DEPTH | n_embd | n_head | ~Params |
|-------|--------|--------|---------|
| 6     | 384    | 3      | 26M     |
| 8     | 512    | 4      | 50M     |
| 10    | 640    | 5      | 86M     |
| 12    | 768    | 6      | 120M+   |

### 6.2 L'Embedding — transformer les IDs en vecteurs

```python
self.transformer = nn.ModuleDict({
    "wte": nn.Embedding(config.vocab_size, config.n_embd),  # Word Token Embedding
    ...
})
```

Chaque token ID est converti en un **vecteur dense** de dimension `n_embd`. C'est un simple lookup dans une table.

```
token 1547 -> vecteur [0.23, -0.15, 0.87, ..., 0.44]  (512 dimensions)
```

Apres l'embedding, on normalise : `x = norm(x)` (RMS Norm).

### 6.3 L'Attention — le mecanisme central du Transformer

C'est **LE concept cle** de tout le projet. L'attention permet a chaque token de "regarder" les tokens precedents pour decider quoi predire ensuite.

#### L'intuition

Phrase : "Le chat mange la _____"

Pour predire le mot manquant, le token "_____" doit **porter attention** a :
- "mange" (c'est un verbe -> il faut un complement)
- "chat" (c'est un chat qui mange -> "souris" ? "croquette" ?)

L'attention calcule : "combien chaque token precedent est pertinent pour moi ?"

#### Les matrices Q, K, V

```python
self.c_q = nn.Linear(n_embd, n_head * head_dim)    # Query
self.c_k = nn.Linear(n_embd, n_kv_head * head_dim)  # Key
self.c_v = nn.Linear(n_embd, n_kv_head * head_dim)  # Value
```

**Analogie** : imagine une bibliotheque.
- **Query (Q)** = ta question ("je cherche des livres sur les chats")
- **Key (K)** = le titre de chaque livre (pour savoir s'il correspond)
- **Value (V)** = le contenu du livre (ce que tu lis si c'est pertinent)

Le score d'attention = `Q @ K.T` (similarite cosinus-like entre ta question et chaque titre)
Puis softmax -> on pondere les Values par ces scores.

#### Multi-Head Attention

Au lieu d'une seule "question", le modele en pose **plusieurs en parallele** (= n_head). Chaque tete peut se specialiser :
- Tete 1 : relations syntaxiques (sujet-verbe)
- Tete 2 : relations semantiques (chat-souris)
- Tete 3 : position relative

```python
q = self.c_q(x).view(B, T, self.n_head, self.head_dim)  # reshape en tetes
```

#### Rotary Position Embeddings (RoPE)

Le Transformer de base ne sait pas l'**ordre** des tokens. RoPE injecte l'information de position en tournant les vecteurs Q et K dans un espace de frequences.

```python
def apply_rotary_emb(x, cos, sin):
    x1, x2 = x[..., :d], x[..., d:]       # coupe le vecteur en deux moities
    y1 = x1 * cos + x2 * sin               # rotation 2D
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)
```

**Intuition** : chaque position fait "tourner" les vecteurs d'un angle different. Deux tokens proches auront des rotations similaires -> score d'attention eleve. Deux tokens eloignes -> rotations tres differentes -> score plus bas. C'est une facon elegante d'encoder la distance relative.

Les frequences sont calculees a l'avance :
```python
inv_freq = 1.0 / (10000 ** (channel_range / head_dim))
freqs = torch.outer(positions, inv_freq)
```

Basses frequences = variations lentes (contexte long), hautes frequences = variations rapides (contexte local).

#### QK-Norm

```python
q, k = norm(q), norm(k)
```

On normalise Q et K avant le produit scalaire. Ca stabilise l'entrainement en evitant que les scores d'attention explosent.

#### Sliding Window Attention

```python
WINDOW_PATTERN = "SSSL"  # S=Short, L=Long
```

Au lieu que chaque token regarde TOUS les tokens precedents (couteux !), certaines couches ne regardent qu'une **fenetre** :
- **S (Short)** = fenetre de `seq_len/2` = 1024 tokens
- **L (Long)** = fenetre complete = 2048 tokens

Pattern "SSSL" sur 8 couches : `S, S, S, L, S, S, S, L`
La derniere couche est **toujours L** (forcee par le code).

**Pourquoi ?** : Les couches basses capturent des patterns locaux (syntaxe). Seules quelques couches ont besoin de "voir loin" (semantique globale). Ca reduit le cout en O(n * w) au lieu de O(n^2).

#### SDPA Fallback (adaptation RTX 5070 Ti)

```python
if USE_FA3:
    y = fa3.flash_attn_func(q, k, v, causal=True, window_size=window_size)
else:
    q = q.transpose(1, 2)  # (B, T, heads, dim) -> (B, heads, T, dim)
    ...
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

FA3 (Flash Attention 3) est un kernel CUDA ultra-optimise mais **seulement pour Hopper (H100, SM 9.0)**. Sur d'autres GPUs, on utilise PyTorch SDPA, qui est plus lent mais universel.

Le `is_causal=True` = masque triangulaire : le token i ne peut voir que les tokens 0..i (pas le futur).

### 6.4 Le MLP — la "memoire" du modele

```python
class MLP(nn.Module):
    def __init__(self, config):
        self.c_fc = nn.Linear(n_embd, 4 * n_embd)    # expand
        self.c_proj = nn.Linear(4 * n_embd, n_embd)   # project back

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()    # ReluSquared activation !
        x = self.c_proj(x)
        return x
```

L'attention fait la "communication" entre tokens. Le MLP fait le "raisonnement" sur chaque token individuellement.

Architecture : `n_embd -> 4*n_embd -> n_embd` (expand puis compress).

**ReLU^2 (ReluSquared)** : `max(0, x)^2`. C'est plus sharp que GELU — ca produit des activations **plus sparse** (beaucoup de zeros). C'est une trouvaille recente qui marche bien en pratique.

### 6.5 Le Block — Attention + MLP combines

```python
class Block(nn.Module):
    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(norm(x), ve, cos_sin, window_size)   # attention + residual
        x = x + self.mlp(norm(x))                               # MLP + residual
        return x
```

Chaque block fait :
1. Normalise -> Attention -> **Ajoute au residu** (connexion residuelle)
2. Normalise -> MLP -> **Ajoute au residu**

Les **connexions residuelles** (`x = x + ...`) sont critiques : sans elles, les gradients ne passent pas a travers 8+ couches. C'est ce qui permet d'empiler plein de blocks.

La normalisation est **Pre-Norm** (on normalise AVANT chaque sous-couche), pas Post-Norm (apres). Pre-Norm est plus stable pour l'entrainement.

### 6.6 Les innovations specifiques de nanochat

#### Residual & x0 lambdas (connexion residuelle ponderee)

```python
self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))

# Dans le forward :
x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
```

Au lieu de juste `x = x + block(x)`, on fait :
```
x = lambda_resid * x + lambda_x0 * x0 + block(x)
```

ou `x0` est l'embedding initial. Chaque couche peut :
- `resid_lambda` : controler combien du "passe" (x courant) elle garde
- `x0_lambda` : re-injecter l'embedding d'entree directement

C'est inspire de **ResFormer** — ca aide les couches profondes a ne pas "oublier" l'entree.

#### Value Embeddings (VE)

```python
self.value_embeds = nn.ModuleDict({
    str(i): nn.Embedding(config.vocab_size, kv_dim)
    for i in range(config.n_layer) if has_ve(i, config.n_layer)
})
```

En plus de V = Wv * x (la value calculee), on ajoute une **value embedding** directe depuis le token ID. C'est comme un "raccourci" : au lieu de transformer x -> V, on lookup directement token_id -> VE.

```python
if ve is not None:
    gate = 2 * torch.sigmoid(self.ve_gate(x[..., :32]))  # gate [0, 2]
    v = v + gate * ve                                       # mix
```

Le gate est **input-dependent** : le modele decide dynamiquement combien de VE melanger. `sigmoid(0) = 0.5`, `* 2 = 1.0` -> neutre au debut.

Seulement les couches alternees ont des VE (`has_ve`) — pour economiser de la memoire (ces embeddings sont GROS : `vocab_size * kv_dim`).

### 6.7 Le softcap des logits

```python
softcap = 15
logits = self.lm_head(x)
logits = logits.float()
logits = softcap * torch.tanh(logits / softcap)
```

`tanh(x/15) * 15` borne les logits dans [-15, +15]. Ca empeche le modele de devenir "trop confiant" sur un token (logit -> infini). C'est une technique de **Gemma/Gemini** de Google.

### 6.8 La loss : Cross-Entropy

```python
loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
```

Pour chaque position, le modele produit une distribution de probabilite sur 8192 tokens. La cross-entropy mesure "a quel point la vraie reponse etait probable". Plus la loss est basse, mieux le modele predit.

---

## 7. L'OPTIMISEUR — MuonAdamW

C'est un **optimiseur hybride** : deux algorithmes differents pour deux types de parametres.

### 7.1 AdamW (pour embeddings, scalaires)

Adam = le standard du deep learning. Il maintient :
- `exp_avg` = moyenne mobile des gradients (momentum, direction)
- `exp_avg_sq` = moyenne mobile des gradients^2 (variance, step size adaptatif)

```python
exp_avg.lerp_(grad, 1 - beta1)              # m = beta1*m + (1-beta1)*grad
exp_avg_sq.lerp_(grad.square(), 1 - beta2)   # v = beta2*v + (1-beta2)*grad^2
p.add_(m / sqrt(v), alpha=-lr)               # mise a jour
```

**Weight Decay** (AdamW) : on "pousse" les poids vers zero pour la regularisation :
```python
p.mul_(1 - lr * wd)
```

### 7.2 Muon (pour les matrices du transformer)

Muon est un optimiseur **recent et exotique**. L'idee : au lieu de juste descendre le gradient, on **orthogonalise** la mise a jour.

#### Pourquoi ?

Les matrices de poids d'un transformer sont des transformations lineaires. En les gardant "proches de l'orthogonalite", on preserve les normes des vecteurs a travers les couches -> gradients plus stables -> entrainement plus rapide.

#### La "Polar Express" (decomposition polaire)

```python
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    ...
]
```

C'est une **approximation polynomiale de la decomposition polaire**. La decomposition polaire d'une matrice M donne M = U * P, ou U est orthogonale. Au lieu de calculer la SVD (tres couteux), on itere :

```python
for a, b, c in polar_express_coeffs[:ns_steps]:
    A = X.mT @ X
    B = b * A + c * (A @ A)
    X = a * X + X @ B
```

Chaque iteration rapproche X de la partie orthogonale de M. 5 iterations (`ns_steps=5`) suffisent.

#### Nesterov Momentum

```python
momentum_buffer.lerp_(stacked_grads, 1 - momentum)
g = stacked_grads.lerp_(momentum_buffer, momentum)
```

Comme Adam a du momentum, Muon aussi. Nesterov = on "regarde en avant" avant de calculer le gradient.

#### NorMuon variance reduction

Apres l'orthogonalisation, on normalise la variance par dimension pour que le learning rate soit calibre automatiquement :
```python
second_momentum_buffer.lerp_(v_mean, 1 - beta2)
step_size = second_momentum_buffer.rsqrt()
```

#### Cautious Weight Decay

```python
mask = (g * stacked_params) >= 0
stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)
```

Le weight decay ne s'applique que quand le gradient et le poids **sont du meme signe**. Si le gradient dit "augmente" et le poids est positif -> le weight decay aide (pousse vers zero). Si c'est le contraire -> on skip le decay. C'est plus intelligent que le decay brut.

---

## 8. LES HYPERPARAMETRES

```python
TOTAL_BATCH_SIZE = 491520   # ~491K tokens par step
DEPTH = 8                   # profondeur (controle aussi la largeur)
DEVICE_BATCH_SIZE = 24      # nombre de sequences par micro-batch
```

### Gradient Accumulation

```python
grad_accum_steps = TOTAL_BATCH_SIZE // (DEVICE_BATCH_SIZE * MAX_SEQ_LEN)
# 491520 // (24 * 2048) = 491520 // 49152 = 10
```

Le GPU ne peut pas traiter 491K tokens d'un coup. On decoupe en 10 micro-batches de 24*2048 = 49152 tokens, on accumule les gradients, puis on fait UN step d'optimiseur.

C'est **mathematiquement identique** a un batch de 491K, mais ca tient en memoire.

### LR Schedule

```python
def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:            # 0% — pas de warmup
        return progress / WARMUP_RATIO
    elif progress < 1.0 - WARMDOWN_RATIO:  # 0% -> 50% — plein LR
        return 1.0
    else:                                   # 50% -> 100% — cooldown
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown * 1.0               # descend vers 0
```

Le LR schedule est base sur le **temps** (pas les steps) :
- Premiere moitie : LR plein
- Deuxieme moitie : decroissance lineaire vers 0

Base sur le temps plutot que les steps car le TIME_BUDGET est fixe.

---

## 9. LA BOUCLE D'ENTRAINEMENT

```python
while True:
    # 1. Forward + Backward (gradient accumulation)
    for micro_step in range(grad_accum_steps):
        with autocast_ctx:           # bf16 mixed precision
            loss = model(x, y)
        loss = loss / grad_accum_steps  # normalise pour accumulation
        loss.backward()
        x, y, epoch = next(train_loader)  # prefetch prochain batch

    # 2. Update les schedules
    progress = total_training_time / TIME_BUDGET
    lrm = get_lr_multiplier(progress)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm

    # 3. Optimizer step
    optimizer.step()
    model.zero_grad(set_to_none=True)

    # 4. Stop quand le temps est ecoule
    if step > 10 and total_training_time >= TIME_BUDGET:
        break
```

Points importants :
- **autocast bf16** : les calculs se font en bfloat16 (16 bits) au lieu de float32 -> 2x plus rapide, 2x moins de memoire
- `loss / grad_accum_steps` : sans ca, le gradient serait 10x trop grand
- `set_to_none=True` : au lieu de mettre les gradients a 0, on les supprime -> economise de la memoire
- Les 10 premiers steps sont ignores pour le timing (compilation torch.compile)

### Le GC trick

```python
if step == 0:
    gc.collect()
    gc.freeze()
    gc.disable()
```

Le garbage collector Python cause des pauses de ~500ms. On le desactive apres le premier step car le pattern de memoire est stable (pas de nouvelles allocations). On le relance toutes les 5000 steps par prudence.

---

## 10. L'EVALUATION — Bits Per Byte (BPB)

```python
def evaluate_bpb(model, tokenizer, batch_size):
    for _ in range(steps):
        loss_flat = model(x, y, reduction='none')  # loss par token
        nbytes = token_bytes[y_flat]                 # octets par token
        mask = nbytes > 0                            # ignore tokens speciaux
        total_nats += (loss_flat * mask).sum()
        total_bytes += nbytes.sum()
    return total_nats / (math.log(2) * total_bytes)
```

**Pourquoi BPB et pas juste la loss ?**

La cross-entropy classique mesure des "nats par token". Mais si tu changes le vocabulaire (8K -> 4K tokens), un "token" ne represente plus la meme quantite de texte. La comparaison est injuste.

**BPB** (Bits Per Byte) normalise par les **octets UTF-8** du texte original :
- On somme les nats de loss
- On somme les octets correspondants
- On divise : nats_totaux / (ln(2) * octets_totaux)

Le `ln(2)` convertit des nats (base e) en bits (base 2).

**Resultat** : ~1.15-1.19 BPB sur nos runs. Pour comparaison, GPT-2 petit fait ~1.0 BPB sur des datasets similaires. Les meilleurs LLMs modernes font ~0.7-0.8 BPB.

---

## 11. MFU — Model FLOPs Utilization

```python
mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE / dt / GPU_BF16_PEAK_FLOPS
```

Le MFU mesure : "quel % de la puissance theorique du GPU on utilise ?"

- `num_flops_per_token` = FLOPs estimes par token (~6N, N = params hors embeddings)
- `dt` = temps par step
- `GPU_BF16_PEAK_FLOPS` = capacite theorique du GPU

Sur H100 avec FA3, Karpathy obtient ~40% MFU. Sur une RTX 5070 Ti avec SDPA fallback, on obtient ~9.8%.

---

## 12. RESUME — Ce qu'il faut retenir pour construire un projet similaire

| Concept | Role | Fichier |
|---------|------|---------|
| Tokenizer BPE | Texte -> IDs | prepare.py |
| Packing Dataloader | Efficacite 100%, pas de padding | prepare.py |
| Embedding + RoPE | IDs -> vecteurs positionnels | train.py |
| Multi-Head Attention | Communication entre tokens | train.py |
| MLP (ReLU^2) | Raisonnement par token | train.py |
| Residual connections | Flux de gradient | train.py |
| Value Embeddings | Raccourci embedding -> attention | train.py |
| Pre-Norm (RMSNorm) | Stabilite de l'entrainement | train.py |
| Softcap logits | Empeche la sur-confiance | train.py |
| AdamW | Optimiseur pour embeddings | train.py |
| Muon (polar express) | Optimiseur orthogonal pour matrices | train.py |
| bf16 mixed precision | 2x vitesse, 2x moins de memoire | train.py |
| Gradient accumulation | Gros batch sans OOM | train.py |
| BPB metric | Evaluation vocab-independante | prepare.py |
| Time-based LR schedule | Compatible avec budget fixe | train.py |
