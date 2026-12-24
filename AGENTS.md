# ruxi

Serveur d'inférence écrit de zéro en Rust + CUDA pour **un seul modèle**, `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M`, sur **une seule machine** : Ryzen 9 8940HX (AVX512-VNNI), 30 Go de RAM, RTX 5070 Laptop 8 Go (PCIe 4.0 x8). API compatible OpenAI, utilisée par opencode. Ce n'est pas un moteur généraliste : les dimensions du modèle sont des constantes, et c'est voulu.

## Commandes

```sh
cargo build --release                     # nvcc compile aussi kernels/kernels.cu (build.rs, CUDA_HOME sinon /usr/local/cuda)
cargo test --release                      # noyau CPU des experts contre une référence scalaire, sans GPU ni modèle
./target/release/ruxi                     # serveur sur http://127.0.0.1:9931/v1 (--help pour les options)
tools/capped.sh verify tests/gold         # précision contre llama.cpp, ~1 min
tools/capped.sh bench                     # vitesse du moteur, ~1 min
RUXI_ONLY=fixed tools/capped.sh bench     # même texte imposé à chaque fois : à utiliser pour comparer deux versions (±1 %)
tools/capped.sh bench --sweep 2:0.3:48,3:0.4:24   # compare des réglages draft:draft-min:swap
RUXI_PROF=1 RUXI_ONLY=french tools/capped.sh bench   # temps par noyau GPU (ralentit tout)
tools/bench.py [URL]                      # vitesse par l'API, marche aussi avec llama.cpp
tools/reference.py [URL] [DIR]            # régénère les références depuis un llama.cpp en marche
```

Le chargement prend ~15 s. `~/serve-qwen4.sh` (llama.cpp) utilise le même port : un seul des deux à la fois.

## RAM : la règle la plus importante

Le modèle occupe ~17 Go **épinglés, donc impossibles à mettre en swap**. Une erreur ici fige tout le bureau, c'est déjà arrivé.

- Jamais deux instances (ni ruxi + llama.cpp) en même temps. Pour les essais, passer par `tools/capped.sh` (plafond de 21 Go).
- `Pinned` libère sa mémoire dans `Drop`. Toute nouvelle allocation épinglée doit être bornée ; attendre le GPU (`sync`) avant de libérer un tampon utilisé.
- Épingler les experts couche par couche, avant de lire les données (`load_experts`) : en un seul bloc, Linux migre les pages, demande autant de mémoire en plus et se bloque.
- Garde-fous à conserver : refus de démarrer si la RAM libre ne suffit pas (`--min-free`), `oom_score_adj`, pas de conversation mise de côté si la RAM manque.
- Table n-gram, embeddings et module image restent dans des fichiers mappés (`Tensor::map`), que le noyau peut évincer.
- Après un changement de ce côté, envoyer plusieurs séries de requêtes et vérifier que `RssShmem` dans `/proc/PID/status` se stabilise (~640 Mio).

## Code

| Fichier | Rôle |
|---|---|
| `kernels/kernels.cu` | tous les noyaux GPU |
| `src/cuda.rs` | FFI du pilote et de cuBLAS, `args!`, profileur |
| `src/engine.rs` | chargement, mémoire GPU, couches, répartition des experts |
| `src/forward.rs` | passe avant, cache d'experts, KV, n-grammes, couche MTP, checkpoints |
| `src/cpu.rs` | experts Q4_K sur CPU en AVX512, groupe de threads |
| `src/sample.rs` | échantillonnage et génération spéculative |
| `src/chat.rs` | gabarit de conversation, analyse du raisonnement et des appels d'outils |
| `src/server.rs` | HTTP ; un seul thread moteur traite les requêtes dans l'ordre |
| `src/vision.rs` | ViT et préparation des images |
| `src/gguf.rs`, `src/tokenizer.rs` | formats de fichier, BPE |
| `src/tools.rs` | `bench` et `verify` |

## Modèle

40 couches, largeur 2048, 4 flux d'hyper-connexions (résidu de 8192), vocabulaire 248320.

- Couches `il % 4 == 3` : attention QSA (16 têtes, 2 têtes KV, 512 blocs de 4 cellules choisis par un index). Les autres : gated delta net, un état récurrent de 32×128×128.
- MoE : 256 experts, 8 par token, 1 769 472 octets par expert, plus un expert partagé.
- Couche 1 : table n-gram de 11,5 Go lue sur disque (72 octets par ligne).
- MTP : une couche en plus (fichier `mtp-*`) qui propose les tokens suivants.

## Conception

- **VRAM** : poids hors experts à demeure ; le reste est une arène de cases de la taille d'un expert. Elle sert de cache d'experts. Les prompts empruntent des cases par le bas, le KV par le haut (1024 cellules = 7 cases) : un contexte long réduit donc le cache.
- **Cache d'experts** : les mêmes experts reviennent beaucoup d'un tour à l'autre, donc les scores s'oublient vite (moitié en 13 tours) et jusqu'à `--swap` experts sont échangés par tour. Les envois se font en arrière-plan : un expert ne compte comme présent qu'une fois arrivé (`land`), et `settle` attend tout avant de réaffecter des cases. Les petits transferts passent par le noyau `pull`, pour ne pas attendre derrière ces envois.
- **Tête de brouillon** : limitée aux 98 304 premiers tokens et aux tokens spéciaux (99,6 % des sorties mesurées). Les autres ne sont jamais proposés, mais le modèle complet peut toujours les produire.
- **Fin de réponse** : `finish` met la couche de brouillon à jour. Sans lui, sa dernière cellule de KV reste non écrite et les brouillons du reste de la conversation ne valent plus rien. `verify` remplit les nouveaux blocs de KV de NaN pour détecter ce genre d'oubli.
- **Experts absents du cache** : calculés par le CPU, ou envoyés au GPU si assez de tokens les utilisent (gros lots ; le partage s'ajuste tout seul, `cpu_cost`).
- **Petits lots (≤ 8 tokens)** : noyaux maison sur poids quantifiés. **Grands lots** : conversion en f16 et cuBLAS.
- **Accès aux poids** : chaque pas d'un warp doit lire une suite contiguë de 128 poids. Un bloc par lane était 3,5 fois plus lent. Peu de blocs avec de longues boucles attendent la mémoire au lieu de calculer : découper plutôt les lignes (`wide_*`).
- **Retour arrière** : l'état récurrent ne se tronque pas. Un petit lot n'est validé que par `commit(n)` ; plus loin, on repart d'un checkpoint (fin du prompt système, fin du prompt).
- **Spéculation** : acceptation probabiliste, donc la distribution de sortie reste celle du modèle.
- **Réutilisation** : `chat::Memory` garde les tokens générés, pour qu'une conversation renvoyée par le client retombe sur le même préfixe.

## Précision

`verify` compare les log-probabilités à llama.cpp en suivant ses réponses. Seuil : 0,6 d'erreur moyenne. Il est large car llama.cpp s'écarte de lui-même de 0,18 à 0,37 sur ces textes quand on change ses réglages. Valeurs habituelles : 0,15 à 0,45 sur les textes, 0,48 à 0,61 sur l'image selon le passage (d'où la moyenne de trois). Une hausse nette après un changement est un bug, même sous le seuil.

`tests/gold` : `long.txt` et des extraits dans les JSON viennent du dépôt llama.cpp (MIT), tout comme `img.jpeg`, une photo de journal à ne pas redistribuer sans vérifier ses droits.

## Mesures (`tools/bench.py`, température 0)

| | llama.cpp (`serve-qwen4.sh`) | ruxi |
|---|---|---|
| code, 400 tokens | 67,8 tok/s | 126 tok/s |
| français, 400 tokens | 73,0 tok/s | 114 tok/s |
| réponse après 12 649 tokens | 75,4 tok/s | 110 tok/s |
| lecture du prompt | 712 tok/s | 1504 tok/s |

Médiane de trois passes pour ruxi, une passe pour llama.cpp. L'écart entre deux passes atteint 5 à 10 %, car le texte généré change.

Limites actuelles : bande passante de la VRAM pour les poids hors experts, bande passante de la RAM (~55 Go/s) pour les experts calculés par le CPU, et les 100 W du GPU.

## Conventions

- Code et commentaires en anglais, documentation en français. Commentaires : le pourquoi, pas le quoi.
- Peu de dépendances ; pas de généralisation à d'autres modèles ou machines.
- Avant un commit : `cargo test --release`, puis `verify` si le calcul a changé, `bench` si la vitesse peut avoir changé.
- Le serveur n'ouvre jamais d'URL pour un client : les images arrivent en `data:`. Écouter ailleurs que sur 127.0.0.1 expose un service sans authentification.
