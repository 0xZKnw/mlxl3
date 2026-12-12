# Trellis · préfill P1 de Qwen4-35B-A3B sur M5

**FITQ tient 123,43 tok/s sur les six prompts successifs** (minimum 114,89). EXLR8 atteint 100,93 tok/s cumulés contre 51,84 avec P0, avec 4/6 requêtes à au moins 100 tok/s. Sur les quatre mesures EXLR8 avec réouverture, une seule dépasse 100 tok/s. Le seuil ne tient donc pas dans toutes les conditions. La dispersion empêche de conclure à une supériorité systématique de la boucle fixe sur le premier prototype.

Les deux bras comparent le même checkpoint avec le même exécutable. A conserve les kernels de [P0](../trellis-q4-prefill-p0-20261211/README.md), B active P1. Les mesures datent du 12 décembre 2026 sur un M5 à 10 cœurs GPU et 24 Gio de mémoire unifiée, macOS 27.3, MLX 0.32.2, Rust 1.100.0. Les répertoires EXLR8 K2 small et FITQ 3.20 A8 contiennent uniquement les profils texte testés.

Les observations EXLR8 principales concernent cli3, dont la qualification à 128 tokens donne [66,77 → 100,16 tok/s](exlr8-check3.json). Les observations FITQ concernent cli2. Seul le shader EXLR8 change dans cli3. La répétition du débit FITQ sur cli3 a été annulée avant lancement pour écourter la campagne. Les vérifications numériques des deux modèles ont été reprises sur les binaires de test finaux. Les relevés du bridge de référence et de la série prolongée indiquent la batterie, sans alerte thermique enregistrée. Le swap était actif.

## Six requêtes consécutives par bras

| Format | Préfill cumulé A → B (tok/s) | Plage B (tok/s) | B ≥ 100 | Premier token A → B (s) |
|---|---:|---:|---:|---:|
| [EXLR8 K2](exlr8-steady3.json) | 51,84 → 100,93 | 96,98 à 104,16 | 4/6 | 10,169 → 5,044 |
| [FITQ A8](fitq-steady.json) | 89,82 → 123,43 | 114,89 à 129,37 | 6/6 | 5,719 → 4,102 |

Chacun des deux bras charge le modèle une fois, traite une chauffe de 512 tokens, répond à une question de contrôle de 96 tokens, puis lit six prompts distincts de 512 tokens. Le débit cumulé est 3 072 divisé par la somme des six temps de préfill. Les prompts repartent du contexte vide. Ce protocole ne mesure ni une conversation croissante ni un prompt unique de 3 072 tokens.

## Quatre paires indépendantes à 512 tokens

| Format | Médianes A → B (tok/s) | Plage B (tok/s) | Écart apparié médian | Premier token A → B (s) | B ≥ 100 |
|---|---:|---:|---:|---:|---:|
| [EXLR8 K2](exlr8-time3.json) | 56,82 → 86,96 | 74,69 à 117,37 | +54,18 % | 9,013 → 5,984 | 1/4 |
| [FITQ A8](fitq-time.json) | 94,71 → 132,01 | 131,55 à 132,39 | +39,14 % | 5,409 → 3,881 | 4/4 |

Quatre paires AB, BA, BA, AB avec réouverture, chauffe et contrôle à chaque passage. Chaque écart est calculé par paire avant de prendre la médiane. Le débit des témoins P0 varie entre les paires. Les mesures P1 sont supérieures à leur témoin dans les quatre paires de chaque format. Les pourcentages décrivent les écarts observés sur ce Mac et ne suffisent pas à établir un facteur stable.

- Les deux protocoles comptent uniquement les tokens d’entrée réellement évalués, sans spéculation ni réutilisation de préfixe. Les températures d’échantillonnage sont nulles. Chaque requête cible génère quatre tokens. Le TTFT est le temps médian jusqu’au premier token hors ouverture. Aucune conclusion sur la génération longue n’est déduite des trois pas de décodage.
- Les contrôles préliminaires à 128 tokens sur une paire donnent [60,50 → 92,81 tok/s pour EXLR8](exlr8-check.json) et [135,60 → 169,49 tok/s pour FITQ](fitq-check.json). Les quatre comparaisons du tableau principal excluent ces observations et les chauffes.
- Les deux builds totalisent 138 requêtes et 69 comparaisons, chauffes et contrôles inclus, sans divergence sur les empreintes des prompts, les identifiants générés, le texte et les motifs d’arrêt. Les [commandes et critères](reproduction.md) et les [empreintes des fichiers](checks.json) permettent de retrouver les conditions testées.

### Mémoire et calcul utile sur les quatre paires

| Format | Ouverture (s) | Pic MLX (Go) | Empreinte processus (Go) | Pic vie processus (Go) | TFLOP/s équiv. A → B | Maximum B |
|---|---:|---:|---:|---:|---:|---:|
| EXLR8 | 3,708 → 3,853 | 11,560 → 11,588 | 11,772 → 11,794 | 12,662 → 12,683 | 0,319 → 0,489 | 0,659 |
| FITQ | 21,487 → 21,238 | 15,775 → 15,705 | 15,141 → 14,846 | 17,875 → 17,744 | 0,532 → 0,742 | 0,744 |

Les valeurs sont les médianes de chaque bras, en Go décimaux. Le pic d’allocation de MLX, l’empreinte au moment de la réponse et le pic du processus sur sa durée de vie sont trois mesures distinctes. Les variations d’empreinte sont sensibles à la pagination. Les TFLOP/s équivalents utilisent les [5 617 909 760 opérations de projection par token](../trellis-q4-packed-20261211/reproduction.md#périmètre-du-calcul-utile). Aucun compteur matériel n’est déduit de ces valeurs.

## Relevés par requête

L’alimentation est relevée avant et après chaque processus. B indique la batterie, S le secteur. Chaque paire présente ces quatre relevés dans leur ordre chronologique. Les six lignes d’une série prolongée partagent les mêmes deux processus AB.

### EXLR8, paires indépendantes

| Paire | Ordre | Alimentation | A (tok/s) | B (tok/s) | Écart | TTFT A (s) | TTFT B (s) |
|---:|:---:|:---:|---:|---:|---:|---:|---:|
| 1 | AB | BBBB | 62,56 | 117,37 | 87,61 % | 8,185 | 4,364 |
| 2 | BA | BBBB | 55,38 | 74,69 | 34,86 % | 9,247 | 6,857 |
| 3 | BA | BBBB | 56,41 | 97,86 | 73,49 % | 9,079 | 5,233 |
| 4 | AB | BBBB | 57,23 | 76,05 | 32,89 % | 8,948 | 6,734 |

### FITQ, paires indépendantes

| Paire | Ordre | Alimentation | A (tok/s) | B (tok/s) | Écart | TTFT A (s) | TTFT B (s) |
|---:|:---:|:---:|---:|---:|---:|---:|---:|
| 1 | AB | BBBB | 102,34 | 132,04 | 29,02 % | 5,005 | 3,879 |
| 2 | BA | BBBB | 95,84 | 131,55 | 37,25 % | 5,344 | 3,894 |
| 3 | BA | BBBB | 93,58 | 131,97 | 41,02 % | 5,473 | 3,882 |
| 4 | AB | BBBB | 78,74 | 132,39 | 68,13 % | 6,505 | 3,870 |

### EXLR8, même processus par bras

| Prompt | Ordre | Alimentation | A (tok/s) | B (tok/s) | Écart | TTFT A (s) | TTFT B (s) |
|---:|:---:|:---:|---:|---:|---:|---:|---:|
| 1 | AB | BBBB | 50,09 | 104,16 | 107,95 % | 10,224 | 4,918 |
| 2 | AB | BBBB | 50,63 | 102,04 | 101,53 % | 10,114 | 5,021 |
| 3 | AB | BBBB | 48,08 | 102,54 | 113,28 % | 10,652 | 4,995 |
| 4 | AB | BBBB | 49,82 | 99,11 | 98,93 % | 10,279 | 5,171 |
| 5 | AB | BBBB | 56,02 | 101,09 | 80,46 % | 9,142 | 5,066 |
| 6 | AB | BBBB | 57,76 | 96,98 | 67,90 % | 8,867 | 5,282 |

### FITQ, même processus par bras

| Prompt | Ordre | Alimentation | A (tok/s) | B (tok/s) | Écart | TTFT A (s) | TTFT B (s) |
|---:|:---:|:---:|---:|---:|---:|---:|---:|
| 1 | AB | BBBB | 86,89 | 119,16 | 37,13 % | 5,895 | 4,299 |
| 2 | AB | BBBB | 88,96 | 128,71 | 44,68 % | 5,757 | 3,980 |
| 3 | AB | BBBB | 91,30 | 114,89 | 25,83 % | 5,610 | 4,458 |
| 4 | AB | BBBB | 92,93 | 129,37 | 39,22 % | 5,512 | 3,959 |
| 5 | AB | BBBB | 89,96 | 121,73 | 35,32 % | 5,693 | 4,207 |
| 6 | AB | BBBB | 89,14 | 128,17 | 43,79 % | 5,745 | 3,997 |

## Ce qui change après P0

### Projections denses des deux formats

Un groupe SIMD conserve la tuile 8 × 4 de P0. Les activations passent de [M, K] à [M/8, K, 8] par une vue transposée que MLX rend contiguë à l’entrée du kernel. Deux lectures vectorielles donnent les huit activations du même indice K. Chaque lane parcourt toujours K par pas de 32, avec les FMA et la réduction en FP32.

Pour le Q8 d’EXLR8 et le plain8 de FITQ, les poids gardent leur disposition. Pour les matrices FITQ compactes, un kernel décode chaque quad une fois par projection dans un tampon U8 [N/4, K, 4], puis les tuiles le partagent. À 512 lignes, P0 répétait le décodage pour chacun des 64 groupes de huit lignes. Chaque code garde son centre, son unité, les échelles et les rotations d’origine. La représentation développée n’est jamais enregistrée dans le checkpoint.

La voie vectorisée exige une grille complète, 32 à 2 048 lignes multiples de huit, K multiple de 128, N multiple de 16 et au moins 512 sorties. La garde limite le produit K × N à 16 777 216 et M × K à 8 388 608. Les activations Q8 en BF16 restent sur P0. Les bords non alignés, les projections étroites et les lots plus petits conservent les kernels précédents.

### Experts EXLR8 K2

Les 128 threads d’un groupe décodent un panneau de 128 entrées × 4 colonnes physiques. Les valeurs du dictionnaire E4M3 sont représentables exactement en FP16. Le kernel les partage entre quatre groupes SIMD en mémoire de groupe. Chaque groupe SIMD traite jusqu’à quatre des seize routes du même expert, avec 32 accumulateurs FP32 par lane pour gate/up contre 64 auparavant. Les quadruplets réunissent les colonnes o, o+8, o+1 et o+9 dans la même tuile. Les barrières sont collectives, y compris pour les groupes partiels.

La somme des quatre octets de MUL1 appartient à l’intervalle [0, 1 020]. Une table de 1 021 entrées générée au démarrage du chemin K2 applique les deux arrondis du format. Les 65 536 états ont été comparés sur Metal au dictionnaire indépendant. Le contrôle `TRELLIS_Q4_P1=0` permet de retrouver P0 pour tout le modèle. Le routage GPU de P0 et les experts INT8 de FITQ restent inchangés.

## Mesures qui ont orienté les choix

Un profilage synchronisé de chaque étage a été effectué sur un prompt synthétique de 512 tokens au contexte 0, sur secteur, avec une chauffe puis un relevé. Ces essais excluent la tête de vocabulaire, n’utilisent pas le texte du bridge et modifient l’ordonnancement. Le temps MoE englobe le routeur et l’expert partagé. Il ne permet pas d’attribuer un gain individuel aux experts routés.

| Binaire de test | MoE | GDN | Lectures des hyperconnexions | Attention QSA | Total synchronisé |
|---|---:|---:|---:|---:|---:|
| EXLR8 P0 | 4 360,2 ms | 1 358,7 ms | 642,6 ms | 382,8 ms | 6 817,4 ms |
| EXLR8 prototype E3a et D2 | 1 970,2 ms | 848,3 ms | 483,4 ms | 257,2 ms | 3 622,2 ms |
| FITQ P0 | 682,4 ms | 1 368,3 ms | 548,4 ms | 345,1 ms | 3 016,9 ms |

Le profil a conduit à conserver les experts MPP de FITQ. Doubler leur tampon partagé aurait augmenté la mémoire de groupe de 5 à 10 Kio, sur un poste moins lourd que GDN. Cette piste F3 reste non mesurée.

### Microbenchmarks de projections

[Résultats détaillés](micro.json) pour des entrées synthétiques seed 413 à 512 lignes sur secteur. Chaque combinaison passe un contrôle de forme, de finitude et d’identité des bits sur la totalité des sorties face au kernel de P0. Après une chauffe, six séries alternées de trois appels synchronisés incluent les copies et le dépaquetage. Les paramètres b et c indiquent les lignes et colonnes par tuile, x et w la transposition des activations et le groupement des poids par quatre. Les mesures en millisecondes ci-dessous sont des médianes de ces microbenchmarks.

| Géométrie [N, K] | P0 | Meilleur candidat retenu pour cette forme |
|---|---:|---:|
| Q8 [8192, 2048] | 20,794 | 12,597 |
| Q8 [2048, 4096] | 10,119 | 5,958 |
| FITQ T4 [8192, 2048] | 18,470 | 10,392 |
| FITQ T5 [8192, 2048] | 22,515 | 10,742 |
| FITQ T6 [2048, 4096] | 9,087 | 5,285 |
| FITQ plain8 [8192, 256] | 2,487 | 1,717 |

La projection inverse plain8 [256, 8192] passe de 1,811 à 1,855 ms avec les activations intercalées sur huit lignes. Le faible nombre de colonnes ne rembourse pas la copie, cette forme conserve P0. Les variantes 8 × 8 ont davantage d’accumulateurs et ne justifient pas de remplacer les tuiles 8 × 4. Aucun des gains par projection n’est ajouté aux résultats du bridge.

## Correction et limites

- Les trois prompts de 37, 600 et 2 600 tokens sont vérifiés sur les deux checkpoints à 24 étapes gloutonnes. Les six empreintes de 64 bits des logits et de l’état final et les 144 IDs correspondent à P0. Chaque empreinte inclut 11 919 360 octets de logits et 101 tableaux d’état. La comparaison séparée entre traitement série et traitement par lots conserve le premier choix et les divergences KL de P0 (0,00187 en EXLR8, 0,0165 en FITQ).
- Six tests Metal EXLR8, cinq FITQ et quatre tests de modèle réussissent séparément. En couche 0, les 67 584 valeurs FITQ concordent avec l’oracle C99 et NumPy. Le contrôle indépendant EXLR8 contre FP64 conserve l’erreur absolue maximale de 1,58 × 10⁻⁷ et les 12 différences d’arrondi final sur 4 096 valeurs de P0.
- Rust CPU, 711 réussis, 13 ignorés et sept échecs de permissions sur sysctl et les serveurs locaux. Les sept réussissent à la reprise hors bac à sable, soit 718 réussis distincts. En release `mlx,chat`, 890 tests bibliothèque et 115 tests binaires réussissent, 501 et 21 sont ignorés. Les sélections physiques précédentes sont comptées séparément.
- Formatage, Clippy strict, Ruff ciblé et inventaire MLX de 334 fichiers conformes. 27 tests Python et 24 sous-tests passent, 94 contrôles du pilote Kani réservés à Linux sont ignorés localement. Un test du pilote simule une divergence sur la dernière requête. CrossHair contrôle la sélection des deux bras pour les trois références.
- Kani ciblé, 172 obligations réussies et quatre couvertures. CBMC, 76 obligations et six couvertures pour les deux dispositions K2, 511 obligations et 21 couvertures pour le placement des octets FITQ. Trois mutations temporaires détectées. Voir les [domaines et exclusions](reproduction.md#vérification-bornée). La suite Kani intégrale n’a pas été exécutée localement.
- Ces contrôles ne permettent pas de conclure à l’identité de toutes les générations possibles. Perplexité sur corpus, autres Mac et vitesse de génération prolongée restent non mesurés. L’application installée et les poids locaux restent inchangés.

### Dernier essai EXLR8 sur les groupes partiels

La première version du panneau K2 calculait une contribution seulement si sa route existait. Dans le test de stabilité, cette version a traité [88,64 tok/s cumulés](exlr8-steady.json) et obtenu une [médiane de 94,19 tok/s sur les quatre paires](exlr8-time.json). Les quatre comparaisons favorisent ce prototype, avec une variation importante du témoin.

Le [test isolé des panneaux](exlr8-panels.json) compare douze variantes par projection à la première version `p0f0d0h0`. La lettre p indique la copie préalable des activations dans l’ordre trié, f la boucle fixe, d le double tampon des poids et h le passage de quatre à deux groupes SIMD. Le générateur utilise 4 096 routes sur 256 experts, dont un expert surreprésenté et des identifiants invalides, seed 2160. Chaque famille est comparée bit à bit à sa référence FP32 sur la totalité des sorties avant six répétitions en ordre alterné de deux appels, copie incluse.

| Variante | Gate/up (ms) | Down (ms) |
|---|---:|---:|
| `p0f0d0h0` | 43,24 | 27,51 |
| `p0f0d0h1` | 53,89 | 35,32 |
| `p0f0d1h0` | 42,46 | 27,78 |
| `p0f0d1h1` | 54,46 | 35,95 |
| `p0f1d0h0` | 29,35 | 17,76 |
| `p0f1d0h1` | 37,00 | 21,04 |
| `p0f1d1h0` | 33,17 | 17,74 |
| `p0f1d1h1` | 43,23 | 21,05 |
| `p1f0d0h0` | 55,25 | 21,97 |
| `p1f0d1h0` | 58,64 | 22,19 |
| `p1f1d0h0` | 37,74 | 16,41 |
| `p1f1d1h0` | 38,06 | 16,25 |

La variante `p0f1d0h0` conserve quatre calculs par groupe SIMD. Pour les routes absentes, la ligne d’activation zéro est lisible sur ces grilles non vides et son résultat est écarté. Seules les routes valides lisent leur position dans la permutation et écrivent des résultats. Les barrières demeurent collectives. Le panneau ne demande aucune copie supplémentaire des activations. La copie en ordre trié pourrait aider down pris isolément, mais elle augmente le coût de gate/up, nécessite un dispatch supplémentaire et agrandit la mémoire temporaire. Le double tampon et les deux groupes SIMD n’ont pas apporté de gain cohérent sur les deux projections.
