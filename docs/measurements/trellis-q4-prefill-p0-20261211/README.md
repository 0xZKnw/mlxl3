# Trellis sur M5 · préfill de Qwen4-35B-A3B en EXLR8 et FITQ

Les nouvelles projections réutilisent les poids sur davantage de tokens. Le routage GPU partage les poids entre les tokens qui sollicitent le même expert. Les six contrôles différentiels sur les logits et l’état correspondent à ceux de la [version de départ #292](https://github.com/0xZKnw/mlxl3/pull/292).

## Mesures du bridge à 512 tokens

M5 à 10 cœurs GPU et 24 Gio de mémoire unifiée, macOS 27.3 (26C60), MLX 0.32.2, Rust 1.100.0. Mesures du 11 au 12 décembre 2026. **A** active les optimisations de #292. **B** y ajoute les tuiles P0. Les deux utilisent le même exécutable release et le même checkpoint à l’intérieur de chaque paire.

| Profil texte et série | Préfill A → B (tok/s) | Plage B (tok/s) | Gain apparié médian | Premier token A → B (s) | B ≥ 100 tok/s |
|---|---:|---:|---:|---:|---:|
| [EXLR8 K2 small](exlr8.json) · batterie | 20,02 → 57,06 | 56,89 à 57,44 | +185,59 % | 25,582 → 8,974 | 0/4 |
| [FITQ 3.20 A8](fitq.json) · contrôle | 23,12 → 81,57 | 75,41 à 83,68 | +259,70 % | 22,149 → 6,280 | 0/4 |
| [FITQ 3.20 A8](fitq-mixte.json) · mixte, indicative | 22,73 → 85,50 | 77,40 à 102,33 | +278,76 % | 22,527 → 6,007 | 1/4 |

**Les 100 tok/s ne sont pas soutenus à 512 tokens.** En EXLR8 sur batterie, les quatre résultats B se tiennent à 0,55 tok/s près. En FITQ, un passage à 102,33 tok/s a précédé le branchement du Mac. Le contrôle ultérieur sur secteur donne 81,57 tok/s en médiane. Le témoin de la quatrième paire ralentit à 18,28 tok/s, avec une baisse visible dès le contrôle de 96 tokens. Cette paire reste incluse. Le plus faible débit B sur secteur (75,41) dépasse le plus élevé en A (23,47). La dispersion empêche de donner un facteur d’accélération FITQ stable.

Les relevés d’alimentation indiquent 16/16 sur batterie pour EXLR8 (66 → 63 %), puis 5 sur batterie et 11 sur secteur pour la série FITQ mixte (63 → 67 %), et enfin 16/16 sur secteur pour le contrôle FITQ (67 → 76 %). Aucune alerte thermique n’a été enregistrée par `pmset`. Les compteurs de pagination varient. Ces observations ne suffisent pas à attribuer les variations à une cause précise.

Le temps jusqu’au premier token (TTFT) exclut l’ouverture du modèle. Chaque valeur A ou B est la médiane de quatre requêtes chronométrées. Les gains sont les médianes de quatre variations B/A − 1, calculées sur les mesures non arrondies. Les deux formats ont des poids et des conditions d’alimentation différents. Seule la comparaison au sein de chaque ligne isole le changement de moteur.

- Une ouverture par passage, une chauffe de 512 tokens, un contrôle de 96 puis la requête cible de 512 tokens. Pour chaque série de huit passages, les 24 requêtes donnent 12 comparaisons conformes du prompt, des identifiants générés, du texte et du motif d’arrêt.
- Quatre tokens générés en mode glouton sur la requête cible, sans spéculation, zéro token de préfixe réutilisé. Un seul modèle chargé à la fois, sans compilation ni preuve concomitante. Aucune conclusion de vitesse de décodage sur trois étapes.
- La qualification préalable à 128 tokens donne [26,86 → 68,97 tok/s en EXLR8](exlr8-128.json) et [39,54 → 113,23 tok/s en FITQ](fitq-128.json). Chaque observation repose sur une seule paire. Elles sont exclues des médianes à 512 tokens.
- [Modèles, versions, paramètres et commandes](reproduction.md). L’option `TRELLIS_Q4_P0=0` restaure le chemin utilisé en A.

### Mémoire et calcul utile

| Série | Ouverture (s) | Pic MLX (Go) | Empreinte processus (Go) | Pic vie processus (Go) | TFLOP/s équiv. A → B | Maximum B |
|---|---:|---:|---:|---:|---:|---:|
| EXLR8 | 3,524 → 3,526 | 11,560 → 11,560 | 11,744 → 11,723 | 12,658 → 12,659 | 0,112 → 0,321 | 0,323 |
| FITQ contrôle | 22,549 → 22,363 | 15,775 → 15,775 | 15,036 → 14,833 | 18,045 → 18,095 | 0,130 → 0,458 | 0,470 |
| FITQ mixte | 22,635 → 21,830 | 15,775 → 15,775 | 15,144 → 14,819 | 18,598 → 18,231 | 0,128 → 0,480 | 0,575 |

Les grandeurs mémoire sont des médianes en Go décimaux. Le pic MLX mesure l’allocateur. L’empreinte du processus est relevée avec la réponse et son pic couvre la durée de vie du processus. Le swap était actif. Une baisse ponctuelle d’empreinte peut refléter la pagination. Les TFLOP/s équivalents multiplient le débit par 0,00561790976 à partir des [formes de projections](../trellis-q4-packed-20261211/reproduction.md#périmètre-du-calcul-utile). Ils excluent notamment le dépaquetage des poids et le tri. Le taux physique d’occupation du GPU reste inconnu.

## Détail des paires

Les quatre lettres d’alimentation indiquent, dans l’ordre chronologique, le relevé avant et après chaque passage. B signifie batterie et S signifie secteur. Les colonnes de vitesse et de TTFT restent en ordre référence puis candidat.

### EXLR8 K2

| Paire | Ordre | Alimentation | A (tok/s) | B (tok/s) | Écart | TTFT A (s) | TTFT B (s) |
|---:|:---:|:---:|---:|---:|---:|---:|---:|
| 1 | AB | BBBB | 19,92 | 56,89 | +185,61 % | 25,706 | 9,002 |
| 2 | BA | BBBB | 20,11 | 57,44 | +185,58 % | 25,458 | 8,916 |
| 3 | BA | BBBB | 20,18 | 57,06 | +182,77 % | 25,374 | 8,974 |
| 4 | AB | BBBB | 19,28 | 57,06 | +195,94 % | 26,557 | 8,975 |

### FITQ A8, série de contrôle

| Paire | Ordre | Alimentation | A (tok/s) | B (tok/s) | Écart | TTFT A (s) | TTFT B (s) |
|---:|:---:|:---:|---:|---:|---:|---:|---:|
| 1 | AB | SSSS | 23,02 | 82,63 | +258,87 % | 22,238 | 6,199 |
| 2 | BA | SSSS | 23,47 | 75,41 | +221,27 % | 21,815 | 6,793 |
| 3 | BA | SSSS | 23,21 | 83,68 | +260,54 % | 22,061 | 6,120 |
| 4 | AB | SSSS | 18,28 | 80,51 | +340,37 % | 28,009 | 6,362 |

### FITQ A8, première série avec changement d’alimentation

| Paire | Ordre | Alimentation | A (tok/s) | B (tok/s) | Écart | TTFT A (s) | TTFT B (s) |
|---:|:---:|:---:|---:|---:|---:|---:|---:|
| 1 | AB | BBBB | 26,35 | 102,33 | +288,36 % | 19,433 | 5,006 |
| 2 | BA | BSSS | 20,97 | 77,40 | +269,16 % | 24,422 | 6,618 |
| 3 | BA | SSSS | 22,54 | 80,98 | +259,23 % | 22,715 | 6,325 |
| 4 | AB | SSSS | 22,92 | 90,01 | +292,72 % | 22,340 | 5,690 |

## Ce qui change

- **Projections denses.** Sur les formes éligibles dès 16 lignes, un groupe SIMD traite une tuile de huit tokens et quatre sorties, sur Q8 g32 en EXLR8 et sur les matrices FITQ compactes ou plain8. Chaque lane suit les mêmes indices K dans le même ordre de FMA FP32 et de réduction qu’auparavant. Les restes sont masqués. Les autres formes gardent le calcul existant.
- **Routage des experts.** Dès 16 lignes en K2 et 32 lignes en FITQ, le tri existant reste sur GPU. Chaque segment d’expert produit des triplets (expert, première position triée, longueur ≤ 16), partagés entre les deux projections. Les groupes vides ont une longueur nulle. L’expert sentinelle 256 regroupe les identifiants invalides en fin de tri non signé. Les résultats retournent dans les emplacements du routage initial avant la réduction pondérée.
- **EXLR8 K2.** Pour deux sorties distantes de huit colonnes dans une tuile, les états sont séparés de huit bits. Une fenêtre circulaire de 24 bits fournit les deux états. Un groupe traite jusqu’à 16 routes par paire de sorties en gardant les échelles distinctes de gate et up. L’arrondi MUL1 vers E4M3 passe par les bits du FP16, avec traitement spécifique des sous-normaux. Les activations transformées et les accumulateurs restent en FP32.
- **FITQ A8.** Les experts à partir de 32 lignes sur M5 sous macOS 26.4 ou plus récent passent par Metal Performance Primitives. Les quatre groupes SIMD collaborent sur une tuile 16 × 64 à pas K = 64. Chaque octet de poids est décalé dans le domaine signé, puis le cumul INT32 est corrigé de 128 × somme des activations. L’épilogue d’origine reçoit le même produit entier. Le centre fractionnaire, la seule échelle par ligne, les rotations et les arrondis BF16 sont conservés. Les anciens systèmes gardent le kernel groupé. [Disponibilité des tenseurs entiers chez Apple](https://developer.apple.com/videos/play/tech-talks/111432/).

Les petits lots, dont la génération à une ligne, gardent leurs chemins de calcul. L’option `MLXL3_DISABLE_TENSOR_OPS` désactive la détection M5 du dépôt. Le changement ne modifie aucun fichier de poids.

### Choix de précision

L’essai Q8 natif MLX a été écarté avant chronométrage. La comparaison appelle directement `quantized_matmul` à 8 bits par groupes de 32, après conversion des octets signés par XOR 128 et ajout du biais −128 × échelle. Le test isole la projection 2 048 → 8 192, contrôle la forme et la finitude, puis compare les résultats à la voie scalaire. Le coût d’une conversion de poids pour ce prototype reste inconnu. Sur la vraie matrice QKV de la couche 0 et 64 lignes déterministes, 524 258 valeurs sur 524 288 diffèrent en FP32 avec un écart maximal de 0,000835419. En FP16, 224 047 diffèrent avec un écart maximal de 0,000976562. Ces écarts d’arrondi ne démontrent pas une dégradation perceptible de qualité. Ils suffisent à rejeter cette variante selon le critère d’identité retenu. La voie dense FITQ réutilise les coefficients, sans déplacer l’échelle de l’activation après la somme flottante.

### Pourquoi les deux familles de kernels

Le diagnostic initial de #292 isole chaque étage par une synchronisation sur un chunk de 512 tokens au contexte 0. Un passage de chauffe et une observation par format, M5 sur batterie. Le MoE inclut également le routeur et l’expert partagé. La tête de vocabulaire est exclue.

| Profil | MoE | GDN | Lectures des hyperconnexions | Total synchronisé |
|---|---:|---:|---:|---:|
| EXLR8 K2 | 10 379,4 ms | 4 559,6 ms | 1 764,3 ms | 18 093,1 ms |
| FITQ A8 | 4 192,1 ms | 5 210,9 ms | 1 767,5 ms | 12 567,4 ms |

Ces chiffres ont orienté le travail. Seul le bridge chronométré ci-dessus permet de quantifier le gain du changement complet. Les contributions individuelles des tuiles denses, du routage et des produits matriciels restent non mesurées.

## Contrôles de qualité

- Le contrôle différentiel couvre 37, 600 et 2 600 tokens, 24 étapes gloutonnes à chaque longueur, pour chaque checkpoint. Les six empreintes 64 bits des logits et de l’état correspondent à celles du binaire de test d’origine de #292, ainsi que les 144 IDs de génération. Chaque empreinte couvre 11 919 360 octets de logits et 101 tableaux d’état. Les empreintes sont vérifiées séparément pour chaque quantification.
- Le contrôle série contre lot, distinct du précédent, conserve le premier choix sur chaque profil. Pour le dernier token du test à 45 positions, KL de 0,00187 en K2 et de 0,0165 en FITQ, sous le seuil 0,05 du dépôt.
- Sur le GPU physique, six contrôles en K2 et cinq en FITQ réussissent. Les tests couvrent les 65 536 états du dictionnaire E4M3, les sept codes FITQ synthétiques, des segments partiels et invalides, les projections réelles et deux oracles indépendants. Au niveau de la couche 0, K2 présente une erreur absolue maximale de 1,58 × 10⁻⁷ avant arrondi face à FP64 et douze différences d’arrondi FP16 sur 4 096 valeurs face à cet oracle. L’ancienne et la nouvelle voie donnent le même résultat. Les 67 584 valeurs FITQ concordent avec l’oracle C99 et NumPy.
- L’identité constatée porte sur les cas testés. Aucun score de perplexité ou d’évaluation linguistique étendue n’a été mesuré. Les résultats concernent les profils texte locaux, sur cette machine. L’application installée reste inchangée.


### Tests et vérification bornée

| Contrôle | Résultat observé |
|---|---|
| Rust sans MLX | 717 réussis, 13 ignorés |
| Rust release `mlx,chat`, bibliothèque et binaire | 889 + 115 réussis, 501 + 21 ignorés |
| Sélection physique distincte, un seul modèle à la fois | 6 tests EXLR8, 5 FITQ, 2 tests de modèle par profil réussis |
| Pilote Python, inventaires et manifeste | 25 réussis, 20 sous-tests réussis. 94 tests du pilote Kani réservés à Linux ignorés localement |
| Formatage, Clippy strict et Ruff ciblé | Réussis. Inventaire MLX conforme sur 334 fichiers |
| Kani 0.68.0 | 172 obligations sur les deux harnais Rust ciblés et 7 points de couverture atteints |
| CBMC 6.11.0 | 86 obligations et 9 points de couverture sur les deux dispositions K2 et la restauration entière FITQ |
| Tests de sensibilité | Trois mutations détectées par CBMC, décalage d’un bit, mauvais adressage du panneau et facteur de restauration 127 |
| CrossHair | Contrôle du choix des bras sur les deux choix de comparaison et les deux bras uniquement |

Les [conditions et bornes](reproduction.md#vérification-des-limites) excluent les opérations flottantes Metal et la concurrence GPU. Les contrôles ciblés des nouveaux harnais ne couvrent pas la suite Kani intégrale. Voir le [journal des essais et incidents](../../../opti.md) sous TRELLIS-Q4-P0-M5-20261211 et les [empreintes des sources, exécutables et résultats](checks.json). Les originaux temporaires contiennent les chemins locaux. Les extraits JSON de ce dossier conservent les relevés individuels et le SHA-256 de chaque rapport original.

### Références de format

Le lecteur conserve la disposition décrite dans [EXLR8](https://github.com/kindlingai/exlr8/blob/4376bd61769ec81e21a630d91e00d673af5bb6ee/FORMAT.md#L137-L169). La référence des experts FITQ vient de la [section 9.3 de la spécification](https://github.com/Morrowmake/fitq/blob/e9345aa0eb32417684a2c4587391b930c97ac072/FORMAT.md#L988-L1031). Les comparaisons de qualité opposent, pour chaque checkpoint, la version de départ et la version candidate.
