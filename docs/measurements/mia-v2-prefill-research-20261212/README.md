# Trellis · où accélérer le prefill de Qwen4 35B A3B en EXL3 v2 sur M5

**Je commencerais par le seuil des 64 lignes pour les prompts courts et par la lecture des experts MUL1 K2 pour les gros prompts.** Sur ce Mac, le passage de 575 à 576 tokens réduit le temps de prefill dans les 16 comparaisons. Sur un groupe complet, les produits gate, up et down représentent environ deux tiers du temps instrumenté du MoE. Ce sont deux problèmes distincts.

Recherche du 12 décembre 2026. Le code de Trellis et l'application restent inchangés. Tous les chiffres ci-dessous décrivent le moteur de référence. Aucun gain d'une nouvelle implémentation n'a été mesuré.

## Délai réel sur le CLI

Le bridge reçoit un prompt neuf et génère quatre tokens en mode glouton pour vérifier la réponse. Seule la longueur **d'entrée** varie. Les colonnes indiquent les médianes de huit processus avec modèle chargé, sans préfixe réutilisé. Le temps avant le premier token provient de la télémétrie du moteur et exclut le démarrage du processus.

| Tokens d'entrée | Forme du prefill | Temps de prefill | Débit de prefill | Premier token | Série |
|---:|---|---:|---:|---:|---|
| 63 | 63 | 411,5 ms | 153,1 tok/s | 412,6 ms | R4 |
| 64 | 64 | 341,5 ms | 187,4 tok/s | 342,8 ms | R4 |
| 128 | 128 | 448,7 ms | 285,3 tok/s | 449,7 ms | R3 |
| 512 | 512 | 940,9 ms | 544,2 tok/s | 942,2 ms | R3 |
| 575 | 512 + 63 | 1 358,7 ms | 423,2 tok/s | 1 359,4 ms | R3 |
| 576 | 512 + 64 | 1 284,8 ms | 448,3 tok/s | 1 285,9 ms | R3 |
| 640 | 512 + 128 | 1 381,0 ms | 463,4 tok/s | 1 382,7 ms | R3 |
| 1 024 | 2 × 512 groupées pour le MoE | 1 698,6 ms | 602,8 tok/s | 1 700,7 ms | R3 |

- [R3 en ordre croissant](r3-t.json) donne un temps inférieur à 576 dans 8/8 processus. L'écart médian apparié vaut **65,3 ms**. Les durées individuelles de prefill à 575 vont de 1 276 à 1 384 ms.
- [R4 en ordre inverse](r4-t.json) donne encore 8/8, **68,8 ms** en faveur de 576. Les médianes de prefill sont de 1 293,0 ms à 576 et 1 355,7 ms à 575. Sans préfixe de 512, les huit comparaisons 64 puis 63 favorisent aussi 64, de **69,0 ms** en médiane. Le dernier passage est plus lent, avec un écart de 146,5 ms.
- L'écart médian est calculé dans chaque processus avant agrégation. Il peut différer de la soustraction des médianes du tableau. Les séries emploient du texte de même famille, ajusté à chaque longueur. L'ordre des deux longueurs principales est inversé et la chauffe change entre les séries. Il reste à séparer les effets de compilation, de forme et de contenu par un essai à longueur et entrées identiques. Ces données ne permettent pas de promettre 65 ms de gain à 575.

## Pourquoi la dernière tranche mérite un essai dédié

Le tronc traite des tranches de 512, groupe jusqu'à quatre tranches entières pour le MoE et exécute [la dernière tranche incomplète à part](../../../native/src/contracts.rs#L1782). Le même découpage existe dans [le bridge AR](../../../native/src/main.rs#L2769) et [le chemin MTP](../../../native/src/main.rs#L3737). Les mesures CLI portent ici sur AR. Les kernels de génération à une ou deux lignes n'expliquent pas directement cette frontière.

À 63 lignes, les experts de cette quantification passent par [les produits par route](../../../native/src/moe.rs#L1658). À 64, [le sélecteur](../../../native/src/moe.rs#L1591) les envoie vers les matrices segmentées TensorOps et peut intégrer l'addition de l'expert partagé. La répétition du phénomène sans préfixe rend ce seuil particulièrement intéressant. L'essai décisif consiste à conserver **exactement les mêmes tokens** et à faire varier uniquement la sélection de l'algorithme.

1. **Entre 32 et 63 lignes**, comparer le produit actuel au chemin segmenté sur 32, 40, 48, 56, 62 et 63. Contrôler 23/24, 31/32, 63/64/65 et 127/128, puis les mêmes restes après 512 et 2 048. Mesurer aussi la première requête après chargement et la répétition de la même forme à cache de prompt vide pour isoler la compilation. Le [test de causalité existant](../../../native/src/qwen4_moe/tests.rs#L312) avertit que les deux algorithmes peuvent arrondir différemment. Au premier écart de bits, garder le produit par route pour cette forme et y étudier une lecture K2 plus courte qui conserve ses partitions. N'ajouter aucun token de remplissage au prompt.
2. **Entre 64 et 511 lignes après une tranche complète**, joindre seulement les lignes du MoE à la dernière tranche entière quand le budget mémoire le permet. Qwen3.6 possède déjà [un découpage comparable](../../../native/src/contracts.rs#L1757). Le routeur et le multiplicateur partagé doivent conserver leurs largeurs initiales, comme dans [forward_slices](../../../native/src/qwen35.rs#L300). Les connexions HC, PLE, la récurrence GDN et l'attention restent dans l'ordre des tranches. Tester aussi le cas où l'ajout d'une queue dépasserait quatre tranches.
3. **Protéger les points de reprise.** Au début, désactiver la jonction si elle franchit une frontière de cache ou une sauvegarde de préfixe. [Le MTP traite actuellement les groupes entiers](../../../native/src/qwen4_moe/mtp.rs#L620) avec report d'une ligne. Accepter une queue demande de conserver les vraies longueurs du dernier état caché, le décalage d'un token du draft, les sauvegardes et la reprise. Un changement du seul calcul de la borne de fin serait insuffisant.

## Ce qui coûte du temps sur le M5

### Décomposition d'une tranche

Les [profils synchronisés](profiling.json) évaluent séparément les étapes du moteur. Ils indiquent où chercher. Chaque colonne de temps vient d'un seul passage après une chauffe, et la synchronisation perturbe les proportions. La seconde colonne de temps porte uniquement sur les 512 dernières entrées du contexte de 4 096.

| Étape du tronc | 512 premières entrées | Après 3 584 entrées |
|---|---:|---:|
| Experts et routage MoE | 468,6 ms · 49,8 % | 494,8 ms · 45,0 % |
| Couches récurrentes GDN | 190,5 ms | 200,7 ms |
| Lectures et écriture HC chronométrées | 173,5 ms | 199,6 ms |
| Attention QSA et sous-étapes | 66,6 ms | 148,4 ms |
| Embeddings par couche PLE | 41,3 ms | 54,1 ms |
| **Total** | **941,1 ms** | **1 099,2 ms** |

Les points de mesure se trouvent dans [Layer::mix](../../../native/src/qwen4_moe.rs#L1847). L'écriture après MoE ne dispose pas de son propre point, son coût peut apparaître dans l'étape suivante. À 4 096, l'attention SDPA prend 72,6 ms et la construction du masque 4,7 ms. Un meilleur tri du masque seul a peu de marge à cette longueur.

### Décomposition du MoE groupé

Le [test Rust](../../../native/src/qwen4_moe/tests.rs#L4863) exécute les 40 MoE à 2 048 lignes. Il utilise les flux de sortie du groupe pour construire l'entrée de chaque couche, ce qui diffère d'une trace exacte des entrées intermédiaires. Le test compare les octets des sorties des 40 couches avec et sans instrumentation. Les résultats concordent. Les durées centrales rapportées par le test sont 1 320,1 ms en un graphe, 1 296,1 ms avec évaluation par couche et 1 610,8 ms en évaluant chaque étape. Le test retient la valeur centrale supérieure sur six passages.

- Les deux produits gate et up prennent 687,6 ms, le produit down 368,2 ms. Le total de ces durées représente environ **65,5 % du temps MoE instrumenté**. Les profils de tranche et de groupe utilisent des tailles différentes, leurs pourcentages ne se multiplient pas pour estimer un gain global.
- Les projections de l'expert partagé et sa porte totalisent 200,3 ms. Préparation des entrées routées et de l'entrée down, respectivement 90,9 et 88,1 ms. Le plan de routage prend 37,5 ms, soit 2,3 %. Les valeurs centrales par étape ne s'additionnent pas exactement au total.
- Sur [40 plans réels](../../../native/src/qwen4_moe/tests.rs#L4684) entre les positions 8 192 et 10 240, le modèle affecte 655 360 lignes utiles aux experts et les tuiles en calculent 828 576, soit 26,4 % de travail supplémentaire en lignes. Les paliers 8/16/32 en simuleraient 703 848. Le décompte ne mesure ni les attentes du GPU ni la vitesse des tuiles. Le [cas MLX #3925](https://github.com/ml-explore/mlx/issues/3925) décrit un mécanisme voisin avec des blocs différents. Les chiffres MLX ne sont pas ceux de Trellis.

## Pistes pour les longues entrées

### 1. Réduire le coût de lecture des poids K2 dans le kernel des experts

Le [sélecteur de prefill](../../../native/src/moe.rs#L565) demande BM32, BN32, BK16. Le [shader partagé](../../../native/shaders/_expert_qmm_shared_tensor_kernel.metal#L67) prépare deux offsets et un décalage par position, puis reconstruit une fenêtre de 64 bits à chaque pas. La première variante à essayer est une lecture spécialisée pour MUL1 entier K2 avec deux demi-mots circulaires, une fenêtre de 32 bits et un descripteur compact. Conserver le décodage MUL1, la permutation, les deux accumulateurs, les arrondis et la séquence de produits. Le lecteur de la [PR #295](https://github.com/0xZKnw/mlxl3/pull/295) concerne les très petites matrices de génération. Le kernel de prefill a un autre ordre de lecture.

[Apple décrit la déquantification dans un tenseur coopératif](https://developer.apple.com/videos/play/wwdc2026/330/). Trellis le fait déjà. La question à trancher est le coût de préparation du fragment et sa pression sur les registres. Vérifier les 256 positions de la tuile, les bases binaires, le bouclage, les 65 536 états et un index volontairement erroné. Mesurer les trois projections sur les mêmes routes à 64, 128, 512 et 2 048 lignes.

Une seconde variante indépendante consisterait à utiliser le [stockage par expert](../../../native/src/moe.rs#L1302) que le [lecteur](../../../native/shaders/_expert_qmm_shared_tensor_kernel.metal#L24) sait déjà adresser, aujourd'hui réservé au MCG au chargement. Pour une tuile 16 × 16 K2 de 64 octets, le pas entre deux tranches BK d'un même groupe passe de 1 Mio à 2 Kio sur gate/up et de 2 Mio à 8 Kio sur down. La quantité de poids reste identique. Le bénéfice de localité dépend du cache et de l'ordre des groupes. L'essai K1b à une ou deux lignes n'avait pas justifié ce rangement. Mesurer une seule disposition résidente à la fois et vérifier AR et MTP1 avant tout changement permanent.

### 2. Réduire les attentes entre tranches avec une limite de mémoire

Dans [Layer::forward_group](../../../native/src/qwen4_moe.rs#L1802), chaque groupe de quatre tranches provoque jusqu'à 160 appels explicites à `eval_many` sur 40 couches. L'ancien graphe évaluant toutes les tranches à la fin augmentait le pic MLX d'environ 0,9 Go à 16k sur un autre checkpoint. Essayer un seul calcul d'avance avec les [primitives asynchrones existantes](../../../native/src/array.rs#L1455), puis une attente explicite avant d'élargir la fenêtre ou de réutiliser les états. Maintenir l'ordre des écritures de cache. La [documentation MLX](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html) explique le coût fixe d'évaluation et celui des graphes trop grands. Le bénéfice dépend du chevauchement réellement obtenu. Relever les temps d'attente, le pic processus, les allocations MLX et le swap à 2k, 8k et 16k.

### 3. Éliminer une relecture HC et regrouper les projections GDN

- **Connexions HC.** L'essai R2 trouve 902,7 ms pour quatre fois 512 lignes et 692,3 ms pour 2 048, avec 80 paires de sorties identiques. Il [concatène les sorties du bras par tranches](../../../native/src/qwen4_moe/tests.rs#L4802) dans le chronomètre alors que l'entrée du bras groupé est déjà jointe. Le swap système a aussi augmenté de 2 609 à 3 524 Mio. L'écart de 23,3 % sur ce banc ne suffit donc pas à réhabiliter HC-GROUP. Essayer d'abord une fusion locale de [l'écriture résiduelle de l'attention et de la norme qui suit](../../../native/src/qwen4_moe.rs#L1869). Produire le résidu et sa version normalisée en gardant les arrondis et la réduction d'origine. Une relecture logique de 512 × 4 × 2 048 × 4 octets sur 40 couches représente 640 Mio. Le trafic physique réellement évité reste inconnu.
- **Récurrence GDN.** [Deux projections sont encore lancées séparément](../../../native/src/linear.rs#L2671) à 512 lignes. Avec les 30 couples QKV et Z MUL1 K5, tester une grille commune de 8 192 + 4 096 colonnes en gardant chaque transformation d'entrée et chaque échelle. Le [précédent LFM3](../../../native/shaders/lfm3_grouped_qmm.metal#L1) donne le principe de sélection par groupe. Conserver le kernel partagé de Qwen4. Pour 9 à 511 lignes, commencer par quelques longueurs cibles pour étendre la [préparation fusionnée](../../../native/src/qwen35.rs#L3894) sans compiler une variante par taille. Vérifier que les deux bras prennent effectivement des chemins différents et contrôler convolution, récurrence et reprise.

## Cas spécifiques et fausses pistes

- **Indexeur QSA.** L'[état de l'index](../../../native/src/qwen4_moe.rs#L1302) n'a besoin que des 128 dernières colonnes de la projection de 640 pour alimenter les clés. Quand le nombre de blocs complets visibles ne dépasse pas 512, [l'attention](../../../native/src/qwen4_moe.rs#L1372) ignore les 512 colonnes de requêtes. Le critère porte sur la fin de la tranche, soit au plus 2 051 tokens pour un rapport de quatre. Le [remplissage historique du cache MTP](../../../native/src/qwen4_moe.rs#L1491) ignore aussi ces requêtes. Tester les huit dernières tuiles N avec transformation de sortie et partitions inchangées. Économie théorique de 80 % des produits de cette seule projection. Comparer les clés, la queue d'index, les états et les logits au passage 2 048–2 052, puis après reprise.
- **Long contexte.** Sur 40 passes de 512 lignes à partir de 8 192, l'union des blocs sélectionnés par les lignes d'une tranche garde 97,7 % des blocs visibles en médiane, entre 92,3 et 99,7 %. Compacter par union laisse presque tout le travail. La sélection par ligne modifie potentiellement l'ordre des sommes. Pour garder la SDPA actuelle, envisager à 16k et 32k une sélection du seuil top-512 à la place du [tri complet](../../../native/src/qwen4_moe.rs#L1659) uniquement si le tri y pèse lourd. Conserver l'appartenance exacte, le départage des égalités, la causalité et les blocs partiels. Le tri du masque n'est pas la priorité observée à 4k.
- **Fusion gate/up.** [BaseRT](https://arxiv.org/html/2607.19438v1) décrit une fusion des projections expertes et de SiLU sur M5. Dans Trellis, [la transformation avant down](../../../native/src/moe.rs#L704) exige aussi des rotations par 128, des échelles et des arrondis intermédiaires. Appliquer SiLU directement aux accumulateurs changerait le calcul.
- **Historique.** Les produits par paliers, quatre accumulateurs sur 128 lignes et le regroupement HC ont été écartés sur le précédent MCG. La planification parallèle MUL1 du 4 décembre n'avait apporté aucun gain à 512. La version actuelle borne en outre ce sélecteur parallèle à 64–256 lignes. Le [journal](../../../opti.md) conserve ces résultats et les essais de génération K1 et M6. La [recherche du 6 décembre](../../qwen4-prefill-projets-2026-12-06.md) et les [mesures IO-MASK](../../../benchmarks/results/qwen4-prefill-io-mask-m5-20261210.json) concernent d'autres conditions. La [PR #296](https://github.com/0xZKnw/mlxl3/pull/296) traite la mémoire du draft et le tirage. Elle n'est pas incluse ici.

## Provenance et contrôles

Apple M5 à 10 cœurs GPU et 24 Gio, macOS 27.3, Rust 1.100, MLX 0.32.2. Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB, révision `9dbd905998147feb5f9ffb3bb1f794cbd6d842a1`. Binaire existant M6, release mlx,chat sur `56c20813c1f7e9dcc633fcc4847071e1e22e259a` plus tête optionnelle désactivée (patch local head, SHA-256 `add7aa0b7f43e30c457240813b0058c594ff7c242486a09c481efe24cc3c2275`) et module K/V réservé aux tests (patch local kv-test, SHA-256 `c562162bcda5387d8199a321f44e01b725935fb756401513710aaba8885a7ca3`). [Sources, binaires, extraits R1 et R2](profiling.json) et [empreintes R4](profiling-r4.json). Les trois empreintes de contrôle M6 à 37/600/2600 entrées ont été comparées à K13 depuis les preuves conservées. Aucune génération supplémentaire pour ces trois contrôles. Les options K2_STREAM, HC12, MTP_HEAD et MIA_V2_HC sont désactivées.

- R1 et R2 utilisent quatre sélections physiques explicites, chacune avec 1 test passé, 0 échec, 0 ignoré et 1 400 filtrés. Les tests de groupe utilisent `native/src/qwen35.rs` comme texte, les tranches isolées les tokens déterministes du harnais. R1 et R2 ont consommé de la batterie de 21 à 18 %. Le suivi des processus toutes les deux secondes a couvert 50 sondages. Les tests n'ajoutent aucune garantie sur un futur kernel.
- R3 et R4 utilisent le pilote existant (patch local pilots, SHA-256 `b67d5913293a49f0371e0c96568c30a3a57c07cbc3a72ce9f66e99f87e6735b3`), `mcli1 bridge`, température 0, top-k 1, graine 37, préfixes à froid, aucun token repris. Les lettres A et B désignent le même chemin EXL3. Le pilote alterne `TRELLIS_Q4_P0`, qui ne sélectionne que les kernels des autres formats EXLR8 et FITQ. Aucune comparaison de performance entre A et B. [Requêtes R3](prompts.json) et [requêtes R4](prompts-r4.json), identifiants de transport omis. Les contrôles de [qualification R3](r3-q.json) et de [qualification R4](r4-q.json) précèdent les chronos.
- Pour chaque taille, la requête, la réponse, les quatre IDs, l'empreinte et la cause d'arrêt concordent sur toutes les répétitions. Les deux tailles communes ont été comparées entre séries. Les 80 requêtes mesurées excluent les chauffes et les sondes. La batterie est passée de 18 à 15 %. Les 32 relevés thermique et performance des séries temporelles ne signalent aucune alerte. Les 55 et 37 sondages temporels n'ont repéré aucune autre inférence ou compilation surveillée, sans exclure de brèves perturbations. Il y a de la dérive. Les mesures ne représentent ni un pic matériel ni une vitesse soutenue de génération.
- Pour qualifier une implémentation, commencer par un oracle indépendant avec contrôle des formes, finitude et bits des projections. Comparer ensuite les logits, les états GDN et QSA, la reprise et quatre pas suivants, y compris via le bridge en AR et MTP1. Conserver les cas limites et une mutation détectée. Mesurer ensuite les mêmes entrées à cache vide, dans les deux ordres, avec plusieurs textes et séparément le coût de compilation. Réserver toute annonce de gain au binaire final sur le parcours réel.

Les commandes et options figurent dans [le journal de l'étude](../../../opti.md). Les traces de travail brutes restent dans `/private/tmp/trellis-mia-v2-prefill-r-1212`. Les fichiers JSON ci-joints conservent les temps par requête et les empreintes des fichiers bruts. Aucun changement de code, d'installation ou de PR dans cette étude.
