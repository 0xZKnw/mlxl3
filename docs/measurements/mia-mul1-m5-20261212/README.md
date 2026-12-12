# Trellis · génération EXL3 MUL1 sur Apple M5

## Question

Peut-on accélérer la génération de Qwen4-35B-A3B en Mia EXL3 v2, à poids et sorties identiques ? Le checkpoint emploie MUL1 pour les experts K2 et les projections GDN K5 étudiés. Les anciens résultats du checkpoint MCG ne permettent pas de prédire le comportement de celui-ci.

**Décision.** Proposer ensemble les deux options expérimentales et les désactiver par défaut. Le compactage économise environ 145 Mo de mémoire active MLX. Le signal de débit en AR dépend des conditions. La contre-épreuve à entrée fixe est favorable, mais les comparaisons multi-prompts varient fortement. MTP1 standard reste le choix le plus rapide sur cette campagne.

## Modifications et sélection

- **K4, experts MUL1.** Les huit états d'une lane K2 se reconstruisent à partir de deux demi-mots de 16 bits. Le premier demi-mot de la tuile prend son prédécesseur à la fin de la même tuile. Le lecteur garde les quatre partitions de la réduction et l'ordre des FMA. Les deux producteurs placent les activations directement dans l'ordre de lecture par groupes de quatre. Le groupe de threads traite quatre tuiles N.
- **K5, hyperconnexions.** Un bloc de 128 poids FP16 se compacte sur 12 bits par valeur si les trois bits faibles sont nuls et si les exposants tiennent sur quatre bits après soustraction du minimum. Les blocs atypiques restent bruts. Le kernel restitue le FP16 exact en registre à une ou deux lignes. Le prefill et les vérifications plus larges peuvent nécessiter une matrice dense temporaire. Pas de modification des fichiers de modèle.
- **Calcul MUL1.** La multiplication par `0x83DCD12D` est suivie d'une somme des quatre octets et d'un calcul en demi-précision. Les trois réécritures étudiées conservent les bits. La formule d'origine est restée en place pour les mesures du moteur.
- **GDN.** Le chargement coopératif des transitions K5 sur quatre lanes, la fenêtre directe de huit états et l'augmentation de la largeur de tuile ont été écartés au stade du banc.

## Génération avec le moteur réel

Le témoin A coupe les deux options. B active la ou les options indiquées. Le même binaire exécute les deux bras d'une série. L'AR génère un token à la fois. MTP1 demande une proposition supplémentaire au modèle puis la fait vérifier par la cible. Chaque taux cumulé utilise quatre réponses de 128 tokens sur 128 tokens d'entrée par bras. On divise **508 intervalles** par le temps de décodage cumulé, hors chargement, prefill et premier token.

| Mode et option B | Ordre | A → B en tok/s | Écart | Écarts sur les quatre réponses, en % |
|---|---|---:|---:|---|
| [MTP1 · lecteur MUL1](t-stream.json) | ABBA | 24,446 → 22,961 | −6,07 % | −9,56 / +3,17 / −9,52 / −7,04 |
| [MTP1 · lecteur et HC12](t-both.json) | ABBA | 27,690 → 26,969 | −2,61 % | −14,02 / −11,10 / +0,85 / +17,25 |
| [MTP1 · HC12 seul, exploratoire](t-hc12.json) | ABBA | 27,495 → 23,865 | −13,20 % | −15,11 / −23,96 / −3,27 / −7,74 |
| [AR · lecteur MUL1](t-ar.json) | ABBA | 23,312 → 23,131 | −0,78 % | −9,85 / −3,90 / +6,19 / +4,44 |
| [AR · HC12 seul](t-arhc.json) | ABBA | 22,472 → 21,127 | −5,99 % | −6,95 / −8,40 / −2,87 / −5,64 |
| [AR · les deux, prototype](t-arclean.json) | BAAB | 19,563 → 21,060 | +7,66 % | +11,17 / +21,37 / −2,57 / +4,82 |
| [AR · les deux, prototype](t-arconfirm.json) | ABBA | 18,874 → 20,232 | +7,20 % | +10,45 / +8,47 / +8,10 / +2,26 |
| [AR · les deux, final](t-final.json) | ABBA | 21,574 → 20,760 | −3,77 % | +0,08 / −14,77 / +0,74 / −0,20 |
| [AR · les deux, final](t-reverse.json) | BAAB | 18,393 → 20,395 | +10,88 % | +4,28 / +23,46 / +5,16 / +13,03 |
| [AR · les deux, final, prompt fixe](t-fixed.json) | ABBABAAB | 17,352 → 18,379 | +5,91 % | +6,71 / +10,42 / −1,84 / +8,33 |

La contre-épreuve à prompt fixe utilise huit processus et une requête mesurée par processus. Les comparaisons se font **à l'intérieur d'une ligne**. La référence MTP varie entre séries. La durée de traitement des prompts, les taux détaillés, les lectures de swap et les compteurs d'allocation sont archivés par requête. Les autres séries comprennent quatre processus avec une chauffe de 8 tokens, une question témoin puis deux requêtes. Graine 37, température nulle, top-k 1, aucun préfixe réutilisé. MTP1 conserve la tête compacte, EVICT, sans adaptation ni lookup. Les quatre réponses de chaque bras MTP1 donnent au total 222 acceptations sur 282 propositions.

La machine fonctionnait sur batterie. Des relevés d'alimentation et de l'état thermique ont précédé et suivi chaque processus. Les sondages de concurrence toutes les deux secondes complètent ces relevés sans exclure toute perturbation transitoire. La série MTP1 avec HC12 seul a perdu les premières secondes de surveillance à cause d'une sortie vide de `pgrep` sous `pipefail`. Le reste a été contrôlé, la conclusion ne s'appuie pas sur cette série. La surveillance a été corrigée avant les mesures AR. La [première série AR avec les deux options](t-arboth.json) est exclue à cause de 30 relevés de concurrence. Elle ne contribue à aucune conclusion.

### Mémoire

En MTP1, la combinaison réduit le compteur actif de MLX de 11 247 à 11 102 Mo environ. Les deux pics de vie du processus passent de 13 268 et 13 028 à 12 931 et 12 932 Mo. Ces grandeurs sont distinctes et les variations des pics ne se déduisent pas du seul compteur MLX. L'audit CPU porte sur 162 matrices, soit 339 738 624 mots, dont 314 136 320 appartiennent à des blocs compressibles. Le taux de 92,46 % mesure la part **éligible** des poids HC. Sur 16 matrices par sens, métadonnées comprises, les données occupent 78,3 % de la taille initiale pour up et 78,9 % pour down. La réduction concerne les seules hyperconnexions.

Dans les deux séries AR à quatre prompts du build final, les deux options font passer la mémoire active MLX d’environ 10 372 à 10 227 Mo. Les pics de mémoire du processus se situent entre 11 329 et 11 346 Mo pour A et entre 11 236 et 11 260 Mo pour B. Les écarts de débit sont de −3,77 % et +10,88 % avec 6 réponses plus rapides sur 8. Les variations au sein des paires et entre les séries ne permettent pas d'attribuer le signal initial au kernel. Le temps de chargement inclut le compactage. Le prefill ne montre pas de bénéfice régulier.

### Contre-épreuve à prompt fixe

Sur la même entrée de 128 tokens et 128 tokens générés, 17,352 → 18,379 tok/s (+5,91 % sur les durées originales). La première moitié donne 17,126 → 18,593 tok/s (+8,57 %) et la seconde 17,585 → 18,169 tok/s (+3,32 %). Le résultat satisfait les critères inscrits avant ce contrôle, avec trois paires favorables sur quatre, deux moitiés favorables et plus de 3 % au total. Les 24 requêtes, chauffe et contrôle compris, reproduisent les réponses qualifiées. Les pics processus sont compris entre 11 325 et 11 337 Mo pour A et entre 11 246 et 11 258 Mo pour B. L'ordre ABBABAAB place chaque bras à quatre positions dont la somme et la somme des carrés sont identiques. Il équilibre ainsi une dérive linéaire ou quadratique en fonction du rang de passage. Il ne neutralise pas une charge extérieure arbitraire ou les effets thermiques. Ce contrôle ne porte que sur **un texte**, répété dans huit processus distincts. Les résultats restent séparés de ceux des quatre prompts.

## Résultats isolés

Les mesures suivantes portent sur des appels de kernels par lots et ne prédisent pas seules le débit de génération.

### [Lecteur d'experts](confirm.json)

L'[exploration initiale](experts.json) a comparé 18 configurations par forme. La seconde série a testé les meilleurs choix et les composantes seules sur 16 blocs équilibrés de 12 appels. K4 est le bras `sl4`. Les valeurs sont des médianes de durées murales par appel en microsecondes.

| Forme | Référence | K4 | Blocs favorables à K4 |
|---|---:|---:|---:|
| 2 tokens, gate/up | 247,5 | 215,5 | 12 / 16 |
| 2 tokens, down | 113,4 | 97,6 | 15 / 16 |
| 1 token, gate/up | 78,2 | 77,1 | 12 / 16 |
| 1 token, down | 48,2 | 43,8 | 15 / 16 |

### [Arithmétique MUL1](mul.json)

Autre série, chaque bras utilise le même lecteur `sl4`. Pour chacun des 65 536 états possibles, la somme entière des octets est vérifiée par extraction indépendante en Python et le résultat flottant par l'opération de référence sur GPU. Les états, puis les projections des quatre formes, concordent bit à bit. Le mutant qui décale la somme d'une unité est détecté sur les 65 536 états. Médianes en µs par appel sur 12 blocs de 12 appels.

| Forme | Formule actuelle | IMAD | Deux ushort | Quatre octets séparés |
|---|---:|---:|---:|---:|
| 2 tokens, gate/up | 145,67 | 157,20 | 140,15 | 201,52 |
| 2 tokens, down | 74,56 | 81,48 | 75,37 | 112,61 |
| 1 token, gate/up | 72,57 | 81,68 | 74,25 | 106,73 |
| 1 token, down | 44,56 | 47,97 | 44,25 | 62,53 |

### Autres projections

Sur les [projections GDN K5](gdn.json), les 98 304 valeurs FP32 par variante concordent. Les médianes passent de 203,69 µs à 208,48 pour le lecteur direct et 231,58 pour le lecteur coopératif. Les deux configurations NT4 dépassent 349 µs. Sur les [hyperconnexions à deux lignes](hc.json), le compactage avec BM4 sur up donne 46,78 → 38,82 µs. Le compactage de down avec BM1 donne 46,42 → 41,57 µs.

## Vérification et provenance

Apple M5 à 10 cœurs GPU, 24 Gio, macOS 27.3, Rust 1.100, MLX 0.32.2, Python 3.12.16. Base Trellis `839a523805b84d194331d0d4a7f5d4e8c824717b`. Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB `9dbd905998147feb5f9ffb3bb1f794cbd6d842a1`. Le prototype utilise `cli2`, SHA-256 `f36d30bfd09f3932d26ea05baf70606ef57682fab244892ad3bb118ce552907b`. La version finale utilise `cli3`, SHA-256 `3211981058df627219859b1c95dc15a136408f60b8d0ef5e317060b011070121`. Le changement entre les deux versions concerne uniquement l'activation du lecteur. Sur le prototype, il fallait le désactiver avec 0. La version finale exige 1. Les deux valeurs sont explicites dans les comparaisons. Les [empreintes et compteurs](checks.json) identifient les sources, les exécutables et les rapports. Les empreintes des textes remplacent les textes dans les copies filtrées. Le [journal](../../../opti.md) contient aussi les tentatives interrompues.

- Les tests Rust sans fonctionnalités par défaut comptent 721 succès et 13 ignorés. Les suites release MLX et chat comptent 894 + 115 succès et 503 + 21 ignorés par défaut. Les suites se recouvrent. Quatre tests physiques ont été sélectionnés à part. Sur le build final, le test des empreintes est aussi exécuté sans les deux variables.
- Les contrôles GPU incluent les sorties brutes des experts, les poids et sorties HC, les empreintes des logits et de 101 tableaux par contexte sur 37, 600 et 2 600 tokens suivis de 24 tokens chacun et la parité avec la génération sérielle sur 72 scénarios de cache. Les tests de bridge vérifient les textes non vides, les empreintes ordonnées, les longueurs, l'arrêt et les compteurs MTP. Ils ne constituent pas une évaluation générale de qualité du modèle.
- Kani 0.68 sur la garde de forme donne 0/62 échecs et trois couvertures. Le harnais d'encodage HC sur quatre mots symboliques et les offsets donne 0/367 échecs, cinq chemins internes inaccessibles et quatre couvertures après augmentation de la borne de 6 à 12. CBMC 6.11 sur 32 lanes et huit positions donne 0/6 échecs et deux couvertures. Le harnais CBMC utilise les deux macros d'adressage du shader et modélise le décalage. Le test M5 vérifie l'extraction réelle. Ces contrôles ne prouvent pas l'inférence complète sur Metal.
- Le pilote de comparaison passe 15 tests et 68 sous-tests, sa version avec sélection du prompt fixe passe 16 tests et 68 sous-tests, l'inventaire d'environnement en passe 4. Les 94 tests du runner Linux sont ignorés sur macOS. Rustfmt, Clippy strict et Ruff passent.

## Reproduire sur M5

Compiler le moteur avec les dépendances MLX du dépôt et indiquer dans `MIA` le dossier local du modèle. Le build final exige une activation explicite de chaque option. Laisser les deux nouvelles variables absentes conserve le comportement habituel. La fusion historique `MLXL3_MIA_V2_HC=1` est prioritaire sur HC12.

```sh
cargo build --locked --release --features mlx,chat --bin trellis
export MLXL3_QWEN4_TEST_MODEL="$MIA" MLXL3_QWEN4_PREFIX_STORE=0
export MLXL3_MIA_V2_HC=0 MLXL3_QWEN4_MTP_EVICT=1
export MLXL3_MTP_LOOKUP=0 MLXL3_MTP_ADAPTIVE=0 MLXL3_QWEN4_MTP_COMPACT=1
export TRELLIS_Q4_REFERENCE=0 TRELLIS_Q4_P0=1 TRELLIS_Q4_P1=1
export TRELLIS_Q4_DECODE=1 TRELLIS_Q4_HEAD=1
export TRELLIS_MIA_K2_STREAM=1 TRELLIS_MIA_HC12=1
cargo test --locked --release --features mlx,chat --lib -- \
  mia_stream_matches_canonical_experts hc12_real_rows_and_prefill_equal_dense \
  ar_digest_for_cross_build_comparison verify_rows_match_serial_decode \
  --ignored --test-threads=1 --nocapture
```

1. Arrêter les autres calculs GPU et attendre la fin de la compilation. Vérifier les quatre sélections physiques et comparer les trois lignes `AR-DIGEST` avec celles du moteur de référence. Les champs `runs[].flags` fournissent les valeurs exactes de chaque essai.
2. Lancer `target/release/trellis bridge "$MIA"` séparément pour chaque lettre de l'ordre. Utiliser les deux variables `TRELLIS_MIA_*` à zéro pour A. Pour B, activer les deux ou seulement celle de la ligne à reproduire. Le test AR passe `mtp: false` dans chaque génération mesurée.
3. Les fichiers [requêtes AR](requests-ar.json) et [requêtes MTP1](requests-mtp1.json) contiennent les deux séries de messages synthétiques. Après le signal `ready`, envoyer chaque objet sur une ligne de l'entrée standard. Attendre la fin de la réponse avant la suivante et utiliser des identifiants de conversation et de requête uniques par processus. Exécuter le premier tableau pour les processus 1 et 2, le second pour les processus 3 et 4. Les deux premières requêtes de chaque tableau chauffent et contrôlent le moteur. Seules les deux dernières comptent pour le débit.
4. Qualifier d'abord A et B sur le premier tableau sans la dernière requête. Rejeter toute erreur, réponse vide, longueur inattendue, différence de jetons, de texte ou de motif d'arrêt. Pour la série chronométrée, contrôler aussi le nombre de tokens évalués, les compteurs MTP et les périodes de concurrence. Comparer les temps cumulés des mêmes requêtes et conserver les résultats par paire. Les fichiers de mesure proviennent d'un pilote local temporaire dont l'empreinte figure dans [checks.json](checks.json). Les requêtes permettent de reproduire les entrées directement avec le bridge. Pour la contre-épreuve ABBABAAB, jouer uniquement les trois premières requêtes du premier tableau AR à chaque lancement. Seule la troisième compte pour le débit.
