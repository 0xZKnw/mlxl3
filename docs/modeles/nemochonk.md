# NemoChonk Nano 95B-A7B Preview — génération texte expérimentale

## Utiliser le checkpoint EXL3 MCG

Sur Mac Apple Silicon, avec MLX 0.32.2 et `MLXL3_MLX_ROOT` configuré, depuis la racine du dépôt :

```sh
cargo build --locked --release --features mlx,chat --bin trellis
model=$(hf download Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw \
  --revision 9ae5d759dc913e1477eb2f6b006c8bad473cc962 --quiet)
target/release/trellis nemo "$model" -p 'Quelle est la capitale de la France ?' -n 32
```

La commande `nemo` traite une instruction à la fois, en décodage glouton. Par défaut, elle encadre le texte avec `[INST]` et `[/INST]`, puis préremplit un bloc `[THINK][/THINK]` vide. `--think` laisse le modèle produire ce bloc. `--raw` préfixe uniquement le texte avec le BOS. La sortie standard contient le texte ; les statistiques JSON sur stderr donnent les durées en secondes. `decode_tok_s` compte les intervalles entre le premier et le dernier token émis, hors EOS, et vaut `null` si moins de deux tokens sont émis.

Le moteur 2.0.68 intégré à Trellis Desktop 3.0.2 accepte **131 072 tokens au total** en texte, historique, balises et réponse compris. Dans Trellis Desktop pour Mac, sélectionner le modèle installé dans Agent. Pour le télécharger, ouvrir **Modèles → Hugging Face → Recommandés → Mistral → Mistral 5 Nano**. Le contexte automatique demande le maximum annoncé par le moteur. Une limite plus petite enregistrée dans les réglages reste prioritaire. Le moteur publié 2.0.67 livré avec Desktop 3.0.1 est limité à 2 048 positions.

## Mode Agent avec Desktop 3.0.4 et le moteur 3.0.0

Dans **Réglages → Mises à jour**, installer Desktop 3.0.4 pour Mac, qui inclut le moteur 3.0.0. Les poids restent identiques. La version 2.0.68 embarquée dans Desktop 3.0.3 refuse le catalogue d’outils transmis à chaque tour par pi. Le moteur 2.0.69 accepte les outils mais impose un bloc de réflexion vide.

Après chargement, le sélecteur du champ de saisie propose **Sans réflexion**, **Faible**, **Élevé** et **Max**. Le mode automatique utilise le niveau élevé du modèle. La réflexion produite par Nano apparaît séparément de la réponse. Le modèle peut aussi répondre directement. En mode sans réflexion, Trellis fournit un bloc de réflexion fermé avant la réponse.

Dans **Échantillonnage**, cliquer sur **Réglages recommandés** pour appliquer le [profil de Mistral](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). Température et Top P valent 1, Min P vaut 0,005. Trellis désactive le Top K et neutralise les pénalités de répétition et de présence. Le filtre Min P s’applique tant que les cinq curseurs correspondent au profil. Ce bouton ne change ni l’effort de réflexion ni le contexte.

Le serveur local présente les fonctions de pi au modèle au premier message utilisateur. Le moteur suit le format [Tekken v15 de Mistral](https://github.com/mistralai/mistral-common/blob/c248fdd74e853aef67227b1e5c542168c2f6fb8a/src/mistral_common/tokens/tokenizers/instruct.py). Seuls les jetons spéciaux de contrôle peuvent commencer un appel. Le moteur exige un nom proposé, des arguments JSON de type objet et une fin de génération complète. Pi exécute les outils et renvoie leurs résultats. Le mode Plan conserve son comportement sans outils.

La prise en charge porte sur les fonctions transmises par le client. Le réglage MCP du pont direct, les images, les schémas de réponse et les séquences d’arrêt personnalisées restent indisponibles. Le catalogue et les résultats des outils comptent dans le contexte.

## Contexte long dans Agent et la CLI

Pour une demande dont le prompt et le budget de réponse peuvent dépasser 2 048 positions, les huit couches d’attention conservent K, V et la clé d’index normalisée dans le cache FP8 dès la première position. Le préfixe dense sert jusqu’à 2 048 positions. Dès que la longueur d’un bloc dépasse ce seuil, les requêtes utilisent l’indexeur DSA. Un masque causal exclut le futur, y compris au milieu d’un bloc. Le moteur libère alors le KV dense de la couche.

Les sept tenseurs BF16 de chaque indexeur sont lus dans les poids Henk0o. Après normalisation et projection, chaque requête comporte quatre têtes de 128 valeurs. Le moteur quantifie ces têtes en E4M3FN comme les clés d’index. Il combine les produits scalaires positifs avec les quatre poids projetés et sélectionne les 2 048 meilleurs scores. L’attention lit directement les pages FP8 sur Metal et combine les sommes partielles en FP32. Le calcul est découpé en groupes de 32 requêtes au maximum. Chaque requête doit encore parcourir les clés d’index précédentes.

Les champs `dsa_fp8_tokens`, `kv_bytes` et `nano_reused_tokens` indiquent le nombre de positions conservées par couche DSA, le volume utile cumulé et la longueur du préfixe réutilisé. Les pages réservées peuvent être partiellement vides. Ces compteurs ne mesurent pas la mémoire du processus. Le chat de Desktop 3.0.2 désactive le MTP pour NemoChonk et ignore les réglages expérimentaux de la tête Shelf hérités du terminal. En ligne de commande, cette tête reste limitée à 2 048 positions.

Sur M5 24 Gio, le profil automatique a traité **131 006 tokens d’entrée sans reprise**, puis généré **64 tokens à 19,77 tok/s** sur le pont de Trellis. Le premier token a demandé 692,42 s et le moteur a culminé à 6,80 Go. Ce passage unique utilise un remplissage répétitif suivi de la question sur l’arc-en-ciel. Il mesure le coût du contexte et le décodage sur cette réponse.

Lors de l’intégration initiale du cache, le modèle a retrouvé une clé placée au début de 131 064 tokens avec 32 768 tokens réutilisés. Le compteur `prefill_tps` inclut les tokens repris. Pour mesurer le travail restant, diviser `prompt_tokens - nano_reused_tokens` par `ttft_seconds`.

## Préremplissage par blocs sur M5

Sur M5 compatible, les prompts de plus de 2 048 tokens utilisent automatiquement des blocs de 128, par groupes de 2 048 tokens au maximum. Les prompts plus courts gardent le calcul séquentiel par défaut. Pour régler la lecture
groupée des experts EXL3 MCG de l’export ci-dessus sur un M5 compatible,
définir `TRELLIS_NANO_BLOCK` sur le processus qui lance `nemo` ou `bridge`.

```sh
TRELLIS_NANO_BLOCK=128 target/release/trellis nemo "$model" -p 'Quelle est la capitale de la France ?' -n 16
```

La valeur indique le nombre maximal de jetons par bloc, entre 1 et 128.
La valeur 0 désactive ce chemin. Si le matériel ou le système ne prend
pas en charge les opérations coopératives requises, le moteur utilise
le chemin séquentiel. Le lecteur par blocs attend un fichier par couche
contenant exclusivement ses 512 paires d’experts, W1 en K2 et W2 en K1 ou K2.
Pour les autres organisations de fichiers, laisser la variable à 0.
Les arrondis peuvent modifier le routage et les réponses.
Le [premier essai par blocs](../measurements/nemochonk-prefill-m5-20261217/README.md)
documente la comparaison au chemin séquentiel.

Avec un bloc de 128, le pont de chat peut reprendre le dernier préfixe
commun constitué de blocs complets. Il vérifie les identifiants de tous
les jetons du préfixe avant de le réutiliser. Un seul état est conservé
en mémoire par modèle chargé. Fermer le pont libère cet état. La commande
`nemo` reste indépendante d’une requête à la suivante.

Le moteur regroupe les lectures contiguës, garde un ordre stable des
routes et traite le suffixe couche par couche. Sur M5 avec MLX 0.32.2,
il vérifie au premier usage que le noyau GDP reproduit la récurrence
sur un exemple déterministe. En cas d’écart, il garde la récurrence MLX.
Le [premier moteur avec reprise](../measurements/nemochonk-prefill-m5-20261218/README.md)
sert de référence pour la suite.

Avec des blocs de 128 jetons, le lecteur regroupe maintenant par couche
les experts demandés par les nouveaux blocs du préfixe. Les poids d’un
même expert sont lus une seule fois pour ces blocs. Les calculs gardent
leurs dimensions et leur ordre chronologique. Les dernières positions
du prompt ont leur propre lecture groupée. Les tables des 28 couches
routées occupent au total 448 Kio. Les activations des nouveaux blocs
peuvent coexister en mémoire jusqu’à la fin de la couche.
Voir les [mesures de lecture et les temps de réponse](../measurements/nemochonk-expert-reads-m5-20261218/README.md).

Une taille de bloc non nulle est incompatible avec `MLXL3_NEMO_MTP_HEAD`.
Pour le MTP glouton, laisser `TRELLIS_NANO_BLOCK` absent ou à `0` :
le préremplissage par blocs peut modifier les décisions de la cible.
Le moteur lit cette option au chargement du modèle. La CLI indique dans
`nano_prefill_tokens` la longueur du préfixe traité par blocs, reprise
incluse, et dans `nano_reused_tokens` la part reprise. Les deux compteurs
restent à zéro en MTP.

## Décodage MCG sur Mac

Le moteur peut garder les deux matrices de chaque expert en mémoire pendant la requête. À chaque couche, il réutilise les experts présents, charge les poids manquants avec quatre lecteurs au maximum par lot, puis traite les dix W1 ensemble. Pour W2, il regroupe les experts de même largeur K et rétablit l’ordre du routeur avant la pondération. Les poids sont immuables : une opération GPU en attente conserve ses entrées même après leur éviction du cache. Chaque appel recrée le cache d’experts. Seul le bridge avec des blocs de 128 peut reprendre les états de la conversation décrits ci-dessus.

Sur un M5 avec au moins 24 Gio de mémoire physique, le moteur démarre à 32 paires par couche. Lorsque les 28 couches permettent les lectures groupées de cet export, le réglage automatique combine le cache adaptatif de 24 à 96 paires, les soumissions anticipées du mode `scheduled`, les projections préparées et les coefficients fixes de `both`, les rotations des experts et la récurrence GDP fusionnée si le contrôle numérique réussit. La limite en octets reste prioritaire.

Les autres machines gardent `reference`. Les réglages explicites de décodage, pipeline, lecteur, projections, rotations, GDP ou tête MTP désactivent la sélection automatique de cet ensemble. Pour reproduire le cache fixe de 32 paires et l’ancien décodage, définir uniquement `MLXL3_NEMO_DECODE=32` avant le démarrage de la CLI ou du bridge.

Sur M5 24 Gio, le bridge de Trellis a produit les mêmes textes en 64 tokens avec les deux versions. Le [journal de l’essai 48](../../opti.md#nemochonk-20261218-48--retrouver-le-décodage-m5-dans-le-chat-fp8) donne le protocole et les résultats détaillés. Voici les médianes de quatre réponses après chauffe, sans MTP, sur la question française de l’arc-en-ciel.

| Entrée | Décodage précédent | Profil automatique | Temps total précédent | Temps total automatique |
|---|---:|---:|---:|---:|
| 26 tokens | 18,42 tok/s | 21,68 tok/s | 4,84 s | 4,16 s |
| 8 222 tokens dont 8 192 repris | 17,34 tok/s | 21,04 tok/s | 4,87 s | 4,18 s |

Le pic du processus est passé de 4,98 à 6,14 Go sur ces requêtes. Sans reprise, le premier token de l’entrée de 8 222 tokens a demandé environ 35 à 38 secondes dans les deux versions. Le gain mesuré concerne le décodage.

| Valeur | Comportement |
|---|---|
| `reference` | Projections individuelles et évaluations synchrones |
| `deferred` | Projections individuelles, évaluations différées et travail partagé lancé pendant les lectures |
| `10`, `32`, `64` | Évaluations différées, projections groupées et nombre maximal de paires par couche |
| `budget` | Projections groupées, cache ajusté à la taille de chaque expert et au budget de 12 Go |

Les limites de 10, 32 et 64 représentent respectivement jusqu’à **0,45, 1,43 et 2,85 Go** de poids conservés pour 28 couches. Il faut ajouter les autres poids, les lectures et calculs en cours, les états, la mémoire de l’allocateur et celle du processus. Les configurations de poids incompatibles avec les lots MCG utilisent les projections individuelles.

Pour donner aux experts toute la place prévue par le budget, quitter Trellis puis lancer la copie locale depuis la racine du dépôt avec cette commande.

```sh
MLXL3_NEMO_DECODE=budget "build/nemochonk-128k/Trellis 128K.app/Contents/MacOS/MLXL3Studio"
```

Le réglage ne dure que pour cette ouverture. Sur le M5 de test, le cache plus grand réduisait les lectures SSD mais ralentissait les [comparaisons en contexte court](../performance/general/nemochonk-mcg-20261217.md#essai-10--budget-de-12-go). L’ouverture normale privilégie le cache adaptatif.

Deux protections s’appliquent aux projections du checkpoint indiqué :

- Pour W1 des experts routés, le GPU calcule aussi la rotation et la mise à l’échelle en FP32. Il garde chaque résultat FP16 fini et utilise la seconde valeur arrondie en FP16 pour les autres éléments.
- Si les scores de sortie ne sont pas finis, le moteur recalcule une seule fois le dernier bloc dense à partir des mêmes entrées. Il effectue la rotation et la mise à l’échelle de W2 en FP32, sans rejouer la récurrence ni modifier le routage. Des scores encore invalides interrompent la génération.

La CLI indique `readout_retries`, `expert_slots` (plafond par couche), `expert_cached` (nombre total de paires conservées), `expert_hits` (prompt inclus), `kv_bytes` et les compteurs `memory` sur stderr. Ces changements ne figurent pas dans le binaire publié avec Desktop 3.0.1.

### Budget du moteur MCG

Le moteur lit les lignes d’embedding à la demande. Les 128k positions occupent 660 Mio de données FP8, échelles incluses. Le moteur rattache jusqu’à 16 pages de 8 192 lignes par couche au kernel d’attention. La reprise de préfixe partage les pages immuables et réserve une copie de la page en cours par couche, soit 41,25 Mio supplémentaires pour les huit couches.

Le calcul du budget part de 12 000 000 000 octets, déduit la mémoire au chargement (au moins 3 Gio), 1,5 Gio pour les allocations temporaires, l’allocateur et la récurrence, 32 Mio pour le KV dense initial et 701,25 Mio pour le cache FP8 avec sa marge de copie. Les 28 couches se partagent le solde à parts égales, au maximum 192 Mio chacune. Chaque paire coûte 1 245 184 ou 1 638 400 octets dans ce budget, selon la largeur de W2 et avec une provision d'alignement des échelles. `expert_charged_bytes` indique ce décompte. Le nombre retenu dépend des experts sélectionnés.

L'empreinte du processus et les compteurs MLX sont contrôlés entre les tokens. Le moteur interrompt la requête si la marge de 512 Mio est épuisée. Le budget ne constitue pas un plafond imposé par macOS. Les allocations transitoires, la compression mémoire et les autres applications peuvent modifier la consommation et le débit.

### Lecture et diagnostic

`MLXL3_NEMO_READER=packed` (par défaut) vérifie que les treillis W1/W2 sont contigus et que les quatre vecteurs d’échelle le sont aussi. Le moteur peut alors les charger en deux lectures par paire manquante, sans réécrire les fichiers. Si une couche ne respecte pas cette disposition, le lecteur y charge les six tenseurs séparément. `MLXL3_NEMO_READER=separate` force cette seconde méthode. `packed_layers` compte les couches éligibles au premier chemin.

L'option expérimentale `MLXL3_NEMO_READER=split` répartit la lecture des treillis en deux parties quand il manque seulement un ou deux experts dans une couche éligible. Elle conserve les mêmes poids, les mêmes échelles et la même limite de quatre lecteurs.

`MLXL3_NEMO_PROFILE=1` ajoute `decode_profile` aux statistiques CLI lorsqu'au moins deux tokens sont émis. Chaque couche indique le nombre de paires absentes (`misses`), les plages demandées (`records`), les durées murales cumulées en nanosecondes du routage et des attentes (`router_ns`), de l'allocation et de la lecture (`read_ns`) et de la gestion du cache (`cache_ns`). Le préremplissage, le premier token et EOS sont exclus. Un temps d’attente peut inclure des calculs GPU antérieurs ; une plage de fichier demandée peut déjà être dans le cache de macOS.

### Essais de cache et de prélecture (moteur local)

Le profil automatique M5 utilise `scheduled`. Avec une configuration manuelle, `MLXL3_NEMO_PIPELINE` vaut `off` si la variable est absente. Pour tester les options du tableau, lancer la CLI ou le bridge avec `MLXL3_NEMO_DECODE=32`. Le routage réel choisit toujours dix experts, dans le même ordre.

| Valeur | Effet |
|---|---|
| `adaptive` | Chaque couche démarre à 32 paires et ajuste sa cible entre 24 et 96 toutes les huit positions. Le cache protège les dix experts courants et tient compte de la fréquence et de la récence des sélections réelles. Le budget en octets reste prioritaire. |
| `scheduled` | Utilise le même cache que `adaptive` et soumet l’attention, le bloc partagé et la projection du raccourci avant d’attendre les scores du routeur. `early_submissions` compte ces soumissions, prompt compris. La lecture des poids attend toujours les dix identifiants réels. |
| `concurrent` | Part de `scheduled`. Si deux à huit experts sont résidents et que leurs poids permettent la lecture groupée, lance les lectures manquantes avec quatre lecteurs avant de soumettre les projections résidentes. Attend la fin des lectures avant de publier les poids et rétablit l’ordre du routeur. |
| `ahead` | Le routeur de la deuxième couche MoE à venir estime quels poids lire à partir du résultat d’attention courant. Au plus deux paires absentes sont lues en avance pour cette couche. Il faut au moins une couche compatible avec le lecteur groupé. |
| `overlap` | Quand deux à huit experts sont déjà en cache, le moteur soumet leurs projections au GPU avant de lire les poids manquants. Il remet les dix lignes dans l’ordre du routeur avant la somme pondérée. |
| `all` | Combine `adaptive`, `ahead` et `overlap`. |

Avec `MLXL3_NEMO_DECODE=budget`, seules les valeurs `off` et `scheduled` sont acceptées. Dans ce dernier cas, la soumission GPU anticipée reste active. Chaque couche conserve ses paires les plus récemment utilisées dans sa limite en octets, au maximum 192 Mio. Le moteur réserve de la place pour les états et le contexte avant de répartir les 12 Go. Un cache plus grand peut aussi accroître la compression mémoire de macOS.

Une prélecture n'occupe aucun emplacement dans le cache tant que le routeur réel ne demande pas l'expert. Une erreur de lecture anticipée déclenche une nouvelle lecture à la demande si nécessaire. Un échec de cette dernière interrompt la requête.

Dans le mode `concurrent`, `read_ns` mesure l’attente restante et la création des vues lors de la jonction d’un lot asynchrone. La préparation des tampons, le démarrage des lecteurs et la soumission des projections résidentes sont alors inclus dans `cache_ns`.

La CLI indique les cibles finales des 28 couches dans `expert_layer_slots`. `expert_prefetched` compte les paires soumises en avance, `expert_prefetch_hits` celles utilisées après confirmation et `expert_overlaps` les lots divisés. Ces compteurs incluent le prompt. Ils ne mesurent ni les octets lus sur le SSD ni la durée de travail simultané du GPU et des lecteurs.

### Projections et récurrence GDP (moteur local)

Les options suivantes s’appliquent au décodage groupé. En configuration manuelle, chaque option doit être activée explicitement. Les [mesures sur M5](../performance/general/nemochonk-mcg-20261217.md) utilisent `MLXL3_NEMO_DECODE=32` et le cache adaptatif, avec `MLXL3_NEMO_PIPELINE=adaptive` ou `scheduled` selon la version.

- `MLXL3_NEMO_DENSE=weights` précalcule les coefficients fixes des connexions résiduelles et de la décroissance. `qmv` prépare les projections MCG hors experts compatibles sur M5. `both` combine les deux ; `off` reprend le chemin habituel. La CLI indique `dense_plans` et `fixed_coefficients`.
- `MLXL3_NEMO_GDP=1` regroupe dans un kernel Metal les trois corrections successives de l'état et sa lecture. Le moteur vérifie au chargement que MLX utilise la troncature TF32 attendue pour le produit externe sur M5. Si ce contrôle échoue, il conserve la suite d'opérations MLX. `fused_gdp` indique le choix effectif. `0` désactive l'option.
- `MLXL3_NEMO_EXPERT_ROTATIONS=1` permet au kernel de lire les échelles de chaque expert directement sur M5. La première projection effectue aussi l'activation en conservant le calcul de secours pour les débordements en demi-précision. `expert_rotations` indique le choix effectif. `0` désactive l'option.

### Reproduire le test de décodage sur M5

Avec le checkpoint épinglé ci-dessus dans `$model`, depuis la racine du dépôt :

```sh
cargo build --locked --release --no-default-features --features mlx,chat --bin mlxl3-rs
MLXL3_NEMO_DECODE=32 MLXL3_NEMO_PIPELINE=scheduled \
MLXL3_NEMO_DENSE=both MLXL3_NEMO_GDP=1 MLXL3_NEMO_EXPERT_ROTATIONS=0 \
target/release/mlxl3-rs nemo "$model" \
  -p 'Explique en français, en trois paragraphes détaillés, comment se forme un arc-en-ciel.' -n 64
```

Le test utilise une seule séquence, sans MTP. Vérifier dans le JSON `prompt_tokens=26`, `tokens=64`, `early_submissions=2492`, `dense_plans=313`, `fixed_coefficients=277` et `fused_gdp=true`. Pour comparer les rotations, remplacer `MLXL3_NEMO_EXPERT_ROTATIONS=0` par `1` et vérifier `expert_rotations=true`. La seconde tâche utilise `-p 'List the numbers from 1 to 30, separated by commas.' -n 24`. Le [rapport de performance](../performance/general/nemochonk-mcg-20261217.md) donne les résultats par version, les répétitions et les conditions d’alimentation.

### Tête MTP de Shelf (expérimental, moteur local)

Sur M5, `MLXL3_NEMO_MTP_WINDOW=2-io` avec `MLXL3_NEMO_MTP_TILES=1` a reproduit les logits et les états confirmés du calcul scalaire sur [une requête de 1 984 tokens d’entrée et 64 tokens de réponse](../performance/general/nemochonk-mcg-20261217.md#essai-45--parité-à-la-limite-de-contexte). Ce contrôle à la limite des 2 048 tokens concerne la tête complète sur le moteur de l’essai 37, avant l’intégration de la PR #323.

Le checkpoint Henk0o ne fournit pas de poids MTP. Le script ci-dessous récupère les **4 142 tenseurs MTP** de [l’export EXL3-INT8 de kusuriya-labs](https://huggingface.co/kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8/tree/791d8242d4a87ee782be21033d3b712e08f8886c) par plages HTTP. Il requiert Python 3.10+ et curl 7.84+, vérifie le SHA-256 du résultat et refuse d’écraser un fichier existant. Conserver la tête hors du répertoire du modèle. La [licence Mistral 5](https://huggingface.co/kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8/blob/791d8242d4a87ee782be21033d3b712e08f8886c/LICENSE.md) s’applique aux poids.

```sh
mkdir -p build
python3 scripts/nemo_mtp.py build/shelf-mtp.safetensors
MLXL3_NEMO_MTP_HEAD="$PWD/build/shelf-mtp.safetensors" \
MLXL3_NEMO_DECODE=32 MLXL3_NEMO_PIPELINE=scheduled \
MLXL3_NEMO_DENSE=both MLXL3_NEMO_GDP=1 MLXL3_NEMO_EXPERT_ROTATIONS=1 \
target/release/mlxl3-rs nemo "$model" -p 'Quelle est la capitale de la France ?' -n 24
```

Le fichier de 1 388 767 348 octets a pour SHA-256 `f75abb1f08ef56cbbb055342f12b5ad84b916f847090bed1174443c88c4760ce`. Le moteur conserve la quantification EXL3-MCG de la cible. La tête auxiliaire utilise ses propres projections Shelf et son propre cache KV. Elle partage avec la cible la table d’embeddings et la projection de sortie. La limite reste de 2 048 tokens, prompt compris.

La CLI active la tête quand `MLXL3_NEMO_MTP_HEAD` est défini. Dans le bridge lancé directement en ligne de commande, définir cette variable au lancement puis demander `mtp: true`, `mtp_depth: 1` avec sélection gloutonne sans pénalité et au moins deux tokens disponibles. Sinon le bridge conserve l’échantillonnage habituel. Le champ `mtp_supported` indique si la tête est chargée ; `mtp_active` indique si la requête l’utilise.

Après le premier token, chaque proposition est vérifiée par la cible avant émission. `mtp_proposed` compte les propositions vérifiées, EOS compris, et `mtp_accepted` les accords avec la cible.

- `MLXL3_NEMO_MTP_WINDOW=1` (par défaut) vérifie une position à la fois. Ce mode de référence conserve le coût du décodage cible et y ajoute le calcul de la tête.
- `MLXL3_NEMO_MTP_WINDOW=2` vérifie le dernier token confirmé et la proposition dans un même passage. Si la proposition est correcte, les logits de la seconde position fournissent directement le token suivant. Sinon, le moteur écarte les états de cette position. Une proposition EOS ou un seul emplacement restant impose une vérification simple.
- `MLXL3_NEMO_MTP_WINDOW=auto` utilise la même fenêtre. Après deux refus parmi les huit dernières propositions, le moteur finit la réponse sans appeler la tête (`mtp_stopped: true`). Le compteur repart à zéro à la requête suivante. Le moteur évite aussi de demander une proposition lorsqu’il ne reste qu’un emplacement.
- `MLXL3_NEMO_MTP_WINDOW=compact` limite **la proposition** à 40 960 tokens : les 32 768 premiers et 64 blocs de 128 tokens privilégiant les blocs récemment rencontrés. Le choix de la tête peut changer. La cible conserve les 262 144 scores et tranche chaque décision. `mtp_draft_vocab` vaut 40 960 dans ce mode, 262 144 pour la tête complète et 0 sans MTP.
- `MLXL3_NEMO_MTP_TILES=1` applique aux projections fixes à deux positions les [largeurs de tuiles mesurées sur M5](../performance/general/nemochonk-mcg-20261217.md#essai-33--tuiles-des-projections-à-deux-positions-en-mtp1). Cette option expérimentale exige une fenêtre à deux positions. La valeur `0` ou l’absence de la variable conserve le réglage initial. La CLI indique dans `mtp_tile_counts` le nombre de projections à une, deux et quatre tuiles par groupe, dans cet ordre. Sur le modèle Henk0o 2,045 bpw, le réglage passe de `[0, 1, 312]` à `[169, 144, 0]`. Les projections simples, la tête de proposition et les experts routés sont inchangés.
- `MLXL3_NEMO_MTP_WINDOW=2-io` et `compact-io` ajoutent respectivement aux modes `2` et `compact` la lecture anticipée des experts manquants propres à la seconde position. `expert_prefetched` et `expert_prefetch_hits` dans la CLI comptent les paires lancées et utilisées pour le calcul, y compris si la proposition est ensuite refusée. Seule la confirmation autorise leur admission dans le cache.
- `MLXL3_NEMO_MTP_JOINT=1` regroupe le calcul des dix experts de chaque position en un lot de vingt contributions. Chaque position garde son ordre de routage et sa propre somme pondérée. Cette option expérimentale est désactivée par défaut. Elle exige une fenêtre à deux positions et `MLXL3_NEMO_EXPERT_ROTATIONS=1`. La CLI compte les lots exécutés dans `mtp_joint_batches`, préremplissage et propositions refusées compris.

Sur M5, laisser `MLXL3_NEMO_MTP_JOINT` désactivé : le regroupement a ralenti les 24 comparaisons appariées de [l’essai sur secteur](../performance/general/nemochonk-mcg-20261217.md#débit-sur-secteur). Parmi les variantes MTP testées, `2-io` a donné la meilleure médiane sur l’explication en français et `compact-io` sur le comptage. Le chargeur requiert toujours une tête Shelf ; les [variantes MLX et BF16](../performance/general/nemochonk-mcg-20261217.md#essai-26--changer-de-tête-pour-nano) ont été évaluées hors ligne.

Tous les modes à deux positions exigent la tête, un M5, `MLXL3_NEMO_DECODE=32`, `MLXL3_NEMO_PIPELINE=scheduled`, `MLXL3_NEMO_DENSE=both` ou `qmv`, les 28 couches d’experts compatibles et le profilage désactivé. Ils préremplissent le prompt par paires (`mtp_prefill_pairs`), en réservant le dernier token à la première prédiction.

La profondeur du bridge reste `mtp_depth: 1` : une seule proposition est en jeu. `mtp_windows` compte les passages à deux positions et `mtp_bonus` les décisions supplémentaires de la cible obtenues ainsi, EOS compris. Les compteurs de cache et `early_submissions` portent sur les positions confirmées. La fenêtre réserve 512 Mio dans le budget existant pour les experts et les états provisoires.

### Mesurer la génération de code Python sur M5

La [troisième tâche de décodage](../performance/general/nemochonk-mcg-20261217.md#trois-tâches-de-décodage) demande de fusionner deux listes triées. Avec les poids et la tête préparés ci-dessus :

```sh
MLXL3_NEMO_MTP_HEAD="$PWD/build/shelf-mtp.safetensors" \
MLXL3_NEMO_MTP_WINDOW=2-io MLXL3_NEMO_MTP_TILES=1 \
MLXL3_NEMO_DECODE=32 MLXL3_NEMO_PIPELINE=scheduled \
MLXL3_NEMO_DENSE=both MLXL3_NEMO_GDP=1 MLXL3_NEMO_EXPERT_ROTATIONS=1 \
target/release/mlxl3-rs nemo "$model" \
  -p 'Write a Python function that merges two sorted lists. Include a short example.' -n 64
```

Pour tester la tête compacte, remplacer `2-io` par `compact-io`. Pour le témoin sans MTP, retirer les deux premières lignes de variables. Vérifier que les trois sorties ont les mêmes 64 identifiants `ids`. Le débit `decode_tok_s` porte sur les 63 décisions après le premier token. Comparer aussi `mtp_accepted` à `mtp_proposed` et relever `mtp_bonus` : un accord sur la dernière place disponible ne produit aucun token supplémentaire. La limite de 64 tokens coupe la fonction en cours d’écriture.

## Prototype SSD MUL1 antérieur

Les sections suivantes décrivent le prototype séparé `plan-nemochonk`. Ses estimations de cache et de contexte ne s’appliquent pas à `nemo`. Son option `--exl3` exige des enregistrements MUL1 contigus et ne peut pas valider le checkpoint MCG ci-dessus.

Le prototype Rust/MLX traite un token dans un bloc MoE. Il reprend le cache LFU, les lecteurs parallèles et les projections EXL3 par emplacement de Flash Next. La génération complète reste à intégrer. La quantification visée de 1,95 à 2,05 bpw décrit une moyenne. Le format réel et le périmètre de cette moyenne restent à confirmer.

## Informations utiles pour l'export

Le lecteur actuel suppose **EXL3 MUL1**. Si l'exporteur utilise un autre format, les en-têtes SafeTensors, le descripteur de quantification et un exemple d'expert suffiront pour commencer l'adaptation. Inutile de modifier la précision pour correspondre au prototype.

Les noms suivent [l'index Mistral](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6). Le préfixe d'un expert est `layers.{sous_couche}.experts.{id}` avec un identifiant de 0 à 511. Les 28 sous-couches sont 5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64 et 66. Les experts MTP sont exclus.

Pour permettre une lecture groupée par expert manquant, les huit tenseurs d'un expert se suivent **sans trou dans le même shard**, dans cet ordre physique. L'ordre des clés JSON est libre.

| Suffixe | Type | Forme |
|---|---|---|
| `w1.suh` | F16 | [768] |
| `w1.svh` | F16 | [4096] |
| `w1.mul1` | I32 | [] |
| `w1.trellis` | I16 | [48, 256, 16 × K1] |
| `w2.suh` | F16 | [4096] |
| `w2.svh` | F16 | [768] |
| `w2.mul1` | I32 | [] |
| `w2.trellis` | I16 | [256, 48, 16 × K2] |

K1 et K2 désignent les bits par poids des deux projections. Chacun vaut 1, 2 ou 3 et reste uniforme pour les 512 experts d'une même projection dans une couche. La largeur peut changer entre couches. Le prototype refuse les tuiles fractionnaires, les experts découpés et les variantes de noms. Il conserve le routeur dense en FP32 pour le calcul, les biais et le poids de normalisation latente. Les projections latentes et celles de l'expert partagé passent par le chargeur de projections du moteur.

## Contrôle des en-têtes

Depuis la racine du dépôt, après compilation du moteur, le premier appel estime les banques à K2 uniforme. Le second lit les en-têtes de tous les fichiers `.safetensors` à la racine du dossier de la quantification.

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  params.json consolidated.safetensors.index.json --local-dir build/nemochonk-20261217/source
target/debug/mlxl3-rs plan-nemochonk build/nemochonk-20261217/source --context 131072
target/debug/mlxl3-rs plan-nemochonk build/nemochonk-20261217/source --context 131072 --exl3 /chemin/quant
```

## Budget de 12 Go pour le modèle

Le plan réserve **12 000 000 000 octets au total**. Il calcule d’abord le maximum commun à toutes les couches après les déductions suivantes.

- Les poids hors experts routés ont une provision minimale de 4 Gio. Avec `--exl3`, le plan retient la valeur la plus élevée entre ce minimum et les tailles lues dans les en-têtes hors banques, en comptant les promotions FP32 du routeur, du biais et de la normalisation latente. Les modules annexes présents dans le dossier sont inclus par prudence.
- Le calcul provisionne 512 Mio pour les temporaires, 512 Mio pour l’allocateur MLX et 64 Mio pour les états GDP.
- Le KV et l’index DSA occupent 5 280 octets par position pour les huit couches en FP8, échelles incluses. Le plan ajoute une page transitoire par couche pour la copie sur écriture. `--context` couvre le prompt et la génération, avec 131 072 positions par défaut.

Le plan répartit ensuite le reliquat entre les banques. Il privilégie les plus petits enregistrements et, à coût égal, les couches les moins remplies dans l’ordre du modèle. La clé JSON `slots_per_layer` indique le minimum commun, `layers[].slots` la capacité de chaque banque et `total_slots` leur somme.

| Contexte | Cache estimé en K2 uniforme | Experts par couche | Total |
|---:|---:|---:|---:|
| 4 096 | 6,07 Gio | 146 ou 147 | 4 095 |
| 32 768 | 5,93 Gio | 142 ou 143 | 4 000 |
| 131 072 | 5,45 Gio | 131 ou 132 | 3 674 |

À 128k, six couches obtiennent 132 emplacements et les 22 autres en ont 131. Les banques occupent 5 850 213 072 octets et le plan complet atteint 11 999 718 096 octets. `--cache-mib` permet de limiter davantage les banques. Le plan refuse les demandes qui ne laissent pas dix emplacements par couche. La commande ne charge aucun poids et ne limite pas la mémoire réelle du processus. Les réserves seront à confronter à la quantification et aux pics observés dans le moteur complet.

## Stockage de l’attention à 128K

Le composant MLX `DsaCache` reçoit des lignes FP16 finies avec K[256], V[256] et la clé d’index[128] déjà normalisée. Il suit le format [KV de Mistral](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py) et la variante à échelles FP32 de [l’index](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/indexer.py). Le modèle principal active ces deux caches. Le MTP reste hors périmètre.

Chaque groupe de 128 valeurs utilise une échelle FP32 égale à la puissance de deux supérieure ou égale à `max(abs(x)) / 448`. Un groupe nul a une échelle nulle. L’écriture Metal arrondit en E4M3FN au plus proche avec départage au pair. Chaque ligne KV contient 512 octets FP8 puis quatre échelles, soit 528 octets. Pour l’index, MLX garde deux tableaux par page, 128 octets de codes et 4 octets d’échelle par ligne. Cette organisation locale diffère du tampon contigu par bloc de vLLM.

Dans le prototype de dimensionnement, les pages contiennent au plus 4 096 positions. Une page pleine reste intacte. La dernière page est limitée au contexte demandé. `compressed_page` expose les trois tableaux initialisés, `page` restitue le préfixe valide en FP32 et `gather_page` décode jusqu’à 2 048 lignes sélectionnées dans une page. Évaluer chaque étape et libérer les anciennes vues avant la suivante. Conserver des instantanés persistants ou concaténer tout l’historique demanderait un budget supplémentaire.

Dans le test synthétique initial à 131 072 positions, les 256 pages des huit couches utilisent **660 Mio actifs MLX** sur le M5 de test, contre 1 280 Mio en FP16. Le pic atteint 680,625 Mio plus 1 940 octets de temporaires quand les huit dernières pages ont chacune une vue conservée. Ce test synthétique porte sur le stockage seul. L’oracle indépendant vérifie les codes, les échelles et la reconstruction des valeurs quantifiées. La précision des logits du modèle reste à mesurer.

## État du moteur

`ShortcutMoe::routed` reçoit le raccourci normalisé avant le mélangeur. Le GPU calcule les scores sigmoid, puis le CPU sélectionne les dix meilleures valeurs après ajout du biais. Seuls les scores sans biais servent à pondérer les experts, avec une somme de 3,16. La normalisation RMS suit la réduction en 768 dimensions. `ShortcutMoe::shared` reçoit séparément la ligne FFN après le mélangeur. Voir la [référence vLLM de Mistral](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py).

Le prototype MUL1 et son plan mémoire restent séparés du moteur MCG utilisé par Trellis. Les contrôles et les limites de l’intégration DSA sont consignés dans [le journal de l’essai 47](../../opti.md).
