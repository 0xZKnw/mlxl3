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

Le parcours accepte **2 048 tokens au total** (contrôles et budget de sortie inclus). Il calcule la récurrence GDP token par token et l’attention MQA sur toutes les clés causales en FP32, sans indexeur ni cache FP8. Les projections EXL3 MCG des dix experts sélectionnés sont lues à la demande par nom. W2 peut alterner entre K1 et K2 dans chaque couche.

Dans **Trellis Desktop 3.0.1 pour Mac**, ouvrir le catalogue → **Recommandés → Mistral → Mistral 5 Nano**. Télécharger le modèle, puis le sélectionner dans le chat. Le moteur 2.0.67 conserve les poids chargés et réencode l’historique à chaque tour avec Tekken v15. Les réglages d’échantillonnage du chat s’appliquent. L’historique et la réponse partagent les 2 048 tokens ; ouvrir une nouvelle conversation si le contexte est plein. Texte uniquement, sans outils, vision, MTP ni serveur HTTP.

## Préremplissage exact sur M5

Pour demander les mêmes logits que le calcul séquentiel du checkpoint EXL3
ci-dessus, lancer le moteur local avec MLX 0.32.2 et la valeur `exact`.

```sh
TRELLIS_NANO_BLOCK=exact target/release/trellis nemo "$model" -p 'Quelle est la capitale de la France ?' -n 16
```

Le réglage fonctionne également avec `mlxl3-rs bridge`. Le champ
`prefill_mode` des statistiques indique le chemin effectivement choisi
pour cette demande. Il vaut `exact` quand le préremplissage par couche
s’exécute. Il vaut `sequential` pour une entrée d’un seul jeton ou quand
le moteur détecte un matériel, un format de projection ou un noyau GDP
incompatible. Les validations des fichiers restent obligatoires. Un
fichier incomplet, altéré ou mal réparti peut provoquer une erreur.

Le chemin exact traite chaque position sans réutiliser de préfixe. Il
conserve l’ordre des produits et des sommes du décodeur dans les projections
EXL3 et les dix experts. L’attention reste causale et conserve les coupures
de réduction de MLX. Chaque tour repart d’états vides. Les jetons générés
passent ensuite par le décodeur habituel. Le temps jusqu’au premier jeton
inclut les contrôles de démarrage effectués pendant cette requête.

L’égalité bit à bit a été testée sur le modèle quantifié Henk0o, Apple M5
et MLX 0.32.2. Elle dépend du calcul de référence sur cette configuration.
Les erreurs de valeurs non finies du modèle restent des erreurs et le moteur
peut les signaler plus tôt, dès la sortie d’un expert. Voir les [contrôles et
mesures sur 1 924 jetons](../measurements/nano-exact-20261218/README.md).
La valeur `0` conserve le décodeur séquentiel, qui reste le choix par défaut.

## Préremplissage par blocs sur M5

Le moteur conserve le calcul séquentiel par défaut. Pour tester la lecture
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

Les pages contiennent au plus 4 096 positions. Une page pleine reste intacte. La dernière page est limitée au contexte demandé. `compressed_page` expose les trois tableaux initialisés, `page` restitue le préfixe valide en FP32 et `gather_page` décode jusqu’à 2 048 lignes sélectionnées dans une page. Évaluer chaque étape et libérer les anciennes vues avant la suivante. Conserver des instantanés persistants ou concaténer tout l’historique demanderait un budget supplémentaire.

À 131 072 positions, les 256 pages des huit couches utilisent **660 Mio actifs MLX** sur le M5 de test, contre 1 280 Mio en FP16. Le pic atteint 680,625 Mio plus 1 940 octets de temporaires quand les huit dernières pages ont chacune une vue conservée. Ce test synthétique porte sur le stockage seul. L’oracle indépendant vérifie les codes, les échelles et la reconstruction des valeurs quantifiées. La précision des logits du modèle reste à mesurer.

## État du moteur

`ShortcutMoe::routed` reçoit le raccourci normalisé avant le mélangeur. Le GPU calcule les scores sigmoid, puis le CPU sélectionne les dix meilleures valeurs après ajout du biais. Seuls les scores sans biais servent à pondérer les experts, avec une somme de 3,16. La normalisation RMS suit la réduction en 768 dimensions. `ShortcutMoe::shared` reçoit séparément la ligne FFN après le mélangeur. Voir la [référence vLLM de Mistral](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py).

Les tests sur M5 utilisent des données synthétiques à taille réelle. La parité avec le modèle quantifié, le profilage du retour CPU et les débits restent à vérifier. Il reste à raccorder le calcul et la sélection DSA aux pages, le modèle hybride GDP/DSA, les résidus, le tokenizer et la génération. Résultats et commandes dans [le journal NEMOCHONK-20261217-01 à 05](../../opti.md).
