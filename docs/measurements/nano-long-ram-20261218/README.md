# Mistral Large 5 Nano sur M5, préfill long et mémoire

## Périmètre

La référence A est `c7e041f663eb9084c54903e97d816c53a0c6871b` ([GDP4](../nano-suffix-322-20261218/README.md)), sur la tête `4b3d00f9` de la [PR 322](https://github.com/0xZKnw/trellis/pull/322). B inclut les changements décrits ici, dans une copie locale dédiée. L’application installée reste inchangée.

La table d’entrée BF16 comporte 262 144 vecteurs de 3 072 éléments. Le chargeur garde le fichier inspecté ouvert et lit les lignes demandées, dans l’ordre des jetons, y compris les répétitions. La conversion vers FP32 réinterprète d’abord les bits dans le format de stockage. La même lecture sert aux blocs, au suffixe et au décodage séquentiel. Les formats autres que BF16 et FP16 conservent le chargement résident. Le lecteur vérifie que le fichier couvre encore la table et que sa date de modification est inchangée. Modifier les poids pendant l’inférence reste hors contrat.

La lecture d’un bloc complet représente au plus 768 Kio de données utiles. L’ancien tableau occupait 1,5 Gio. Cette différence ne prédit pas à elle seule la mémoire physique, qui dépend aussi des activations, du cache, des allocations Metal et de la compression système.

Avec `TRELLIS_NANO_BLOCK=128`, une commande Metal série traite tous les blocs d’une couche routée. Les entrées et sorties couvrent jusqu’à 2 048 positions, soit 8,58 Mio supplémentaires au maximum. Chaque bloc conserve sa géométrie, son plan et sa réduction d’origine. La zone de travail est réutilisée sur 128 positions. Le tampon temporaire contenant les poids des experts est rendu avant le suffixe, y compris après un échec ou une annulation. Les évaluations synchrones MLX sont regroupées par fenêtres de quatre blocs. La capture du préfixe reste placée juste après le dernier bloc entier. Sur 1 924 jetons, 1 916 positions passent par 15 blocs, soit 28 attentes de fin de commande des experts au lieu de 420 par construction. Ce décompte exclut les autres synchronisations et le décodage.

Le préfill par blocs reste expérimental et doit être activé. La lecture des embeddings à la demande s’applique aussi au chemin séquentiel par défaut. La limite existante de 2 048 positions, réponse comprise, reste en vigueur.

## Reproduction

Machine Apple M5, 24 Gio, macOS 27.3 (26C60), Rust 1.100.0, MLX 0.32.2. Modèle local `NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw`, Henk0o EXL3 MCG, révision `9ae5d759dc913e1477eb2f6b006c8bad473cc962`. Les deux moteurs utilisent le même registre local et les mêmes poids.

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --offline --locked --release --no-default-features --features mlx,chat --bin mlxl3-rs
export TRELLIS_NANO_BLOCK=128
mlxl3-rs bridge NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw --context-length 2048 < requests.jsonl
```

Une sonde séparée calcule le SHA-256 des 262 144 premiers logits FP32 en ordre little-endian. Le moteur vérifie leur nombre et leur finitude avant de choisir le premier jeton. L’accord porte sur ce vecteur, le texte et les comptes de sortie. Il ne garantit pas l’identité de chaque logit des pas suivants.

Le [jeu de vérification](quality.jsonl) alterne deux listes de couleurs et une suite de colis et de villes. Le [jeu de mesure](requests.jsonl) utilise une question courte, puis les deux listes dans un ordre qui empêche la réutilisation d’un préfixe de 128 jetons. Réponses [attendues](expected.json), température zéro, graine 42, budget de 12 jetons. Chaque passage démarre un nouveau processus. Chauffe AB puis paires AB, BA, AB. Un modèle à la fois, sans compilation ni preuve en parallèle. Le cache disque du système est partagé. Les processus ne sont pas instrumentés pour la mesure. La durée jusqu’au premier jeton (TTFT) exclut le chargement. Le débit est celui du prompt rapporté par le pont. Les lectures physiques du SSD restent non mesurées.

La mémoire au chargement provient de `ready`. Après chaque génération, `ping` donne l’empreinte courante et le pic depuis la création du processus. Ce pic est cumulatif. Les octets actifs et les octets en cache MLX sont indiqués séparément. L’empreinte macOS inclut la comptabilité de la mémoire compressée et ne mesure pas tous les effets du cache de fichiers sur la RAM système.

## Résultats du modèle complet

Sur les [huit passages](runs.jsonl), les 24 demandes ont donné le texte et les comptes attendus. Les tableaux présentent les médianes de trois passages par version après la chauffe. Les Go sont décimaux. Au chargement, l’allocation active MLX baisse d’exactement 1 610 612 736 octets, soit 1,5 Gio. Après le dernier tour, le processus conserve environ 2,43 Go de moins et son pic médian baisse de 1,51 Go. La réduction mesurée sur les trois paires est nette.

| Moment | Empreinte A → B, Go | Pic processus A → B, Go | Actif MLX A → B, Go | Cache MLX A → B, Go | Pic MLX A → B, Go |
|---|---:|---:|---:|---:|---:|
| Chargement | 4,407 → 2,786 | 4,407 → 2,786 | 4,150 → 2,539 | 0,004 → 0,004 | 4,150 → 2,542 |
| Après 66 | 5,481 → 3,055 | 5,481 → 4,130 | 4,150 → 2,539 | 0,224 → 0,224 | 4,275 → 2,664 |
| Après 994 | 5,885 → 3,467 | 6,248 → 4,803 | 4,197 → 2,587 | 0,537 → 0,537 | 4,978 → 3,368 |
| Après 1 924 | 5,929 → 3,500 | 6,387 → 4,877 | 4,212 → 2,602 | 0,537 → 0,537 | 5,046 → 3,436 |

| Jetons du prompt | TTFT A → B, s | Débit A → B, jetons/s | Paires plus rapides pour B |
|---|---:|---:|---:|
| 66 | 2,785 → 2,092 | 23,69 → 31,55 | 3/3 |
| 994 | 7,338 → 6,525 | 135,45 → 152,35 | 3/3 |
| 1 924 | 11,598 → 11,196 | 165,89 → 171,85 | 3/3 |

Le temps de chargement médian passe de 1,082 à 0,766 s. À 994 jetons, A varie entre 7,056 et 10,129 s. À 1 924 jetons, l’écart entre A et B se réduit de 0,909 à 0,556 puis 0,136 s. La médiane gagne 0,402 s sur le dernier prompt, mais trois paires et cette dérive laissent l’ampleur du gain de vitesse incertaine. La mesure porte sur l’ensemble des changements. Aucun pourcentage par composant ne s’y ajoute.

Le M5 fonctionne sur batterie, de 76 à 74 %. Aucun avertissement thermique signalé aux bornes, swap utilisé de 857,62 Mio aux deux relevés. La compression mémoire est active dans les deux versions. Les empreintes après le dernier tour sont comprises entre 5,920 et 5,933 Go pour A et entre 3,494 et 3,513 Go pour B.

## Couche d’experts isolée

Les [mesures de la couche 5](layer2-measure.log) portent sur les deux fonctions de production `nano_batch` avec le même shader, les poids du fichier 46 et des routes synthétiques déterministes. Le temps monotone inclut les lectures, copies, soumissions et attentes. Il exclut MLX, le routeur et le suffixe. Les poids lus pour l’oracle peuvent être présents dans le cache système. Le premier essai s’est interrompu avant mesure en confondant la longueur arrondie du mapping du lecteur historique et la taille réelle du fichier. Le [banc corrigé](layer2.mm) utilise la taille renvoyée par `fstat`.

Le [contrôle séparé](layer2-check.log) a comparé 4 654 080 valeurs finies bit à bit. Sur la première ligne de chaque forme, le maximum d’erreur relative L2 face à l’oracle CPU indépendant de MetalLab est 0,000237 en arrondissant par excès, pour un seuil de 0,005. Le maximum d’erreur rapportée au pic est inférieur à 0,000392, pour un seuil de 0,01. Chaque exécution chronométrée vérifie aussi l’identité des sorties. Les médianes excluent les deux premières paires de chauffe et retiennent dix paires alternées par forme, graine 20261218, batterie 74 %.

| Lignes | Experts possibles | A → B, ms | Paires plus rapides pour B |
|---:|---:|---:|---:|
| 128 | 32 | 5,934 → 5,947 | 5/10 |
| 128 | 128 | 12,566 → 12,894 | 4/10 |
| 986 | 32 | 33,880 → 32,719 | 8/10 |
| 986 | 128 | 59,033 → 59,133 | 4/10 |
| 1916 | 32 | 65,941 → 64,709 | 9/10 |
| 1916 | 128 | 113,021 → 109,279 | 8/10 |

Le regroupement réduit les temps médians à 1 916 lignes pour les deux ensembles testés. À 986 lignes l’effet dépend de la distribution. Le témoin à 128 lignes ne montre aucun avantage. Ce microbenchmark ne suffit pas à prévoir le gain pour un prompt donné.

La [liste des empreintes](sha256.txt) identifie les moteurs mesurés `baseline` et `candidate-final`, les sondes et les entrées. Le binaire de B est issu de `c7e041f663eb-dirty` avec les changements du moteur documentés ici. Le [banc isolé](layer2-sha256.txt) utilise le lecteur de `025bb0ef:native/ffi/nano/shard.hpp`, le fichier externe `tools/nemochonk/trellis/reference.hpp` de MetalLab et la même source Metal pour A et B. Les contrôles Clang et les tests négatifs sur les arguments et le fichier manquant passent. CBMC n’accepte pas le fichier Objective-C++.

### Rejouer le test de la couche 5

Depuis le dépôt contenant B, définir `METALLAB` et `NEMO_TEST_SNAPSHOT` vers les deux répertoires locaux. Les [empreintes du banc](layer2-sha256.txt) identifient la version exacte du fichier externe `reference.hpp`. Le pilote utilise un délai maximal de 90 secondes par processus. En cas d’erreur ou d’absence de la ligne finale `complete`, écarter la série.

```sh
set -e
tempdir=$(mktemp -d)
git archive c7e041f6 native/ffi/nano | tar -xf - -C "$tempdir"
git show 025bb0ef:native/ffi/nano/shard.hpp > "$tempdir/reader.hpp"
cp "$METALLAB/tools/nemochonk/trellis/reference.hpp" "$tempdir/"
cp native/src/nemochonk/nano.metal "$tempdir/"
cp docs/measurements/nano-long-ram-20261218/layer2.mm "$tempdir/layer.mm"
build_layer_trial() {
    xcrun clang++ -O3 -std=c++17 -Wall -Wextra -Werror -fobjc-arc -fblocks "$@"
}
build_layer_trial -Dnano=nano_baseline -Dnano_batch=nano_batch_baseline \
    -c "$tempdir/native/ffi/nano/dispatch.mm" -o "$tempdir/base.o"
build_layer_trial -c native/ffi/nano/dispatch.mm -o "$tempdir/trial.o"
cd "$tempdir"
build_layer_trial -framework Metal -framework Foundation layer.mm base.o trial.o -o metalbench
./metalbench "$NEMO_TEST_SNAPSHOT/model-00046-of-00073.safetensors" check
./metalbench "$NEMO_TEST_SNAPSHOT/model-00046-of-00073.safetensors" measure
```

## Vérification et limites

Les deux versions ont produit les mêmes empreintes des premiers logits, les mêmes réponses et les mêmes nombres de jetons sur [sept cas historiques](long.json) de 13 à 424 positions et [trois cas longs](long-parity.json) de 994, 1 126 et 1 924 positions. Un cas historique réutilise 128 positions. Les tests de reprise à froid et à chaud couvrent aussi la frontière 384 avec bloc partiel et l’annulation.

Deux échecs connus se reproduisent toujours. Sur le tour de 198 positions « Repeat just that key, please. », le routeur signale un score invalide à la couche 12. Le pont répond ensuite « Paris » à la demande suivante. La CLI s’arrête après les mêmes 111 octets que la référence historique sur la question de l’arc-en-ciel, avec des logits invalides. Ces erreurs sont exclues des mesures. Le préfill par blocs garde donc son statut expérimental.

| Contrôle local | Résultat et portée |
|---|---|
| Rust MLX/chat release, un seul fil de test | Bibliothèque 936 réussis, 532 ignorés. Binaire 119 réussis, 21 ignorés. Les 21 tests hôte Nano sont inclus dans la bibliothèque. |
| Sélection physique Nano sur le M5 | 11 tests ignorés de la bibliothèque exécutés séparément, 11 réussis. Les autres tests ignorés restent non exécutés. |
| Intégration `nemochonk_cli` | 2 tests hôte et 2 tests physiques réussis, dont le pont avec reprise et la CLI séquentielle. |
| Oracles numériques | Lignes BF16 comparées bit à bit à la table résidente pour 1, 5, 63, 64 et 128 positions. Appels Metal combinés comparés bit à bit aux appels séparés pour 129, 191, 192, 256 et 2 048 lignes. Une mutation de ligne d’entrée et une liaison de scores décalée dans une copie provoquent chacune l’échec attendu. |
| Comparaison avec le chemin séquentiel | Quatre prompts de 13 à 66 jetons, mêmes jetons générés, erreur L2 relative des premiers logits entre 0,003931 et 0,019420 pour une limite de 0,02. |
| Kani 0.68.0 | 8 harnais Nano, 759 obligations dont une inatteignable dans le formatage de la bibliothèque standard, aucun échec et 29 objectifs de couverture atteints. Les avertissements sur `caller_location` et les fonctions étrangères subsistent. Les nouvelles assertions portent sur les ID et longueurs `usize`, et les bornes des octets lus. |
| CBMC 6.11.0 | 0 échec sur 107 obligations dont 5 assertions sur les deux arguments `uint32_t` de `nanoOffsets`. Bornes, alignement, entrées, routes et sorties. En complément, 268 420 cas exécutés sous ASan et UBSan. |
| Analyse statique | Rustfmt, Clippy strict toutes les cibles MLX/chat, inventaires MLX et environnement, syntaxe Objective-C++ stricte et analyseur Clang réussis. |
| Pilote de mesure | 8 tests sur faux pont, dont erreurs, troncature, silence et interruption, contrôle exhaustif du prédicat sur 32 816 couples d’entiers. CrossHair absent. |

Les preuves CPU ne couvrent pas les calculs GPU, les lectures simultanées, le cycle de vie ARC ou l’intégralité de la génération. Le modèle physique testé stocke la table en BF16. FP16 est couvert pour les erreurs de chargement, sans comparaison numérique sur un second modèle. La vérification à 2 048 lignes porte sur la couche d’experts. Le plus long prompt complet testé compte 1 924 jetons.

```sh
cargo clippy --locked --offline --all-targets --features mlx,chat -- -D warnings
cargo test --release --locked --offline --no-default-features --features mlx,chat \
    --lib --bin mlxl3-rs --test nemochonk_cli --no-run
cargo kani --lib --no-default-features --harness nemochonk::nano_buffers_fit
cargo kani --lib --no-default-features --harness nemochonk::
cbmc --cpp11 -DNANO_CBMC -I native/ffi native/tests/nano_offsets.cpp \
    --bounds-check --pointer-check --unsigned-overflow-check --sat-solver cadical --slice-formula
```

Les exécutables des tests sont lancés séparément avec `--test-threads=1`, puis avec `nemochonk:: --ignored --nocapture --test-threads=1` pour la bibliothèque et `--ignored --nocapture --test-threads=1` pour l’intégration. La variable `NEMO_TEST_SNAPSHOT` pointe sur le répertoire local du modèle. La vérification GitHub de la tête de la PR 322 avait 13 jobs réussis. Cette vérification ne porte pas sur les changements locaux.
