# Préremplissage exact de Nano sur Apple M5

Le modèle de référence est [Mistral 5 Nano 95B-A7B EXL3 MCG 2,045 bpw](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw/tree/9ae5d759dc913e1477eb2f6b006c8bad473cc962)
lu par le décodeur séquentiel du [commit d4648483](https://github.com/0xZKnw/trellis/commit/d46484834d469dcbe54fe6599efb3a3e88d9b214).
L'objectif de 350 jetons/s demande de traiter les 1 924 jetons en **5,497 s** au plus.
Le compteur divise la longueur Tekken du prompt complet par le temps jusqu'au premier jeton,
sans le chargement du modèle. Chaque demande commence avec un état vide. La matrice
des logits comparée est celle du checkpoint quantifié. Il n'y a pas de comparaison
avec une version BF16 du modèle.

## Résultat de B7a

**141,01 jetons/s** en médiane sur 1 924 jetons, soit 13,645 s. La cible de 350 jetons/s reste ouverte.
Les trois passages après chauffe donnent 141,52, 139,50 et 141,01 jetons/s. Le Mac était sur batterie
de 80 à 79 %, sans économie d’énergie ni alerte thermique. Le [relevé brut](cmp67/runs.jsonl)
et le [résumé](cmp67/summary.txt) comparent B6 (A) à B7a (B), tous deux en mode exact.
La différence de temps avec B6 varie de signe entre les paires.

Pour demander ce mode, définir `TRELLIS_NANO_BLOCK=exact`. Vérifier que le champ
`prefill_mode` vaut `exact` dans les statistiques. Le mode par défaut reste inchangé.

## Conditions du test

- Apple M5, 24 Gio de mémoire unifiée, macOS 27.3 26C60, MLX 0.32.2.
- Rust 1.100.0, Apple Clang 21.0.0, release avec 16 unités de génération de code et LTO désactivé.
- Huit processus bridge frais par comparaison, ordre AB AB BA AB. La première paire chauffe les deux bras. Chaque processus reçoit [les mêmes demandes](ref.jsonl) de 66 puis 1 924 jetons, un relevé mémoire après chacune et un arrêt propre. Contexte 2 048, température 0, graine 42, budget de 12 jetons. [Les réponses attendues](expected.json) sont Paris et CEDAR-42.
- Les durées de chargement, la réponse, le nombre de jetons, le motif d'arrêt, le chemin effectivement exécuté et les compteurs mémoire sont contrôlés par [le pilote](bench.py). Les essais chronométrés ne comportent aucune sonde de logits. Les compilations, les preuves et les essais GPU sont sérialisés.
- Les comparaisons entre campagnes distinctes sont sensibles à la charge, à l'alimentation et à la fréquence du GPU. Les compteurs MLX donnent la mémoire de l'allocateur. L'empreinte processus est lue séparément après la génération.

## Pourquoi le temps se concentre sur les projections

Le profil D5 du candidat B5 sépare le calcul des projections du reste de l'attention et des récurrences.
Les [deux](profile5-1a.summary) [passages](profile5-1b.summary) imposent une attente aux frontières de calcul
afin de ne pas confondre l'envoi d'une commande et son exécution. Le Mac était sur secteur, en charge de 70 à 72 %.
Les deux passages retrouvent les sept empreintes de référence.

| Opération sur les 1 924 jetons | Passage 1 en s | Passage 2 en s |
| --- | ---: | ---: |
| Préfill synchronisé | 16,464 | 16,302 |
| Projections denses, FFN partagés compris | 7,953 | 7,885 |
| ↳ Produit matriciel des projections | 5,792 | 5,766 |
| ↳ Décompression MCG des projections | 0,561 | 0,550 |
| Experts, de la préparation au retour | 6,697 | 6,606 |
| ↳ Temps GPU des experts | 4,864 | 4,844 |
| ↳ Lecture et préparation des poids | 1,511 | 1,480 |
| Récurrences GDP et attention MQA, hors projections | 0,593 | 0,584 |

Le produit dense et le travail GPU des experts occupent **environ 65 %** du temps de ce profil.
Les 32 récurrences GDP et les huit attentions MQA hors projections représentent **3,6 %**.
La seule décompression des matrices denses représente environ 3,4 %. Les 28 appels d'experts
lisent 10 085 105 664 octets. En mode asynchrone, une partie de ces lectures se superpose
au calcul GPU. Additionner les temps des deux modes fausserait le résultat.

Le [décompte des opérations](f3.txt) utilise la géométrie B2. Le produit direct représente
19,25 téraopérations utiles, avec une multiplication et une addition par FMA. Le débit visé
demande au moins 3,50 TFLOP/s utiles sur cet algorithme, avant les arrondis de tuiles,
les réductions, les accès aux poids ou les rotations. Ce calcul ne fixe aucun plafond
général pour le M5.

## Référence numérique et cas d'erreur

Les [sept empreintes](oracle.sha256) proviennent de la [sonde](logits.patch) ajoutée au décodeur
séquentiel pour la campagne A1. Chaque empreinte couvre les 262 144 scores FP32 finis
en petit-boutiste avant le choix du jeton, EOS inclus. La campagne contrôle donc 1 835 008 valeurs.
Le mode historique par blocs de 128 donne les mêmes deux textes et diverge aux sept comparaisons.
Le [test complet](../../../native/src/nemochonk/prefill_exact_tests.rs) exige les cinq empreintes
du prompt long, y compris si un préfixe de même identifiant a été laissé dans le cache.

La matrice de tests de B5 compare directement les états GDP, les historiques des trois convolutions,
les clés et valeurs des huit attentions, le dernier état caché et les logits sur une séquence
variée jusqu'à 2 047 positions. Sur B7a, les tests de continuation et du prompt long ont été rejoués. La matrice complète de 22 préfixes reste celle de B5.
Un test du code CPU vérifie les bornes, sans se substituer à ces comparaisons physiques.

Certains prompts historiques produisent des valeurs non finies dans le modèle de référence.
Sur les deux cas de 198 et 1 126 jetons inspectés, la première anomalie observée vient de
l'expert 428 de la couche 9. Le chemin exact préserve le NaN lors du ReLU au carré et rejette
la sortie invalide, parfois plus tôt que le routeur séquentiel. Le test de récupération vérifie
qu'aucun état partiel ne contamine la requête suivante. Les contrôles portent sur ce checkpoint,
ce matériel et ces entrées. Ils ne constituent pas une preuve d'égalité pour tout prompt possible.

## Choix d'implémentation

L'ordre des opérations d'une projection d'une seule ligne est conservé quand plusieurs lignes
sont groupées. Chaque chaîne FP32 garde son ordre de multiplication et d'addition, puis les
réductions suivent l'arbre du décodeur. Les rotations conservent leurs conversions FP16.
Des sondes de disposition et d'annulation contrôlent le matériel. L'attention garde ses
frontières de réduction en fonction du nombre de clés.

Les sources [GEMV de MLX 0.32.2](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/gemv.metal),
[la sélection GEMV et GEMM](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/matmul.cpp),
[le guide Metal Performance Primitives](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)
et [les tests d'invariance par lots de vLLM](https://github.com/vllm-project/vllm/blob/main/tests/v1/determinism/test_matmul_batch_invariant.py)
ont servi à formuler les essais.

## Reproduire sur la machine cible

Préparer MLX et le checkpoint selon [la documentation de Nano](../../modeles/nemochonk.md).
Le CLI `nemo` accepte le chemin du répertoire. Le pont retrouve le modèle dans la bibliothèque
locale de Trellis avec le nom indiqué dans [bench.py](bench.py).
Le répertoire de résultats du pilote doit être nouveau. Les deux moteurs utilisés pour
la mesure doivent avoir été compilés sans les sondes.

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --locked --release --no-default-features --features mlx,chat --bin trellis --bin mlxl3-rs
export NEMO_TEST_SNAPSHOT="$model"
cargo test --locked --release --no-default-features --features mlx,chat --lib \
  exact_long_prompt_matches_sequential_logits_including_eos -- --ignored --test-threads=1
TRELLIS_NANO_BLOCK=exact target/release/trellis nemo "$model" -p 'Quelle est la capitale de la France ?' -n 16
run_dir=$(mktemp -d)
bench=docs/measurements/nano-exact-20261218
mkdir "$run_dir/base"
git archive d46484834d469dcbe54fe6599efb3a3e88d9b214 Cargo.toml Cargo.lock build.rs native | tar -xf - -C "$run_dir/base"
cargo build --manifest-path "$run_dir/base/Cargo.toml" --target-dir "$run_dir/target" \
  --locked --release --no-default-features --features mlx,chat --bin mlxl3-rs
python3 "$bench/bench.py" "$run_dir/target/release/mlxl3-rs" target/release/mlxl3-rs "$bench/ref.jsonl" "$run_dir/results"
```

Par défaut le pilote force `TRELLIS_NANO_BLOCK=0` sur A et `exact` sur B.
Pour comparer deux révisions exactes, fournir deux exécutables distincts et ajouter
`--exact-control`. Le pilote exige le champ `prefill_mode` égal à `exact` quand ce
chemin est demandé. Un repli séquentiel, une réponse incomplète ou un enfant silencieux invalide la série.
Les empreintes d'entrée et du pilote figurent dans [R3.sha256](R3.sha256).
L'essai de parité physique doit afficher un test exécuté avec succès.

## Repères intermédiaires

Ces mesures locales datent du 18 décembre 2026. Elles ne valident aucune application installée.
Le [journal](../../../opti.md) indique les SHA des deux binaires de la comparaison finale.
Les essais en concurrence avec des compilations, les sondes et les campagnes avec de fortes
variations de fréquence ne servent pas à chiffrer un gain reproductible.

| Candidat | Débit sur 1 924 jetons | Conditions et portée |
| --- | ---: | --- |
| Décodeur séquentiel A1 | 6,89 jetons/s | Une exécution avec sonde, sur batterie. Référence numérique |
| B1, sommes scalaires par tuiles | 53,68 jetons/s | Médiane sur batterie |
| B2, produits SIMD | 91,52 jetons/s | Médiane sur secteur en charge |
| B3a, produits hybrides | 182,75 jetons/s | Dérive de 187,70 à 158,71. Prototype retiré après une anomalie sur NaN |
| B4, MPP des experts et réductions en registres | 135,11 jetons/s | Médiane sur batterie, dérive |
| B5, projections partagées et transitions fusionnées | 127,24 jetons/s | Médiane sur secteur en charge |
| B6, vérification des formes et des segments | 139,80 jetons/s | [Série alternée avec B7a](cmp67/summary.txt) sur batterie |
| B7a, rotation de sortie intégrée | 141,01 jetons/s | [Même série](cmp67/summary.txt), 13,645 s. Écart de vitesse non concluant |

La réduction du pic de mémoire MLX de B7a est visible sur les trois paires après chauffe.
Le pic se situe à 3,693 Go contre 3,863 à 3,892 Go avec B6.
L'empreinte processus après génération reste voisine de 3,4 Go.
