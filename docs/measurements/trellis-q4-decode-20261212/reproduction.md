# Trellis sur M5 · contrôle du décodage Qwen4
## Ce qui change par token

La référence est [P1 d4362eb2](https://github.com/HENK0O/mlxl3/commit/d4362eb29c031fb65dc99245f1d85d032f305bcc). Le même binaire local active le nouveau chemin avec `TRELLIS_Q4_DECODE=1` (par défaut sur les projections admissibles du M5) et reprend la voie P1 avec `0`. La sélection a lieu au démarrage. Les autres Mac et les formes inadmissibles gardent leur chemin. Les requêtes préremplies en plusieurs lignes conservent leurs kernels P1. Une projection d’une seule ligne peut également survenir au premier token ou à la fin d’un chunk.

- **EXLR8 K2.** Un groupe SIMD calcule quatre colonnes physiques adjacentes d’un expert. La fenêtre du treillis est réutilisable entre les quatre pas de 32 éléments d’un bloc. Le kernel récupère les valeurs MUL1 arrondies dans la table existante de 1 021 entrées. Aucun tri des huit routes ni stockage intermédiaire de poids décompressés.
- **EXLR8 Q8, FITQ compact et plain8.** Deux groupes SIMD se partagent un threadgroup. Dans chaque groupe, les 32 lanes parcourent K dans l’ordre P1 en partageant les activations entre quatre sorties, un principe aussi employé dans [le kernel QMV de MLX](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h#L588-L607). Pour FITQ compact, chaque lane décode quatre poids d’un coup et le shuffle retrouve l’octet d’origine pour chaque FMA. Les échelles, rotations, réductions et types de sortie restent les mêmes. Les experts A8 de FITQ utilisent déjà des quads et gardent leur kernel.
- Les microbenchmarks ont testé 1, 2 et 4 canaux par SIMD et 1, 2 et 4 SIMD par groupe sur neuf formes. Les 84 variantes ont été vérifiées par comparaison binaire à la projection d’origine avant mesure. [Mesures en µs](micro.json) sur activations synthétiques de graine 413, sept lots alternés de 16 appels (trois sur la tête). Par exemple, QKV T5 de taille 8 192 × 2 048 passe de 539 à 197,7 µs. Les gains combinés se lisent uniquement sur le bridge.

## D’où vient l’écart avec EXL3

On compare les fichiers réellement disponibles sur ce M5. Même architecture et même protocole de génération, poids et formats différents. Les chiffres ci-dessous viennent des dimensions et formats de stockage des en-têtes. Ils ne mesurent ni la RAM du processus ni le trafic DRAM.

| Checkpoint | Tête de vocabulaire, 248 320 × 2 048 | Huit experts actifs par couche, 40 couches |
|---|---:|---:|
| Kindling EXLR8 small K2 d3642c1 | Q8 groupes de 32 · 515,31 Mio | K2 · 240 Mio |
| Morrowmake FITQ 3.20 A8 4bdd26f | Plain8 · 485,47 Mio | 285,81–455,75 Mio |
| Mia EXL3 v2 12GB 9dbd9059 | MUL1 K6 · 364,23 Mio | K2 · 240 Mio |

La tête inclut les échelles et les signes stockés. Les experts ne comptent que les flux de poids gate/up/down, hors facteurs et expert partagé. Les bornes FITQ additionnent les tailles des huit plus petits ou plus grands experts de chacune des 40 couches. Pour générer un seul token, ces matrices ont peu d’occasions de réutiliser leurs poids. Il faudrait compenser le surcoût des formats par une exécution plus efficace ou amortir les lectures sur plusieurs tokens validés à la fois. Changer la quantification de la tête ou ajouter de la spéculation demanderait une qualification séparée.

## Reproduire sur M5

Apple M5 à 10 cœurs GPU et 24 Gio, macOS 27.3 26C60, MLX 0.32.2, Rust 1.100.0 et Python 3.12.16. Utiliser les [checkpoints et tokenizers de P1](../trellis-q4-packed-20261211/reproduction.md#modèles-texte) et le dossier Mia local. Les variables `EX`, `FQ`, `MIA` pointent vers ces répertoires. Configurer les chemins du MLX natif comme pour [P1](../trellis-q4-prefill-p1-20261212/reproduction.md). Un seul modèle est chargé à la fois et les constructions et preuves sont terminées avant les mesures.

```sh
cargo test --locked --release --features mlx,chat --lib --bin mlxl3-rs --no-run
cargo build --locked --release --features mlx,chat --bin trellis
export MLXL3_QWEN4_PREFIX_STORE=0
# Pour isoler G6 dans la version avec la nouvelle tête et les chargeurs directs.
export TRELLIS_Q4_HEAD=0
export TRELLIS_Q4_REFERENCE=0 TRELLIS_Q4_P0=1 TRELLIS_Q4_P1=1
export TRELLIS_QWEN4_EXLR8_MODEL="$EX" TRELLIS_TEST_FITQ_MODEL="$FQ"
# TESTS = exécutable de tests lib imprimé par Cargo.
# TRELLIS_TEST_FITQ_ORACLE = fichier de référence C99 et NumPy de P1.
TRELLIS_Q4_MODEL="$EX" "$TESTS" q4_route_segments_match qwen4_k2_ \
    exlr8_published_tiles q4_projection_rows_equal --ignored --test-threads=1 --nocapture
TRELLIS_Q4_MODEL="$FQ" "$TESTS" real_qwen4_routes_match_reference fitq_mpp_all_codes \
    original_basis_projections_and_lookup_rows published_fitq_vectors q4_projection_rows_equal \
    --ignored --test-threads=1 --nocapture
for model in "$EX" "$FQ"; do
    for mode in 0 1; do
        TRELLIS_Q4_DECODE="$mode" MLXL3_QWEN4_TEST_MODEL="$model" "$TESTS" \
            qwen4_moe::tests::ar_digest_for_cross_build_comparison \
            --exact --ignored --test-threads=1 --nocapture
    done
done
```

Comparer les trois lignes AR-DIGEST par modèle avant le chronométrage. La campagne utilise comme témoin les empreintes existantes de P1, issues de la même version de Rust. Chaque empreinte 64 bits couvre les logits à 24 étapes (11 919 360 octets) et 101 tableaux d’état à la fin du parcours. Les IDs sont comparés séparément. La qualification porte sur ces parcours et ne comprend aucune mesure de perplexité sur corpus.

```sh
out=$(mktemp -d)
for tag in ex fq mia; do
    case "$tag" in
      ex) model=$EX ;;
      fq) model=$FQ ;;
      mia) model=$MIA ;;
    esac
    python3 scripts/q4_packed_bridge.py --binary "$CLI" --model "$model" \
      --mode time --baseline p1 --order ABBA --repeat 2 --lengths 128 \
      --tokens 128 --out "$out/$tag"
done
```

La génération est gloutonne, sans spéculation ni réutilisation de prompt. Le pilote exclut la chauffe (8 sorties) et une question de contrôle. Chaque processus reçoit ensuite deux requêtes de code. Chaque paire reprend les mêmes textes dans les deux bras. Le total de 508 intervalles par bras vaut quatre réponses × (128 tokens générés − le premier). Le débit cumulé est 508 divisé par la somme des durées de décodage. Le chargement, l’évaluation du prompt et le premier token sont exclus. L’empreinte des tokens produite par le moteur, le texte et les tailles doivent coïncider par paire. Les prompts des deux paires sont distincts, le contenu demandé reste de même nature.

## Vérification locale

- Rust CPU sans fonctions par défaut, 719 réussis et 13 ignorés après reprise hors bac à sable de sept tests réseau local et système. Release MLX et chat, 1 006 réussis et 522 ignorés par défaut. Les sélections physiques sont comptées séparément. Format, Clippy strict sur les cibles modifiées et inventaire MLX conformes.
- Pytest du pilote, de l’inventaire et de l’orchestration Kani, 14 tests et 31 sous-tests réussis, 94 contrôles Linux ignorés sur Mac. Ruff conforme. CrossHair sur la sélection des bras uniquement.
- Kani 0.68.0 sur `q4_decode_covers_aligned_channels`, entrées i32 symboliques, 141 obligations et 4 couvertures. CBMC 6.11.0 sur les deux dispositions K2 et les neuf configurations denses du [workflow](../../../.github/workflows/kani.yml), 598 obligations et 37 couvertures. Bornes de déroulage 17 pour K2 et max(5, 1 + K/128) pour les projections denses. Deux mutations ont été détectées. Ces vérifications couvrent la géométrie et les indices. Le matériel, les opérations flottantes et la concurrence restent hors preuve.
