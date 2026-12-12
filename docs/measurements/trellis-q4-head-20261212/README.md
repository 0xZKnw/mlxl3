# Trellis · tête de vocabulaire et mémoire sur Qwen4-35B-A3B

## Débit de génération

Données du bridge du moteur sur M5. Le même binaire exécute les deux bras dans quatre processus en ordre ABBA. Chaque réponse compte 128 tokens générés pour 128 en entrée. Les temps de chargement, le prefill et le premier token sont exclus. Les textes, les empreintes des tokens et les motifs d'arrêt concordent au sein des paires.

### P1 après fusion de #293 et version finale, série H6

| Checkpoint | P1 en tok/s | Final en tok/s | Variation | Variations sur les quatre paires |
|---|---:|---:|---:|---|
| [EXLR8 K2](full-ex.json) | 8,49 | 16,76 | +97,5 % | +93,2 % / +91,5 % / +93,6 % / +112,1 % |
| [FITQ 3.20 A8](full-fq.json) | 9,27 | 16,03 | +72,9 % | +64,4 % / +58,6 % / +86,3 % / +82,8 % |

L'alimentation est passée de la batterie au secteur pendant le troisième processus FITQ H6. Le premier aller-retour, entièrement sur batterie, donne 9,86 → 15,92 tok/s (+61,5 % sur deux réponses par bras). Le gain observé sur les quatre réponses n'est pas une estimation stabilisée à alimentation constante. Le pic total du témoin FITQ varie de 17,09 à 19,60 Go, celui du candidat de 15,436 à 15,441 Go.

### Seulement la tête et les chargeurs, série H5

| Checkpoint | G6 en tok/s | Final en tok/s | Variation | Variations sur les quatre paires |
|---|---:|---:|---:|---|
| [EXLR8 K2](time-ex.json) | 17,99 | 18,50 | +2,8 % | -2,3 % / -6,4 % / +10,1 % / +8,4 % |
| [FITQ 3.20 A8](time-fq.json) | 14,33 | 15,05 | +5,0 % | +10,1 % / -8,0 % / +6,1 % / +12,8 % |
| [Mia EXL3 v2](time-mia.json) | 20,71 | 21,92 | +5,9 % | +20,8 % / +14,3 % / -2,1 % / -9,3 % |

Le chemin Mia EXL3 v2 est identique dans les deux bras. Son débit cumulé est de **21,30 tok/s** sur 1 016 intervalles (18,24 à 24,31 par réponse). Les écarts de débit liés à la tête et aux chargeurs restent inférieurs à la variation de 5,9 % entre les deux bras du témoin inchangé. Le résultat positif de la série H5 concerne le **pic mémoire**. Les trois checkpoints diffèrent par leurs poids et quantifications. Le classement vaut pour ces fichiers et ces requêtes.

| Série et modèle | A, tok/s par réponse | B, tok/s par réponse |
|---|---|---|
| H6 [EXLR8 K2](full-ex.json) | 8,77 / 8,78 / 8,27 / 8,18 | 16,94 / 16,82 / 16,01 / 17,34 |
| H6 [FITQ 3.20 A8](full-fq.json) | 9,61 / 10,12 / 8,87 / 8,64 | 15,79 / 16,05 / 16,52 / 15,79 |
| H5 [EXLR8 K2](time-ex.json) | 20,29 / 20,57 / 16,05 / 16,10 | 19,84 / 19,25 / 17,68 / 17,45 |
| H5 [FITQ 3.20 A8](time-fq.json) | 13,80 / 15,58 / 14,40 / 13,68 | 15,20 / 14,34 / 15,27 / 15,42 |
| H5 [Mia EXL3 v2](time-mia.json) | 18,24 / 19,41 / 21,87 / 24,31 | 22,04 / 22,19 / 21,42 / 22,06 |

Les deux campagnes ont 37/40 relevés sur batterie, charge 46 → 40 %, et 40/40 relevés sans alerte de température ni de performance. Le swap était actif. Le témoin EXLR8 H5 descend de 20,57 à 16,05 tok/s. Les résultats de la campagne initiale G6 ne se cumulent pas avec ceux-ci. Les mesures ne reproduisent pas une session longue dans l'app Desktop et ne permettent pas d'expliquer à elles seules le signalement à 4 tok/s.

## Mémoire du processus et mémoire MLX

Moyennes des deux processus de chaque bras, en Mo décimaux. Le pic est relevé d'abord à l'ouverture, puis sur toute la durée de vie jusqu'à la fin de la seconde réponse mesurée. Les trois dernières colonnes sont des instantanés après cette réponse.

| Bras A → B | Ouverture en s | Pic à l'ouverture | Pic total | Empreinte finale | MLX actif | Cache MLX |
|---|---:|---:|---:|---:|---:|---:|
| H5 [EXLR8 K2](time-ex.json) | 4,14 → 3,62 | 11509 → 10979 | 12118 → 11591 | 11038 → 11075 | 10802 → 10802 | 84 → 117 |
| H5 [FITQ 3.20 A8](time-fq.json) | 23,60 → 21,11 | 17830 → 14807 | 18293 → 15441 | 15132 → 14862 | 14561 → 14560 | 96 → 100 |
| H6 [EXLR8 K2](full-ex.json) | 4,22 → 4,10 | 11507 → 10981 | 12129 → 11592 | 11047 → 11075 | 10802 → 10802 | 84 → 117 |
| H6 [FITQ 3.20 A8](full-fq.json) | 27,24 → 20,54 | 18070 → 14805 | 18343 → 15438 | 14862 → 14863 | 14560 → 14560 | 99 → 101 |

- **EXLR8 H5** gagne 527 Mo de pic total. L'empreinte finale augmente d'environ 36 Mo, avec 33 Mo de cache MLX supplémentaires. Le pic des allocations MLX reste à 11,14 Go.
- **FITQ H5** gagne 2,85 Go de pic total, avec des baisses appariées de 2,13 et 3,57 Go. Les compteurs de relecture logique du swap du processus passent de 4,58 et 2,36 Go à zéro sur les deux exécutions optimisées. Le pic des allocations MLX reste à 15,15 Go. Les différences observées dépendent de la pression mémoire et de l'allocateur.
- Une fois le modèle chargé, les poids conservés sont les mêmes. Ces mesures n'établissent pas que le modèle tiendra dans une machine de moindre capacité.

## Modifications

- **G1 et G3** accélèrent les huit experts K2 et les projections denses à une ligne. Le [rapport de génération](../trellis-q4-decode-20261212/README.md) et les [détails des kernels](../trellis-q4-decode-20261212/reproduction.md) décrivent la première série. Les chiffres ci-dessous mesurent aussi la combinaison complète avec les poids d'origine.
- **H3** conserve les 248 320 lignes du vocabulaire et leur ordre de calcul. Pour une activation FP16 de 2 048 éléments sur le chemin M5, le kernel écrit les logits FP16 directement. FITQ plain8 applique l'échelle de ligne en FP32 avant cet arrondi, uniquement avec unité 1 et sans rotation de sortie. Aucun raccourci de sélection ni nouvelle quantification. Le calcul évite au minimum un tableau intermédiaire de 993 280 octets par projection. Ce volume théorique ne prédit pas l'évolution du pic mémoire.
- **R1** lit les codes et échelles Q8 dans leur allocation MLX définitive. Pour EXLR8, les copies nécessaires à la validation passent de la tête entière (515,31 Mio) à 3 840 lignes au plus par tranche (7,97 Mio). Le chargeur conserve les contrôles XXH64 par bloc de 128 lignes, rejette les codes interdits et vérifie les échelles FP16.
- **R2** calcule les plages de destination des 256 experts FITQ puis lit les flux dans leur banque MLX définitive. Les plages sont vérifiées avant lecture. Le tableau est initialisé à zéro et les lectures sont synchrones. Les poids conservés après chargement ont la même taille.

## Qualité et vérifications

Sur chaque checkpoint, les 993 280 valeurs FP16 de la tête coïncident bit à bit avec G3 sur quatre entrées. Les 17 contrôles physiques explicites passent. Ils incluent la corruption de la dernière tranche Q8, la lecture de plages FITQ non contiguës, une troncature, les projections et les routes avec oracles indépendants. Pour chaque prompt de 37, 600 et 2 600 tokens, les 24 IDs générés et les empreintes des logits (11 919 360 octets) et de 101 tableaux d'état finaux correspondent à G6. Comparaison exacte sur ces entrées, sans mesure de perplexité ni d'équivalence générale des checkpoints. [Preuves de test et SHA-256](checks.json).

- Rust sans fonctions par défaut, 722 réussis et 13 ignorés. Release avec MLX et chat, 894 tests de bibliothèque et 115 du CLI réussis, 504 et 21 ignorés par défaut. Les tests physiques sont comptés séparément. Format Rust, Clippy strict avec MLX et chat et inventaire MLX de 334 fichiers conformes. Avertissement de compatibilité future de la dépendance block 0.1.6.
- Pilote, inventaire et CI Kani, 16 tests et 57 sous-tests Python réussis, 94 contrôles Linux ignorés sur Mac. Ruff conforme. Sélection des deux bras pour six modes vérifiée sur les 12 cas et par CrossHair après augmentation du budget.
- Kani 0.68.0 sur les deux nouveaux harnais, 204 obligations et 7 couvertures. Découpage Q8 pour K = 2 048, début valide multiple de 128 et hauteur i32, et étendues de banque FITQ sur des tailles usize et offsets u64 symboliques. CBMC sur les neuf configurations denses du [workflow](../../../.github/workflows/kani.yml), 521 obligations et 27 couvertures, déroulage max(5, 1 + K/128). Une mutation de l'indice de l'échelle FITQ provoque l'échec attendu. Ces contrôles portent sur les dimensions et indices, ils ne prouvent ni les arrondis Metal ni les entrées/sorties réelles.

## Résultats isolés et pistes écartées

Avec les vraies têtes, la médiane de huit lots passe de 5,056 à 4,994 ms en EXLR8 et de 4,511 à 4,429 ms en FITQ. H3 n'est plus rapide que dans 4/8 puis 3/8 lots. **Aucun gain de vitesse isolé établi.** À 4–5 ms par projection, même la suppression de toute la tête n'expliquerait pas à elle seule l'écart de la première série G6 avec EXL3. [Taille des poids et experts actifs](../trellis-q4-decode-20261212/reproduction.md#doù-vient-lécart-avec-exl3).

Les [séries synthétiques](micro.json) incluent les essais écartés. H1 et H2 mesurent en ms 13 puis 18 variantes par format, graine 411, huit lots alternés de trois appels, après égalité binaire avec G3. Les paramètres c, t, u indiquent le groupement des sorties, les groupes SIMD et le déroulage. H2 c0 garde les octets d'origine. Le réarrangement des octets de quatre sorties adjacentes n'a pas justifié une transposition au chargement. E4 explore en µs dix configurations d'experts par direction, graine 92162, six lots alternés de huit appels. Aucune amélioration sur gate/up et 101,29 → 95,76 µs au mieux sur down. La variante E4 est écartée. Les scripts temporaires et sources de ces prototypes ne font pas partie du moteur.

## Reproduire sur Apple M5

Machine de test de 24 Gio, GPU 10 cœurs, macOS 27.3 26C60, MLX 0.32.2, Rust 1.100.0 et Python 3.12.16. Utiliser les [checkpoints et les références numériques de G6](../trellis-q4-decode-20261212/reproduction.md#reproduire-sur-m5). Préparer `EX`, `FQ`, `MIA` et `TRELLIS_TEST_FITQ_ORACLE`. Un seul modèle en mémoire, hors compilation et vérification formelle.

```sh
cargo test --locked --release --features mlx,chat --lib --bin mlxl3-rs --no-run
cargo build --locked --release --features mlx,chat --bin trellis
# TESTS désigne l'exécutable lib imprimé par Cargo, CLI celui de trellis.
export MLXL3_QWEN4_PREFIX_STORE=0 TRELLIS_Q4_REFERENCE=0
export TRELLIS_Q4_P0=1 TRELLIS_Q4_P1=1 TRELLIS_Q4_DECODE=1 TRELLIS_Q4_HEAD=1
export TRELLIS_QWEN4_EXLR8_MODEL="$EX" TRELLIS_TEST_FITQ_MODEL="$FQ"
TRELLIS_Q4_MODEL="$EX" "$TESTS" q8_head_direct_verifies q4_full_head_preserves \
  q4_route_segments_match qwen4_k2_ exlr8_published_tiles q4_projection_rows_equal \
  --ignored --test-threads=1 --nocapture
TRELLIS_Q4_MODEL="$FQ" "$TESTS" fitq_stream_bank_reads q4_full_head_preserves \
  real_qwen4_routes_match_reference fitq_mpp_all_codes original_basis_projections_and_lookup_rows \
  published_fitq_vectors q4_projection_rows_equal --ignored --test-threads=1 --nocapture
for model in "$EX" "$FQ"; do
  for mode in 0 1; do
    TRELLIS_Q4_HEAD="$mode" MLXL3_QWEN4_TEST_MODEL="$model" "$TESTS" \
      qwen4_moe::tests::ar_digest_for_cross_build_comparison \
      --exact --ignored --test-threads=1 --nocapture
  done
done
```

Comparer les trois lignes AR-DIGEST par modèle avant le chronométrage. La campagne utilise comme témoin les empreintes existantes de G6. La tête est aussi vérifiée sur quatre entrées déterministes distinctes. Le test exige une exécution réelle de la branche fusionnée et une sortie FP16 de forme 1 × 248 320 comparée bit à bit à G3. Les médianes de temps isolé correspondent ensuite à huit lots de quatre appels alternés, synchronisés à chaque sortie.

```sh
out=$(mktemp -d)
for baseline in gen full; do
  for tag in ex fq mia; do
    case "$tag" in
      ex) model=$EX ;;
      fq) model=$FQ ;;
      mia) [ "$baseline" = gen ] || continue
           model=$MIA ;;
    esac
    python3 scripts/q4_packed_bridge.py --binary "$CLI" --model "$model" \
      --mode time --baseline "$baseline" --order ABBA --repeat 2 \
      --lengths 128 --tokens 128 --out "$out/$baseline-$tag"
  done
done
```

Pour isoler la dernière modification, `--baseline gen` fixe `TRELLIS_Q4_DECODE=1` et commute `TRELLIS_Q4_HEAD` entre 0 et 1. Pour mesurer la PR complète, `--baseline full` commute les deux variables ensemble. Les régler toutes deux à 0 avant le démarrage rétablit le chemin de P1. Laisser P0 et P1 actifs. Les mêmes indicateurs sur Mia EXL3 ne changent aucun kernel.

Chaque processus reçoit une chauffe de 8 sorties et une question de contrôle, puis deux prompts de code de 128 tokens chacun. Génération gloutonne sans spéculation ni réutilisation de prompt. Le débit cumulé de chaque bras vaut 508 divisé par la somme des durées de décodage de ses quatre réponses de 128 tokens. Le premier token de chaque réponse est exclu. Les quatre paires utilisent les mêmes requêtes et aucune sortie lente n'est retranchée.

Les rapports publics conservent les temps, les compteurs en octets, les options et les empreintes du texte, des tokens, du tokenizer, du binaire et du rapport brut. Les comparaisons mémoire utilisent deux processus par bras. Le pic historique est le maximum atteint depuis la création du processus jusqu'au relevé. L'empreinte courante inclut d'autres allocations que les poids MLX. Ni la taille du cache MLX ni les octets logiques compressés ou relus depuis le swap ne s'additionnent à l'empreinte.
