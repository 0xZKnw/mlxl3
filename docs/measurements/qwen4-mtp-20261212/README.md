# Qwen4-35B-A3B · allocation différée des embeddings MTP

12 décembre 2026 · Q4-MTP-20261212-F

**MTP1 évite la table compacte de 311 Mio.** La première chaîne multi-niveau la construit et la conserve pour les appels suivants. Le bénéfice mémoire disparaît donc si une même tête repasse de MTP2 ou MTP3 à MTP1.

## Mesures sur M5

| MTP1 · base → PR | [ABBA](bench.tsv) | [BAAB](reverse.tsv) |
|---|---:|---:|
| Chargement de la tête | 1,378 → 0,894 s | 1,831 → 0,978 s |
| Actif MLX après chauffe | 11 229,6 → 10 903,5 Mo | 11 229,6 → 10 903,5 Mo |
| Empreinte du processus après chauffe | 12 278,8 → 11 309,7 Mo | 12 271,8 → 11 290,2 Mo |
| Décodage glouton | 22,62 → 21,56 jetons/s | 18,09 → 19,43 jetons/s |
| Décodage avec tirage | 22,57 → 20,93 jetons/s | 17,63 → 19,05 jetons/s |

**Le débit ne permet pas de trancher.** Dans la série ABBA, la PR perd 4,68 % en glouton et 7,25 % avec tirage. Les deux passages de la PR diffèrent de 16,73 % et 21,92 %. En BAAB, la comparaison s’inverse et le débit glouton de la base varie de 21,33 %. Les deux séries restent séparées. La réduction de mémoire et du temps de chargement se retrouve dans les deux ordres. Le chargement de la tête va de 0,813 à 1,144 s sur la PR et de 1,365 à 1,908 s sur la base.

Les 40 réponses des deux séries concordent. Chaque paire de prompts donne 61 acceptations sur 96 propositions en glouton et 60 sur 96 en tirage. Mac sur batterie, de 35 à 34 % puis de 30 à 29 %, sans alerte thermique signalée. Aucune autre inférence ou compilation détectée sur les 88 puis 99 relevés à une seconde d’intervalle. La première tentative BAAB a été interrompue en chauffe dès identification d’un autre moteur accédant au modèle. Aucune réponse terminée, aucun temps retenu. La reprise a vérifié la disponibilité des fichiers du modèle et étendu le suivi des processus. Les charges brèves entre deux relevés peuvent échapper à la surveillance.

Sur les 64 sorties de la qualification, le premier MTP1 passe de 11 234 885 360 à 10 908 761 456 octets actifs MLX. Au retour depuis MTP2, on relève 11 234 901 360 et 11 234 868 776 octets. L’économie se limite donc à la période précédant la première chaîne à plusieurs niveaux.

## Correction

Les [70 réponses de qualification](check.tsv) concordent sur le prompt code de 56 jetons. Chaque moteur exécute les budgets 1, 2, 3, 17 et 64, dans l’ordre AR, MTP1, MTP2, MTP1, MTP3 en glouton puis MTP1 et MTP2 en tirage. Identité entre les binaires sur les empreintes des jetons, le texte, l’historique et les compteurs d’acceptation, histogrammes inclus. Les sorties gloutonnes concordent aussi avec le décodage AR. Pour le tirage, la comparaison porte sur les mêmes profondeurs et graines. Les fichiers TSV conservent les métriques par requête et les empreintes. Le pilote écrit les échanges complets dans son répertoire de sortie local.

La suite release avec `mlx,chat` donne 893 réussites et 503 tests ignorés pour la bibliothèque, 115 réussites et 21 ignorés pour la CLI. Les trois contrôles physiques sélectionnés à part sur le M5 ont réussi.

- Sur 128 jetons puis des largeurs 1, 1, 2, 1 et 3, absence puis présence de la table, propositions identiques à la chaîne qui relit les lignes depuis l’hôte, cache identique octet par octet. Contrôle de finitude, de forme, de trois lignes directement relues, des erreurs et de la libération de la table.
- Sur 72 combinaisons de préfixes (512 et 2 560), décalages et longueurs conservées, parité avec le décodage séquentiel. Logits finis de même forme, octets des logits, des états et de la continuation identiques.
- À la reprise d’un préfixe de 1 024 jetons sur 1 400, mêmes logits et 41 jetons MTP2 identiques au traitement à froid.

### Microbenchmark de tirage

Avec deux lignes synthétiques de 248 320 scores et des pénalités neutres, les 24 graines d’échauffement donnent les mêmes résultats et états aléatoires (18 acceptations). Quatre blocs de 24 cycles par variante. Le chemin par copies et le nouveau chemin prennent respectivement 703,31 et 657,33 µs par cycle en moyenne. La première moitié ABBA passe de 692,67 à 595,72 µs, la seconde BAAB de 713,94 à 718,94 µs. L’inversion du résultat dans la seconde moitié empêche de conclure à un gain stable. Cette mesure exclut le modèle, la normalisation MLX et les transferts.

## Changement et portée

Avec le vocabulaire compact et les embeddings lus à la demande, le premier niveau lit directement l’ancre. Seuls les niveaux suivants utilisent le tableau BF16 de 79 616 × 2 048 éléments (326 107 136 octets). [La tête](../../../native/src/qwen4_moe/mtp.rs) attend donc le premier appel de largeur effective supérieure à 1. Les budgets de sortie et de contexte comptent dans le choix de largeur. La table reste en mémoire après une remise à zéro ou un retour à MTP1. Le passage à la projection complète la libère. Un chargement échoué ne publie aucune table partielle. Pour MTP2 et MTP3, cela reporte le coût au premier décodage qui nécessite la table. Le temps de chargement de tête seul ne mesure donc pas le coût total de ces deux modes.

Pour le [tirage sur vocabulaire complet](../../../native/src/sampling.rs), les deux boucles d’acceptation parcourent des lignes consécutives du tampon de log-probabilités et s’arrêtent au premier rejet. Les pénalités s’appliquent en place une fois par ligne visitée. Le vecteur de candidats sert à nouveau pour la ligne suivante, avec le même type, le même ordre initial, la même sélection et les mêmes tirages. Les autres familles passant par ces deux fonctions en bénéficient aussi. Le décodage glouton sans pénalités et la lecture top-k optionnelle suivent leurs chemins habituels. Aucun changement de poids, de profondeur par défaut ou de règle d’acceptation.

## Reproduction

Base A `839a523805b84d194331d0d4a7f5d4e8c824717b` exportée par `git archive`. B comprend cette base avec les trois sources Rust de la PR. Aucun autre développement local intégré. [Empreintes des sources, exécutables et poids](sources.sha256). Trellis 2.0.65, rustc 1.100.0, MLX 0.32.2, macOS 27.3, Apple M5 et 24 Go de mémoire unifiée. [Mia Qwen4-35B-A3B EXL3 v2 12GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB/tree/9dbd905998147feb5f9ffb3bb1f794cbd6d842a1), projection compacte Q4 affine par groupes de 64 déjà préparée. Les processus sont neufs, le cache de fichiers macOS n’est pas purgé.

Dans chaque arbre, avec les dépendances disponibles et MLX configuré, compiler l’exécutable et conserver sa copie A ou B. Pour les tests de B, utiliser le chemin de la bibliothèque de tests imprimé par Cargo comme `LIB`. Lancer chaque contrôle GPU seul, sans compilation ou autre inférence.

```sh
cargo build --offline --locked --release --no-default-features --features mlx,chat --bin trellis
cargo test --offline --locked --release --no-default-features --features mlx,chat --lib --bin mlxl3-rs --no-run
export MLXL3_QWEN4_TEST_MODEL="$MODEL"
export MLXL3_QWEN4_PREFIX_STORE=0 MLXL3_QWEN4_MTP_EVICT=1 MLXL3_QWEN4_MTP_COMPACT=1
export MLXL3_MTP_LOOKUP=0 MLXL3_MTP_ADAPTIVE=0
for name in qwen4_moe::mtp::tests::lazy_chain_matches_host_and_preserves_cache \
  qwen4_moe::tests::verify_rows_match_serial_decode \
  qwen4_moe::tests::mtp_prefix_resume_matches_cold_prefill \
  sampling::tests::verification_rows_mtp1_timing
do
  "$LIB" --exact "$name" --ignored --nocapture --test-threads=1 || exit 1
done
OUT="$(mktemp -d)"
for phase in check bench
do
  python3 benchmarks/qwen4_mtp_compare.py --phase "$phase" --timeout 180 \
    --baseline "$A" --candidate "$B" --model "$MODEL" --out "$OUT/$phase" || exit 1
done
```

Pour vérifier la dérive, une deuxième série inverse les binaires (`--baseline "$B" --candidate "$A"`). Les tableaux et fichiers TSV de ce rapport gardent A pour la base et B pour la PR dans les deux ordres. Dans le JSON de la deuxième série, A désigne la PR et B la base.

Le [pilote](../../../benchmarks/qwen4_mtp_compare.py) lance A puis B pour la qualification, puis ABBA pour la mesure. Contexte 4 096, sans réutilisation de préfixe. Chaque lancement chronométré commence par 8 jetons de chauffe MTP1, puis 80 jetons sur chacun des prompts français et code (57 et 56 jetons), en glouton et avec tirage T1, k20, p0,95, graine 20261212, pénalités neutres. Les deux derniers lancements inversent l’ordre des quatre requêtes. Le débit par moteur et par politique divise les 316 intervalles hors premier jeton par la somme de leurs durées. Le chargement de tête vient de `draft_load_seconds` à la première requête. La mémoire active MLX et l’empreinte du processus sont lues après la chauffe. L’empreinte du processus couvre aussi les pages de poids et l’allocateur. Seule la taille du tableau évité est directement attribuable à cette allocation.

## Contrôles CPU et limites

- `cargo test --locked --offline --no-default-features --features chat` donne 952 réussites, 26 ignorés. Les tests de tirage comparent résultat et état aléatoire sur 1 024 combinaisons par rapport à la vérification par copies. Les tests de cache couvrent les erreurs et la reprise. Les deux mutations sur le même code dans l’essai E (charger dès la largeur 1, sauter une ligne) ont été détectées. Format et Clippy strict sur toutes les cibles pour `chat`, `mlx,chat` et `direct-metal,chat` passent. Cargo signale l’incompatibilité future du crate `block 0.1.6`.
- Kani 0.68.0 avec CBMC 6.11.0, `timeout 220 cargo kani --lib --no-default-features --harness NOM` pour chaque [harnais](checks.txt). Budgets usize et états symboliques, profondeurs 1 à 3, déroulage 6. Préfixes gloutons jusqu’à 7, déroulage 9. Lignes sur 0 à 16 éléments, tailles et indices u8, dépassements usize explicites. Aucun échec sur 1 041 contrôles, 27 couvertures sur 27, six obligations internes de la bibliothèque standard inatteignables. Alertes `caller_location` et `foreign function` hors chemins atteints. Échec de suppression des symboles optionnels par `rust-objcopy` faute de libLLVM, suivi des vérifications terminées. Aucune preuve du GPU, du générateur aléatoire ou de la concurrence.
- Le [simulateur de bridge](../../../tests/test_qwen4_mtp_compare.py) exerce les divergences, les réponses malformées, les processus silencieux ou interrompus et 2 580 cas de budgets de 1 à 10. Cinq contrats de comptage confirmés par CrossHair 0.0.101 sur entiers symboliques avec `crosshair check benchmarks.qwen4_mtp_compare.valid_cycles --analysis_kind=PEP316 --report_all --per_condition_timeout 12 --per_path_timeout 3`. Recherche limitée à cette fonction. `scripts/check-python-tools.sh` passe (153 tests dans sa sélection finale). Sélection complémentaire pytest de 61 tests et 42 sous-tests réussis. Les deux sélections se recouvrent et ignorent les 94 cas propres au runner Linux.
