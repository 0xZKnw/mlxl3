# Préfill Qwen4 P0 sur Apple M5

## Modèles et exécution

Point de départ [308ec3a0](https://github.com/HENK0O/mlxl3/commit/308ec3a0e8bd88d7be57f1bb747d4e25de5a7960) de la [PR #292](https://github.com/0xZKnw/mlxl3/pull/292). Les deux checkpoints, le tokenizer et l’oracle sont ceux du [protocole précédent](../trellis-q4-packed-20261211/reproduction.md#modèles-texte). Conserver le seul manifeste small K2 de Kindling d3642c1 pour EX et le conteneur Morrowmake 3.20 A8 4bdd26f pour FQ. Les répertoires sont séparés. Le SHA-256 du tableau de 67 584 valeurs de référence FITQ est `30fecf6b7788fe1b2e46d21c26e2772372178dc35d5e9824444a78dc9f5f7f34`.

Les deux bras du comparatif de vitesse partent du même moteur release et des mêmes poids. Le pilote accepte désormais `--baseline packed`. La comparaison historique reste disponible en mode `--baseline reference`.

| Comparaison | Bras | TRELLIS_Q4_REFERENCE | TRELLIS_Q4_P0 | Calcul |
|---|---|---:|---:|---|
| packed | A | 0 | 0 | #292 optimisé, groupes de quatre |
| packed | B | 0 | 1 | Nouvelles tuiles sur M5 |
| reference | A | 1 | 0 | Chemin scalaire de contrôle |
| reference | B | 0 | 0 | #292 optimisé |

Dans Trellis, sans surcharge, le nouveau chemin est actif pour les formes prises en charge sur M5. Fixer `TRELLIS_Q4_P0=0` avant le démarrage du processus permet de revenir à #292. Le mode référence conserve la priorité. Les hyperparamètres des checkpoints restent inchangés.

## Reproduire sur la machine physique

Utiliser Rust 1.100.0, MLX 0.32.2, Python 3.12 et tokenizers 0.23.1. Renseigner les chemins absolus EX, FQ, MLXL3_MLX_ROOT, DYLD_LIBRARY_PATH et TRELLIS_TEST_FITQ_ORACLE comme dans la [procédure de qualification des deux formats](../trellis-q4-packed-20261211/reproduction.md#vérifications-numériques). Réserver le GPU, garder un modèle à la fois et séparer compilation, vérifications et chronométrage.

```sh
set -eu
export MLXL3_QWEN4_PREFIX_STORE=0
export TRELLIS_Q4_REFERENCE=0 TRELLIS_Q4_P0=1
export TRELLIS_QWEN4_EXLR8_MODEL="$EX" TRELLIS_TEST_FITQ_MODEL="$FQ"
WORK=$(mktemp -d)
cargo test --locked --release --features mlx,chat --lib --bin mlxl3-rs --no-run
cargo build --locked --release --features mlx,chat --bin trellis
```

Affecter à TESTS et BINTESTS les chemins des exécutables unitaires affichés par Cargo pour la bibliothèque et le binaire, et à CLI celui de trellis. Exiger six tests physiques EXLR8, cinq FITQ puis deux tests de modèle par profil et par bras. Le test FITQ MPP nécessite au minimum macOS 26.4 sur M5.

```sh
TRELLIS_Q4_MODEL="$EX" "$TESTS" q4_route_segments_match qwen4_k2_ \
    exlr8_published_tiles q4_projection_rows_equal --ignored --test-threads=1 --nocapture
TRELLIS_Q4_MODEL="$FQ" "$TESTS" real_qwen4_routes_match_reference fitq_mpp_all_codes \
    original_basis_projections_and_lookup_rows published_fitq_vectors q4_projection_rows_equal \
    --ignored --test-threads=1 --nocapture

for profile in ex fq; do
    if [ "$profile" = ex ]; then MODEL="$EX"; else MODEL="$FQ"; fi
    for p0 in 0 1; do
        log="$WORK/$profile-$p0"
        MLXL3_QWEN4_TEST_MODEL="$MODEL" TRELLIS_Q4_P0=$p0 "$TESTS" \
            qwen4_moe::tests::ar_digest_for_cross_build_comparison \
            qwen4_moe::tests::batched_chunked_and_serial_prefill_agree \
            --ignored --exact --test-threads=1 --nocapture > "$log" 2>&1
        grep '2 passed; 0 failed; 0 ignored' "$log"
        sed -n 's/^.*AR-DIGEST /AR-DIGEST /p' "$log" > "$log.digest"
        test "$(grep -c 'logits_bytes=11919360 arrays=101' "$log.digest")" -eq 3
    done
    cmp "$WORK/$profile-0.digest" "$WORK/$profile-1.digest"
done
"$TESTS" --test-threads=1
"$BINTESTS" --test-threads=1
```

Pour la campagne publiée, le contrôle des empreintes utilise directement les journaux du binaire de test original de #292 en bras B. La commande ci-dessus permet de refaire le contrôle sur un seul binaire. Les empreintes de la bibliothèque standard Rust dépendent de la version et ne constituent pas une preuve d’identité sur tous les prompts. La parité du texte à elle seule ne garantit pas la parité des logits.

```sh
for phase in qualify time; do
    if [ "$phase" = qualify ]; then order=AB; n=128; else order=ABBABAAB; n=512; fi
    for profile in ex fq; do
        if [ "$profile" = ex ]; then MODEL="$EX"; else MODEL="$FQ"; fi
        python3 scripts/q4_packed_bridge.py --binary "$CLI" --model "$MODEL" \
            --out "$WORK/$phase-$profile" --mode "$phase" --baseline packed \
            --order "$order" --lengths "$n" --tokens 4
    done
done
```

La première série FITQ a traversé un changement d’alimentation. Pour vérifier le débit sur secteur de façon indépendante, le protocole a été repris une seule fois après stabilisation, avec exactement les mêmes paramètres et un répertoire de résultats distinct. Conserver les deux séries séparées.

```sh
python3 scripts/q4_packed_bridge.py --binary "$CLI" --model "$FQ" \
    --out "$WORK/stable-fq" --mode time --baseline packed \
    --order ABBABAAB --lengths 512 --tokens 4
```

Exiger un état complet, la parité, quatre paires entières pour la phase chronométrée, 512 tokens réellement évalués par requête et zéro token de préfixe réutilisé. Chaque processus est chauffé à la longueur cible, puis répond à un contrôle de 96 tokens avant la mesure. L’ouverture du modèle est chronométrée séparément. Trois étapes de décodage sont trop courtes pour quantifier un changement de vitesse de génération. Le ratio TFLOP/s équivalent reprend [le même décompte analytique](../trellis-q4-packed-20261211/reproduction.md#périmètre-du-calcul-utile) de 5 617 909 760 opérations utiles par token.

## Vérification des limites

- Kani 0.68.0, `cargo kani --lib --no-default-features --harness q4_segment_capacity_covers_every_expert`, puis `--harness q4_g32_prefill_tiles_cover_matrix_bounds`. Entrées i32 symboliques, segments d’experts 0 à 256 avec indices ordonnés et bornés, tailles positives ou rejetées. Capacité du plan et grilles 8 × 4, aucun débordement des indices de triplets. Les points de couverture incluent les queues, les entrées rejetées et les tailles extrêmes.
- CBMC 6.11.0 sur [les deux harnais ajoutés à la CI](../../../.github/workflows/kani.yml). Pour le lecteur K2, deux dispositions, 16 mots symboliques, toutes les fenêtres de paires, déroulage 17 avec assertions. Pour FITQ, placement de 1 024 quads et identité de restitution entière par pas à K ≤ 2 048, activation dans [−127, 127] et octet dans [0, 255]. Relancer en couverture seule avec `-DEXLR8_COVER --cover cover` ou `-DQ4_FITQ_COVER --cover cover` en retirant les assertions de déroulage uniquement pour ce second passage.
- Ces vérifications portent sur les fonctions CPU et les sous-ensembles entiers des en-têtes Metal partagés. La compilation Metal, le comportement des unités matricielles, les synchronisations, les arrondis et la génération complète restent couverts par des tests sur la machine physique.
