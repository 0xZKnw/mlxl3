# Reproduire les essais P1 du préfill sur M5

## Référence et environnement

Le témoin est le [commit P0 472bd2c3](https://github.com/HENK0O/mlxl3/commit/472bd2c378454798a96a0e4557e729f34a70d323) de la [PR #293](https://github.com/0xZKnw/mlxl3/pull/293). Les deux modèles texte sont décrits dans [la procédure des checkpoints](../trellis-q4-packed-20261211/reproduction.md#modèles-texte). Conserver le tokenizer de compatibilité et le même template. Utiliser uniquement le profil small K2 de Kindling d3642c1 pour EXLR8 et le conteneur Morrowmake 3.20 A8 4bdd26f pour FITQ. Le contrôle utilise le [même oracle FITQ C99 et NumPy](../trellis-q4-packed-20261211/reproduction.md#vérifications-numériques).

Apple M5 à 10 cœurs GPU et 24 Gio de RAM, macOS 27.3 (26C60), Rust 1.100.0, MLX 0.32.2, Python 3.12.16, tokenizers 0.23.1 et NumPy 2.5.2. Définir EX, FQ, TRELLIS_TEST_FITQ_ORACLE, MLXL3_MLX_ROOT et DYLD_LIBRARY_PATH avec les chemins locaux. Compiler avant les mesures. Les SHA-256 du moteur, des exécutables de test, des fichiers modifiés et des journaux de comparaison figurent dans [checks.json](checks.json).

```sh
set -eu
WORK=$(mktemp -d)
export MLXL3_QWEN4_PREFIX_STORE=0
export TRELLIS_Q4_REFERENCE=0 TRELLIS_Q4_P0=1 TRELLIS_Q4_P1=1
export TRELLIS_QWEN4_EXLR8_MODEL="$EX" TRELLIS_TEST_FITQ_MODEL="$FQ"
cargo test --locked --release --features mlx,chat --lib --bin mlxl3-rs --no-run
cargo build --locked --release --features mlx,chat --bin trellis
```

Le choix des kernels est fixé au démarrage du processus. Donner à CLI le chemin du binaire trellis et à TESTS celui de la bibliothèque de tests affiché par Cargo. Le pilote force les trois variables du tableau, y compris si elles existent dans l’environnement parent.

| `--baseline` | Bras A (REFERENCE / P0 / P1) | Bras B (REFERENCE / P0 / P1) |
|---|---|---|
| reference | 1 / 0 / 0 | 0 / 0 / 0 |
| packed | 0 / 0 / 0 | 0 / 1 / 0 |
| p0 | 0 / 1 / 0 | 0 / 1 / 1 |

## Correction avant vitesse

```sh
TRELLIS_Q4_MODEL="$EX" "$TESTS" q4_route_segments_match qwen4_k2_ \
    exlr8_published_tiles q4_projection_rows_equal --ignored --test-threads=1 --nocapture
TRELLIS_Q4_MODEL="$FQ" "$TESTS" real_qwen4_routes_match_reference fitq_mpp_all_codes \
    original_basis_projections_and_lookup_rows published_fitq_vectors q4_projection_rows_equal \
    --ignored --test-threads=1 --nocapture

for profile in ex fq; do
    if [ "$profile" = ex ]; then MODEL="$EX"; else MODEL="$FQ"; fi
    for p1 in 0 1; do
        log="$WORK/$profile-$p1"
        MLXL3_QWEN4_TEST_MODEL="$MODEL" TRELLIS_Q4_P1=$p1 "$TESTS" \
            qwen4_moe::tests::ar_digest_for_cross_build_comparison \
            qwen4_moe::tests::batched_chunked_and_serial_prefill_agree \
            --ignored --exact --test-threads=1 --nocapture > "$log" 2>&1
        grep '2 passed; 0 failed; 0 ignored' "$log"
        sed -n 's/^.*AR-DIGEST /AR-DIGEST /p' "$log" > "$log.digest"
        test "$(grep -c 'logits_bytes=11919360 arrays=101' "$log.digest")" -eq 3
    done
    cmp "$WORK/$profile-0.digest" "$WORK/$profile-1.digest"
done
```

Exiger six tests physiques pour EXLR8 et cinq pour FITQ. Pour les résultats publiés, le contrôle des trois empreintes par profil s’appuie sur les traces des tests du commit P0 conservées sur le même M5 et la même version de Rust. Le script ci-dessus permet une vérification complémentaire dans un seul build. Les 64 bits de chaque empreinte résultent du hachage des octets des logits et de l’état final et dépendent de la version de Rust.

## Campagne de mesure

```sh
for phase in check time steady; do
    case "$phase" in
        check) mode=qualify; order=AB;       n=128; repeat=1 ;;
        time) mode=time;    order=ABBABAAB; n=512; repeat=1 ;;
        steady) mode=qualify; order=AB;     n=512; repeat=6 ;;
    esac
    for profile in ex fq; do
        if [ "$profile" = ex ]; then MODEL="$EX"; else MODEL="$FQ"; fi
        python3 scripts/q4_packed_bridge.py --binary "$CLI" --model "$MODEL" \
            --mode "$mode" --baseline p0 --order "$order" --lengths "$n" \
            --tokens 4 --repeat "$repeat" --out "$WORK/$phase-$profile"
    done
done
```

Les requêtes sont séquentielles, avec un seul modèle chargé et sans compilation ni preuve en parallèle. Chaque processus est chauffé à la longueur cible, puis répond au contrôle de 96 tokens. Le pilote vérifie le protocole, les sorties et les IDs reconstruits à partir du texte et du hachage renvoyé. Sur chaque rapport, contrôler le statut complet, la parité, les drapeaux effectifs, les tailles réellement évaluées, zéro token de préfixe réutilisé et quatre tokens gloutons par requête cible. En série prolongée, vérifier six empreintes de prompts distinctes par bras. Les relevés d’alimentation et de pagination sont conservés avant et après chaque passage. Les traces publiques omettent les chemins locaux et conservent le SHA-256 des rapports d’origine.

## Deux versions successives

Les mesures initiales D2 + E3a correspondent à **cli2**. La dernière version **cli3** modifie uniquement le masque de la boucle interne du kernel EXLR8. Les noms sans chiffre désignent les données initiales. Le suffixe 3 indique une exécution avec cli3. Comparer les relevés des deux exécutables uniquement à leur témoin P0 respectif, avec la même valeur de `--repeat`. Les fichiers SHA des deux binaires sont fournis dans [checks.json](checks.json).

## Vérification bornée

- Kani 0.68.0, `cargo kani --lib --no-default-features --harness q4_vectors_fit_projection_budget`. Sur les trois tailles i32 symboliques, les formes acceptées doivent couvrir des groupes complets et respecter les budgets de 16 Mio pour les poids temporaires et 8 388 608 éléments d’activation.
- CBMC 6.11.0, [options et triplets en CI](../../../.github/workflows/kani.yml). Le [lecteur EXLR8](../../../native/tests/q4_exlr8_pair_proof.cpp) couvre les deux dispositions pour une tuile de 512 bits symboliques, déroulage 17. Le [placement des quads](../../../native/tests/q4_fitq_expand_proof.cpp) inclut le vrai corps du shader sur les sept triplets de la CI, avec mot décompressé arbitraire et déroulage 5. Conserver les assertions de déroulage. Pour la couverture séparée, remplacer les contrôles de sûreté par `-DEXLR8_COVER --cover cover` ou `-DQ4_EXPAND_COVER --cover cover`.
- Les preuves excluent l’exécution concurrente, les barrières GPU, les FMA et le codec FITQ lui-même. Les limites de mémoire ci-dessus portent sur une projection et n’imposent aucun plafond sur le pic du modèle.
