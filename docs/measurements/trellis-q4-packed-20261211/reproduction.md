# Trellis sur M5 · reproduction du préfill Qwen4-35B-A3B

## Modèles texte

Utiliser deux répertoires isolés. Les poids restent dans leur format de publication. Les téléchargements Hub automatiques, la vision, la spéculation et les autres variantes de quantification sont hors du périmètre de cette campagne. Le chargeur Qwen4 s'utilise avec le chemin du répertoire local.

- [Kindling K2, branche small](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/tree/d3642c1435a1e1c5e685a44bdb01bc6bf125c853). Garder config.json, generation_config.json, tiktoken.model, tokenizer_config.json, les trois fichiers de tokenizer-compat, dense/exlr8-{dense,vocab}.safetensors, les paires experts/exlr8-layer-NNN.{index,k2}.safetensors pour NNN de 000 à 039, manifests/exlr8-manifest-k2.safetensors et ple/exlr8-ple-L001.{bin,json}. Vérifier ces 92 fichiers avec le SHA256SUMS de la révision. Le dossier doit contenir un seul manifeste. Le set de calibration accepté est `bcad26f975881afb9e438126cd3b5e1391ce5234f37d795a91529f7975149771`. Éviter les mélanges de révisions, cet identifiant seul ne certifie pas tous les fichiers.
- [Morrowmake FITQ 3.20](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake/tree/4bdd26fe2066521c139e0e34a1912bef1f0fc544). Utiliser l'unique conteneur .fitq de 36 214 632 832 octets et les fichiers de données de la même révision, en conservant les configurations natives et tiktoken.model à la racine. SHA-256 du conteneur `cfd786e8c5b392473972c3a672526ef655b164e72db4917b8d7cb0e4fcdeb55f`. Ajouter le dossier tokenizer-compat du profil précédent dans ce répertoire FITQ. Aucune exécution de code du checkpoint. La validation intégrale des données précède les requêtes. Le chargement peut donc durer plusieurs dizaines de secondes.
- Les deux fichiers tiktoken.model correspondent à `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`. Le SHA-256 de tokenizer-compat/tokenizer.json vaut `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`. Pour les deux essais, Trellis charge ce tokenizer et le template du même répertoire.

## Vérifications numériques

Sur un Mac physique équipé de MLX 0.32.2, définir EX et FQ avec les chemins absolus, FORMAT avec le chemin de FORMAT.md de [Morrowmake/fitq](https://github.com/Morrowmake/fitq/blob/e9345aa0eb32417684a2c4587391b930c97ac072/FORMAT.md) à la révision e9345aa0. Le script contrôle le SHA-256 du code C99 normatif avant compilation. Utiliser Python 3.12 avec NumPy et tokenizers 0.23.1. Configurer MLXL3_MLX_ROOT et DYLD_LIBRARY_PATH suivant le build natif. Séparer les compilations des contrôles physiques et réserver un seul modèle à la fois au GPU.

```sh
export MLXL3_QWEN4_PREFIX_STORE=0
export TRELLIS_QWEN4_EXLR8_MODEL="$EX" TRELLIS_TEST_FITQ_MODEL="$FQ"
WORK=$(mktemp -d)
export TRELLIS_TEST_FITQ_ORACLE="$WORK/fitq-route-reference.f32"
python3 native/tests/fitq_expert_oracle.py "$FQ"/*.fitq "$FORMAT" "$TRELLIS_TEST_FITQ_ORACLE"
shasum -a 256 "$TRELLIS_TEST_FITQ_ORACLE"
cargo build --locked --release --features mlx,chat --bin trellis
cargo test --locked --release --features mlx,chat --lib --no-run
```

Le SHA-256 des 67 584 valeurs de la référence FITQ est `30fecf6b7788fe1b2e46d21c26e2772372178dc35d5e9824444a78dc9f5f7f34`. Définir TESTS avec le chemin de l'exécutable unitaire affiché par Cargo et CLI avec le chemin absolu du binaire trellis de la même compilation.

```sh
set -eu
export TRELLIS_Q4_REFERENCE=0
TRELLIS_Q4_MODEL="$EX" "$TESTS" qwen4_k2_ q4_projection_rows_equal_scalar exlr8_published_tiles --ignored --test-threads=1 --nocapture
TRELLIS_Q4_MODEL="$FQ" "$TESTS" real_qwen4_routes_match_reference q4_projection_rows_equal_scalar published_fitq_vectors original_basis_projections_and_lookup_rows --ignored --test-threads=1 --nocapture
```

Exiger quatre tests réussis par modèle. Comparer ensuite chaque modèle à sa propre référence. Les tests de logits existants utilisent une variable historique dont le nom est conservé dans les commandes. Exiger une ligne AR-DIGEST par longueur avec tailles non nulles et 24 IDs par ligne. Le hachage de la bibliothèque standard sert à comparer deux exécutions du même binaire. Il n'est pas stable entre versions de Rust.

```sh
for profile in ex fq; do
    if [ "$profile" = ex ]; then MODEL="$EX"; else MODEL="$FQ"; fi
    export MLXL3_QWEN4_TEST_MODEL="$MODEL"
    "$TESTS" batched_chunked_and_serial_prefill_agree --ignored --test-threads=1 --nocapture
    for reference in 0 1; do
        out="$WORK/$profile-$reference"
        TRELLIS_Q4_REFERENCE=$reference "$TESTS" ar_digest_for_cross_build_comparison \
            --ignored --test-threads=1 --nocapture > "$out.log" 2>&1
        sed -n 's/^.*AR-DIGEST /AR-DIGEST /p' "$out.log" > "$out.digest"
        test "$(wc -l < "$out.digest")" -eq 3
    done
    cmp "$WORK/$profile-0.digest" "$WORK/$profile-1.digest"
    unset MLXL3_QWEN4_TEST_MODEL
    python3 scripts/q4_packed_bridge.py --binary "$CLI" --model "$MODEL" \
        --out "$WORK/qualify-$profile" --mode qualify --order AB --lengths 128 --tokens 4
    python3 scripts/q4_packed_bridge.py --binary "$CLI" --model "$MODEL" \
        --out "$WORK/time-$profile" --mode time --order ABBABAAB --lengths 512 --tokens 4
done
```

Le contrôle P5 de l’alimentation reprend le quatrième prompt de la campagne K2. Le paramètre de paire commence à zéro. Les empreintes SHA-256 des prompts de chauffe, de contrôle et de mesure sont vérifiées a posteriori face aux passages 7 et 8 de P4.

```sh
python3 -c 'from scripts import q4_packed_bridge as b; p=b.prompt; b.prompt=lambda t,n,k,i:p(t,n,k,3); raise SystemExit(b.main())' \
  --binary "$CLI" --model "$EX" --out "$WORK/power-control" \
  --mode qualify --order AB --lengths 512 --tokens 4
```

## Interpréter le comparatif

A fixe `TRELLIS_Q4_REFERENCE=1`. B fixe cette variable à 0, ce qui correspond au comportement par défaut. La valeur est lue une fois par processus. Les deux chemins partagent le chargeur, la représentation des poids, les embeddings, les rotations et le code d'attention. Le comparatif porte sur l'ensemble des optimisations activées par ce sélecteur. Il ne permet pas d'attribuer une fraction du gain à chaque kernel.

Chaque lettre redémarre le bridge, traite une chauffe, vérifie la réponse à une question de 96 tokens, puis exécute la requête mesurée. La chauffe utilise la longueur maximale demandée. Pas de cache de préfixe, de tokens de prompt réutilisés, de recherche spéculative ou d'échantillonnage aléatoire. La paire partage le prompt, les paires successives le font varier. Le pilote compare les IDs reconstitués, leur empreinte ordonnée, la réponse, la longueur et le motif d'arrêt des deux bras. Un arrêt incomplet invalide le rapport.

Le gain du préfill est la médiane des quatre variations 100 × (débit B / débit A − 1). Le TTFT est celui du bridge, après ouverture du modèle. La génération limitée à quatre tokens donne trois étapes de décodage. Ces étapes sont insuffisantes pour une conclusion de vitesse en décodage. Aucun compteur matériel FLOP, débit mémoire ou mesure de RAM processus n'est dérivé de ces temps.

## Périmètre du calcul utile

Le config.json commun a pour SHA-256 `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`. Avec deux opérations par multiplication-addition, le même comptage des projections fixes s'applique aux deux formats. Il reprend les formes du journal Q4-TFLOPS-EXPERT-COOP.

| Projections | Opérations utiles par token |
| --- | ---: |
| Huit experts parmi 256, 40 couches, trois matrices 2048 × 512 chacun | 2 013 265 920 |
| Expert partagé | 251 658 240 |
| Routeur et porte de l’expert partagé | 42 106 880 |
| GDN, 30 couches | 2 021 130 240 |
| QSA et indexeur, 10 couches | 571 473 920 |
| Hyperconnexions et injection | 676 331 520 |
| PLE | 41 943 040 |
| **Total** | **5 617 909 760** |

Le débit équivalent des projections en TFLOP/s est le débit en tokens/s multiplié par 0,00561790976. Les calculs de score d'attention, récurrences, convolutions, tête de vocabulaire, conversions, rotations et décodage du treillis sont exclus du numérateur. Leur coût éventuel reste dans le temps de préfill. C'est un indicateur analytique du travail utile. Le kernel FITQ effectue notamment des produits entiers.

## Contrats vérifiés

Exécuter séparément de toute mesure GPU. Kani 0.68.0 avec CBMC 6.11.0 sur les fonctions Rust. Le fichier scripts/kani_obligations.json contient les noms complets. Ces six harnais portent sur les indices et l'arithmétique des grilles pour les entrées symboliques représentables avec les préconditions de chaque fonction.

```sh
for harness in nf4_wire_indices_are_lossless_and_in_bounds fitq_row_offsets_are_bounded_and_aligned \
    exlr8_k2_unit_offset_is_bounded_and_injective fitq_qwen4_route_grid_covers_every_slot_once \
    q4_dense_prefill_rows_cover_each_token_once exlr8_grouped_routes_cover_the_tail; do
    cargo kani --lib --no-default-features --harness "$harness"
done
```

CBMC lit directement les fonctions entières incluses par les shaders. En EXLR8, les 16 mots de 32 bits de la tuile sont symboliques, la ligne et la colonne parcourent 0 à 15. Le harnais modélise le stockage petit-boutiste. En FITQ, les dimensions sont celles de gate/up ou down, les sept codes sont explorés séparément. La limite de la somme des produits suppose des activations entre −127 et 127 et des poids décodés entre 0 et 255. Les assertions portent sur l'offset, l'inversion de la position et le centrage entier. Les mutations déplacent le début de l'anneau K2 ou omettent une contribution à l'index de tuile.

```sh
for layout in 2 3; do
    cbmc native/tests/q4_exlr8_state_proof.cpp -DTRELLIS_LAYOUT="$layout" \
        --function main --unwind 17 --unwinding-assertions --bounds-check --pointer-check
done
for down in 0 1; do
    for code in 0 1 2 3 4 5 6; do
        cbmc native/tests/q4_fitq_expert_index_proof.cpp -DPROOF_DOWN="$down" -DPROOF_CODE="$code" \
            --function main --unwind 1 --unwinding-assertions --bounds-check --pointer-check \
            --signed-overflow-check --unsigned-overflow-check --slice-formula
    done
done
```

Les objectifs de couverture s'activent avec `-DEXLR8_COVER --cover cover` pour chaque disposition ou `-DQ4_FITQ_COVER --cover cover` en laissant la forme et le code FITQ libres. Les contrats CPU ne prouvent ni le compilateur Metal, ni les réductions flottantes, ni la concurrence ou la génération.
