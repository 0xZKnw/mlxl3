# Qwen4-35B-A3B · deux options expérimentales pour MTP1

12 décembre 2026 · Q4-MTP-20261212-I · Trellis 2.0.65

La **copie élargie** vise les réponses qui reprennent un passage du prompt, par exemple un fichier à modifier. Le **vocabulaire équilibré** permet à la tête compacte de proposer davantage de jetons français. Les deux options sont indépendantes et désactivées par défaut. Le modèle principal garde sa projection complète et vérifie chaque proposition. Aucun poids du checkpoint n'est modifié.

## Essayer les options

Utiliser le binaire compilé depuis cette branche. Définir les variables avant de démarrer le bridge, sélectionner Qwen4 avec sa tête MTP intégrée, puis demander `mtp=true` et `mtp_depth=1`. Les variables seules n'activent pas le MTP.

| Configuration | Variables à définir avant le lancement |
|---|---|
| Référence MTP1 | Aucune |
| Vocabulaire équilibré | `MLXL3_QWEN4_MTP_VOCAB=balanced` |
| Recherche classique dans le prompt | `MLXL3_MTP_LOOKUP=1` |
| Copie élargie | `MLXL3_MTP_LOOKUP=1 MLXL3_QWEN4_MTP_COPY=1` |
| Les deux options | `MLXL3_MTP_LOOKUP=1 MLXL3_QWEN4_MTP_COPY=1 MLXL3_QWEN4_MTP_VOCAB=balanced` |

Exemple de démarrage avec les deux options, dans un répertoire temporaire dédié. Le bridge attend ensuite les requêtes JSON sur son entrée standard.

```bash
export MODEL="/chemin/vers/Qwen4-35B-A3B-EXL3-v2-12GB"
export TOP="$(mktemp -d)"
export MLXL3_HOME="$TOP/home" MLXL3_MODELS_DIR="$TOP/hub/Models"
mkdir -p "$MLXL3_HOME" "$MLXL3_MODELS_DIR"
cargo build --locked --release --no-default-features --features mlx,chat --bin mlxl3-rs
export ENGINE="${CARGO_TARGET_DIR:-target}/release/mlxl3-rs"
MLXL3_MTP_LOOKUP=1 MLXL3_QWEN4_MTP_COPY=1 MLXL3_QWEN4_MTP_VOCAB=balanced \
  "$ENGINE" --registry "$TOP/models.json" bridge "$MODEL" --context-length 4096
```

Pour revenir aux réglages initiaux, retirer les variables de la commande et redémarrer le bridge. Les valeurs explicites de référence sont `MLXL3_QWEN4_MTP_COPY=0`, `MLXL3_MTP_LOOKUP=0` et `MLXL3_QWEN4_MTP_VOCAB=legacy`. Si la recherche classique était déjà active, garder `MLXL3_MTP_LOOKUP=1`. Aucun changement dans les préférences Desktop.

## Comportement et compatibilité

- [Copie](../../../native/src/speculative.rs) et [session Qwen4](../../../native/src/qwen4_moe/mtp.rs). Même recherche sur les 1 024 derniers identifiants. Il faut retrouver les sept jetons précédents et l'ancre dans un segment autorisé. Une copie entièrement acceptée de longueur 1 permet de proposer 2 jetons, puis 3. Un accord partiel remet la largeur à 1. Après rejet total, la tête prend la main un cycle, puis la recherche peut reprendre sans perdre l'historique validé. Un cycle neuronal interrompt aussi la progression. La limite la plus stricte entre le budget de sortie et le contexte réserve toujours un jeton de correction. La profondeur neuronale demandée est inchangée. À profondeur 1, les cases 2 et 3 de `mtp_depth_blocks` signalent la largeur effective des copies. `mtp_lookup_accept_histogram[largeur][acceptés]` donne le détail.
- [Projection compacte](../../../native/src/mtp_projection.rs). Le mode `balanced` échange [905 paires d'ID](../../../native/data/qwen4_mtp_balanced.txt) à taille constante (79 616 lignes, Q4). Les octets, les jetons de contrôle et le bourrage sont conservés. Le corpus comprend des textes français et anglais, du Python et des outils issus de la base gelée. La calibration ne lit aucune réponse du benchmark. La liste est spécifique au tokenizer utilisé pour l'étude. Le gain éventuel sur d'autres langues ou d'autres checkpoints reste à mesurer.
- **Caches.** La liste équilibrée a sa propre entrée de projection, créée au premier usage. Sur le checkpoint testé, chaque [fichier de tenseurs](projections.json) occupe 91 717 896 octets, soit environ 87,5 Mio, auxquels s'ajoutent les métadonnées. Les clés des projections historiques de Qwen4 et Qwen3.6 sont préservées. La signature de Tune Qwen4 inclut l'empreinte de la liste et les réglages de copie, de projection et d'EVICT. Un ancien Tune peut donc devoir être refait. Si la projection compacte est désactivée ou indisponible, la tête complète ne bénéficie pas du vocabulaire équilibré. La signature décrit le réglage demandé. Après une erreur de chargement, vérifier les journaux et refaire Tune si nécessaire. Le pilote écarte les replis signalés par le moteur.
- **Périmètre.** Branche indépendante de la [PR 296](https://github.com/0xZKnw/mlxl3/pull/296), sans modification de l'allocation des embeddings ni du tirage. Le contrôleur de profondeur adaptative du prototype H a été écarté. Les chiffres ci-dessous concernent cette branche uniquement.

## Résultats sur le bridge

Chaque ligne regroupe quatre réponses chaudes, soit deux passages sur les mêmes deux questions. Les cycles incluent les étapes terminales. Les variations sont calculées sur les valeurs non arrondies, par rapport à MTP1 dans la même série.

| Série | Configuration | Cycles | Jetons/s par passage | Jetons/s agrégés | Écart | Secondes/réponse |
|---|---|---:|---:|---:|---:|---:|
| Fichier | MTP1 | 192 | 18,38 / 20,51 | 19,38 | référence | 6,888 |
| Fichier | Recherche classique | 192 | 18,72 / 18,08 | 18,40 | −5,08 % | 6,969 |
| Fichier | Copie élargie | 122 | 16,24 / 20,82 | 18,25 | −5,86 % | 6,941 |
| Français | MTP1 | 248 | 14,48 / 15,89 | 15,15 | référence | 6,922 |
| Français | Vocabulaire équilibré | 238 | 16,10 / 13,51 | 14,69 | −3,04 % | 7,187 |

**[Fichier Python](file.tsv).** La copie élargie réduit le nombre de cycles de 36,5 %. À chaque passage, la reprise exacte passe de 48 à 27 cycles et la modification de 48 à 34. Les deux questions partagent le même fichier source. Sur les quatre sorties, le moteur a effectué 70 copies de largeur 3, dont deux refusées entièrement et deux partiellement. Le débit agrégé est inférieur de 0,82 % à la recherche classique. Entre les deux passages, le débit de référence varie de +11,59 % et celui de la copie de +28,21 %. L'ordre des configurations les plus rapides s'inverse. Aucune accélération établie.

**[Français](french.tsv).** Sur les quatre sorties, le taux d'acceptation passe de 132/246 (53,7 %) à 142/236 (60,2 %). Seule la question sur les marées contribue à cette hausse. Le débit de référence augmente de 9,75 % entre passages tandis que celui de la liste équilibrée baisse de 16,09 %.

**Décision.** Garder les deux options expérimentales. Les deux séries ont tourné sur batterie à 74 % sans alerte thermique enregistrée. Avec deux passages, une telle variation et un corpus aussi réduit, les baisses de débit observées ne permettent pas de conclure sur d'autres charges. Une activation par défaut demanderait une référence stable et des résultats sur davantage de fichiers et de textes longs.

## Reproduire les mesures

Base [839a5238](https://github.com/0xZKnw/mlxl3/commit/839a523805b84d194331d0d4a7f5d4e8c824717b), code testé [832743b4](https://github.com/HENK0O/mlxl3/commit/832743b449bae93c8fa954ab3bbfef043f6ec6ff). Apple M5, 24 Go, macOS 27.3 arm64, rustc 1.100.0, MLX 0.32.2, Python 3.12.16, [Mia Qwen4-35B-A3B EXL3 v2 12 GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB/tree/9dbd905998147feb5f9ffb3bb1f794cbd6d842a1), MUL1 2,13 bits, tête K6, MTP4, projection compacte Q4. Une seule inférence à la fois, sans compilation ni preuve simultanée. Vérification des poids libres au départ puis sondage des processus chaque seconde. Une activité brève peut échapper aux relevés.

Le [pilote du bridge](../../../benchmarks/qwen4_mtp_policies.py) définit chaque question et chaque configuration. Réutiliser les variables `MODEL`, `TOP` et `ENGINE` de la section de démarrage dans un répertoire neuf. Fermer tout autre moteur avant le test. Le pilote attend des dossiers de sortie inexistants, exige un rapport de qualification complet et revérifie les empreintes, les configurations et les sorties.

```bash
options=(--binary "$ENGINE" --model "$MODEL" --tokens 96 --timeout 180)
python3 benchmarks/qwen4_mtp_policies.py "${options[@]}" --phase check --out "$TOP/check"
bench=(python3 benchmarks/qwen4_mtp_policies.py "${options[@]}" --phase bench
       --qualification "$TOP/check/report.json")
"${bench[@]}" --out "$TOP/file" --arms base lookup copy copy lookup base --prompts exact edit
"${bench[@]}" --out "$TOP/french" --arms base vocab vocab base --prompts fr f_fr
```

Contexte de 4 096 jetons, graine 20261212, MTP1, EVICT actif, pénalités neutres et réutilisation du prompt désactivée. Chaque démarrage chauffe sur huit jetons de Python avant deux réponses de 96 jetons en glouton. Les questions sont inversées à mi-série. Le débit de décodage vaut la somme des jetons décodés divisée par la somme des durées de décodage. Le premier jeton vient du préremplissage, soit 95 jetons chronométrés par réponse. Le temps par réponse est la moyenne de `elapsed_seconds` sur les réponses chaudes, préremplissage compris. Les TSV donnent les temps en secondes, la mémoire en octets, les empreintes ordonnées FNV-1a des ID et les SHA-256 du texte et de l'historique. Les fichiers `*-conditions.json` donnent les variables, l'alimentation, la pression sur le swap et les alertes thermiques à chaque passage.

### Reconstituer la liste

Le [script de calibration](../../../scripts/qwen4_mtp_vocab.py) requiert Python avec `tokenizers==0.23.1` et les sources de la révision gelée. Il vérifie le tokenizer, les données de départ, le corpus et le résultat. Utiliser une destination neuve.

```bash
mkdir "$TOP/input"
git archive 839a523805b84d194331d0d4a7f5d4e8c824717b | tar -x -C "$TOP/input"
python3 scripts/qwen4_mtp_vocab.py "$TOP/input" "$MODEL/tokenizer.json" "$TOP/delta.txt"
cmp "$TOP/delta.txt" native/data/qwen4_mtp_balanced.txt
```

Aucun téléchargement de modèle, entraînement ou remplacement du tokenizer n'est nécessaire pour reconstruire les paires à partir du checkpoint local.

## Contrôles locaux

[Extraits d'exécution](checks.txt) · [empreintes SHA-256](sources.sha256) · [campagnes](campaigns.json) · [journal I](../../../opti.md)

- Rust, CPU sans fonctionnalités par défaut, 722 tests passés et 13 ignorés. Release avec `mlx,chat`, 895 réussites et 502 ignorés pour la bibliothèque, 115 réussites et 21 ignorés pour la CLI. Les tests physiques suivants sont sélectionnés individuellement parmi les ignorés. Format et Clippy strict sur les profils `chat`, `mlx,chat` et `direct-metal,chat` réussis.
- Kani 0.68.0 et CBMC 6.11.0, sept harnais ciblés par `cargo kani --lib --no-default-features --harness NOM`. Aucun échec sur 762 obligations, deux assertions inatteignables dans le formatage de la bibliothèque standard. 26 couvertures atteintes sur 26. Les deux nouveaux harnais examinent deux paires d'ID u32 symboliques et une transition de copie sous budgets machine, y compris le cycle de reprise après rejet. Les autres couvrent notamment les offsets de projection, le cache et le préfixe accepté. Ces contrôles CPU ne prouvent ni Metal ni la génération complète.
- Python, 30 tests et 40 sous-tests ciblés réussis. Les six tests du pilote couvrent 36 pannes simulées et 2 580 comptages finis. Le retrait temporaire du contrôle d'élargissement est détecté. Les quatre tests du calibrage couvrent notamment 162 cas finis. CrossHair 0.0.101 a confirmé les cinq postconditions du comptage sur les chemins explorés. Trois propriétés du calibrage restent non vérifiées. `scripts/check-python-tools.sh` donne 153 réussites et 94 tests réservés à Linux ignorés sur cette machine. Inventaires des variables et des sites MLX conformes.

### GPU physique et bridge

Les sélections avec MLX sont exécutées une par une sur le Mac. Les temps de qualification et de Tune sont exclus du débit publié.

1. `widened_copy_rejects_and_rejoins_serial_decode` vérifie 42 ID dont le premier issu du préremplissage de 128 jetons. L'index de recherche est préparé pour imposer un rejet total sur la première copie de largeur 3. La recherche reprend ensuite. En 13 cycles, deux copies de longueur 1, deux de longueur 2 et sept de longueur 3 sont acceptées intégralement. Les octets des états du tronc et de la tête, de l'état caché et des logits de continuation concordent avec les pas séquentiels.
2. `mtp_compact_scores_follow_the_full_head` compare 32 positions de 79 616 scores finis après 600 jetons. Erreur L2 relative maximale 0,0952 (seuil 0,2). La projection compacte et la projection complète restreinte aux mêmes lignes ont le même premier choix sur 27 positions. Cette mesure compare deux projections de proposition, elle ne mesure pas l'acceptation par la cible.
3. `mtp_prefix_resume_matches_cold_prefill` reprend un préfixe de 1 024 jetons sur 1 400 et retrouve les mêmes logits et les mêmes 41 ID MTP2 qu'à froid.

Les [70 réponses de qualification](check.tsv) comprennent dix références sans spéculation et douze requêtes par configuration MTP1. Chaque configuration reproduit le texte, l'historique et l'empreinte ordonnée des jetons de la référence sur les budgets 1, 2 et 3, la chauffe de 8 et les six réponses de 96. Les deux tirages de 17 jetons dans chaque configuration sont identiques avec la même graine (température 1, top-k 20 et top-p 0,95). Cette vérification de répétabilité ne démontre pas l'égalité des lois de tirage.

| Question | Acceptations MTP1 classique | Avec `balanced` seul |
|---|---:|---:|
| Abeilles | 33/61 | 33/61 |
| Marées | 33/62 | 38/57 |
| Inventaire CSV | 44/51 | 44/51 |
| Cache LRU | 43/51 | 43/51 |
| Reprise exacte | 47/48 | 46/49 |
| Modification | 47/48 | 47/48 |

Le gain d'acceptation en français, 66/123 → 71/118, se concentre sur le texte des marées. La reprise exacte perd une acceptation avec la liste seule. Activer les deux options ensemble retrouve 27 et 34 cycles sur le fichier et 38/57 sur les marées. Le débit combiné n'a pas été mesuré.

Pour refaire les contrôles physiques sur un Mac équipé de MLX, renseigner les mêmes variables que dans la reproduction et exécuter chaque commande séparément.

```bash
export MLXL3_QWEN4_TEST_MODEL="$MODEL" MLXL3_QWEN4_PREFIX_STORE=0
export MLXL3_QWEN4_MTP_COMPACT=1 MLXL3_QWEN4_MTP_EVICT=1
export MLXL3_MTP_LOOKUP=1 MLXL3_QWEN4_MTP_COPY=1 MLXL3_QWEN4_MTP_VOCAB=balanced
for testname in widened_copy_rejects_and_rejoins_serial_decode \
                mtp_compact_scores_follow_the_full_head mtp_prefix_resume_matches_cold_prefill
do
  cargo test --locked --release --no-default-features --features mlx,chat --lib \
    -- --exact "qwen4_moe::tests::$testname" --ignored --nocapture --test-threads=1
done
python3 scripts/check-mtp-depths.py "$ENGINE" "$MODEL" "" --tune --prompt-rows 40 --min-cached 512
```

Le contrôle `--tune` avec les deux options a traité 43 requêtes. Les quatre contrôles ont réussi, y compris la parité entre profondeurs, la reprise sur préfixe, la récupération après annulation et la vérification du réglage automatique.
