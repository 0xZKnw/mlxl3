# Trellis · Préfill EXL3 P0 et P1 sur le M5

**Le regroupement de la dernière tranche est la piste à retenir pour les prompts compatibles.** L'ensemble des sept options régresse à 128 entrées et ne justifie pas une activation par défaut. Les variantes sont locales et expérimentales. Aucune installation ni publication.

L'essai porte sur Qwen4 35B A3B Mia v2. Il mesure le traitement des tokens d'entrée. Les résultats ne mesurent pas la vitesse de génération soutenue.


## Débit de préfill sur le CLI

Chaque série compare deux configurations du même binaire release. A conserve le calcul habituel. B active les options indiquées. Pour chaque longueur, quatre paires de processus lisent le même texte. Le modèle est déjà chargé, le préfixe n'est jamais repris. La chauffe sur un autre texte et une sonde sont exclues. Les quatre tokens générés servent à contrôler la réponse. Les colonnes de temps portent sur le traitement du prompt et le délai jusqu'au premier token.

### Sept options simultanées

[Série I10](I10-t.json), ordre ABBABAAB, 40 requêtes après chauffe à 2 048. Les trois premières colonnes de mesures sont des médianes par bras. Le gain apparié est la médiane des quatre variations de débit B/A sur les processus voisins. Il peut différer du rapport des médianes.

| Entrées | Préfill A → B en ms | A → B en tok/s | Premier token A → B en ms | Gain apparié | B plus rapide |
|---:|---:|---:|---:|---:|---:|
| 63 | 651,51 → 626,37 | 96,70 → 100,69 | 653,06 → 627,62 | +3,55 % | 2/4 |
| 128 | 785,57 → 919,60 | 163,07 → 139,55 | 788,29 → 923,89 | −14,23 % | 0/4 |
| 576 | 2 131,51 → 1 928,20 | 270,36 → 298,76 | 2 133,43 → 1 930,55 | +12,09 % | 3/4 |
| 1 024 | 2 962,12 → 2 997,38 | 345,70 → 341,71 | 2 965,31 → 2 999,73 | +0,21 % | 2/4 |
| 2 048 | 5 644,18 → 5 838,74 | 363,05 → 351,38 | 5 648,99 → 5 843,58 | −3,01 % | 1/4 |

À 576, le pic MLX médian de la requête passe de 11 089,70 à 10 805,47 Mo. À 2 048, il reste presque identique, 11 228,02 et 11 228,06 Mo. Le pic d'empreinte processus en fin de série passe de 11 791,50 à 11 704,77 Mo. Cette dernière mesure cumule le chargement, la chauffe et les requêtes précédentes. Elle ne permet pas d'attribuer une économie durable de RAM à l'une des options.

Le Mac était en charge de 31 à 36 %, avec de l'activité du bureau et du navigateur. Les [99 sondages](checks/I10-t-guard.log) n'ont détecté aucune autre inférence surveillée ou compilation. Le swap système passe de 2 416,69 à 2 392,69 Mio. La charge varie, par exemple les quatre essais B à 128 s'étendent de 859 à 1 086 ms. Aucune comparaison de débit absolu avec l'[étude R3/R4](../mia-v2-prefill-research-20261212/README.md) n'est justifiée. Le sous-ensemble responsable du ralentissement à 128 n'a pas été identifié. Ni 8k ni 16k n'ont été chronométrés.

### Regroupement de fin de prompt seul

[Qualification I12](I12-q.json) puis [temps I12](I12-t.json), ordre BAABABBA, 24 requêtes après chauffe à 640. Les sept commutateurs sont coupés en A. Seul `TRELLIS_MIA_PREFILL_TAIL=1` est actif en B.

| Entrées | Préfill A → B en ms | A → B en tok/s | Premier token A → B en ms | Gain apparié | B plus rapide |
|---:|---:|---:|---:|---:|---:|
| 128 | 592,38 → 797,58 | 216,78 → 162,28 | 594,11 → 798,98 | −22,23 % | 0/4 |
| 576 | 2 057,64 → 1 655,62 | 280,57 → 348,14 | 2 059,00 → 1 657,90 | +24,21 % | 4/4 |
| 640 | 2 207,44 → 1 953,72 | 290,52 → 327,70 | 2 208,90 → 1 955,56 | +17,86 % | 4/4 |

À 576, le pic MLX passe de 11 089,64 à 10 799,92 Mo. À 640, il passe de 11 089,65 à 10 851,80 Mo. Pic d'empreinte processus en fin de séquence de 11 779,12 à 11 389,70 Mo. Secteur 37 à 39 %, [48 sondages](checks/I12-t-guard.log) sans chevauchement repéré.

À 128, il n'y a aucune jonction. La chauffe de 640 avait déjà fait calculer une tranche isolée de 128 par A. B avait exécuté le MoE groupé de 640. La différence d'initialisation est une hypothèse, il n'y a pas de trace de compilation Metal par spécialisation. I14 répète donc chaque séquence à modèle chargé pour examiner les seconds passages séparément.

### Limite de la mesure à chaud

La contre-épreuve I14 prévoyait deux passages de chaque longueur par processus. Elle **n'a pas démarré**. Après les compilations, plusieurs processus Trellis successifs ont utilisé le même checkpoint. Les attentes bornées n'ont pas dégagé de créneau isolé. Le débit stabilisé à chaud et le comportement à 128 après égalisation de la chauffe restent inconnus. Les 64 requêtes de mesure I10 et I12 étaient terminées avant ces chevauchements.

## Ce qui a changé

Le moteur de Trellis conserve ses réglages d'origine. Chacune des sept variables ci-dessous vaut zéro par défaut. La valeur `1` demande la variante sur les géométries compatibles du M5. Les poids, la quantification, la taille du cache et l'échantillonnage restent inchangés.

| Priorité | Suffixe de `TRELLIS_MIA_PREFILL_` | Fonction et limites |
|---|---|---|
| P0 | `SMALL` | Lecture MUL1 des experts à 32–63 lignes avec la même accumulation que la référence. Les tests observent les deux dispatchs et le repli aux frontières. |
| P0 | `TAIL` | Ajout des 64–511 dernières lignes aux groupes incomplets de 2–4 tranches. Chaque tranche garde son attention, son routeur et sa porte de l'expert partagé. La limite du groupe, les images et les points de reprise empêchent la jonction. |
| P0 | `K2` | Le kernel des experts lit deux mots de 16 bits dans la tuile circulaire K2 de 512 bits et reconstruit le code MUL1. La voie de référence reste disponible. |
| P1 | `PIPE` | Pour un groupe de 2–4 tranches, soumet la première d'une paire, construit la seconde sur le même flux MLX et attend la première avant de poursuivre. |
| P1 | `HC` | Écrit le résidu d'attention et la normalisation MLP des quatre flux en un kernel, sur 2–512 lignes. |
| P1 | `GDN` | Une grille pour QKV et Z à 512 lignes, avec deux rotations et deux jeux d'échelles K5. |
| P1 | `GDN_TAIL` | Étend les fusions convolution, normalisation et porte aux queues de 63, 64 et 128 lignes avec la configuration GDN compatible. |

Sur le [planificateur](../../../native/src/contracts/mia_prefill.rs), 575 entrées restent 512 + 63. Sans contrainte de reprise, 576 entrées peuvent partager un seul calcul des experts. La reprise active conserve le point à 512. La réservation est désactivée si le cache est globalement coupé ou si son budget vaut zéro. Une frontière du préfixe partagé continue de couper le groupe. La [tête MTP1](../../../native/src/qwen4_moe/mtp.rs) consomme les largeurs réelles et la dernière ligne laissée par la tranche précédente.

La première piste à 63 lignes consistait à utiliser directement le produit segmenté. [Elle a été rejetée](checks/I7-probe.log) dès la couche 0, avec 236 034 octets différents sur 516 096. Le seuil de 64 demeure. Ce nombre compte des octets divergents dans une sortie de couche. Il ne quantifie aucune baisse de qualité du texte.

## Contrôles de correction

- [Experts courts](checks/I7-small.log) à 31, 32, 40, 48, 56, 62, 63, 64 et 65 lignes. [Projections K2](checks/I7-k2.log) gate, up et down sur deux couches à 73 lignes. Le décalage d'un indice source est détecté.
- [Deux sorties HC](checks/I7b-hc.log) à 2, 45, 512 lignes et [40 couches](checks/I7b-hc40.log) à 64 puis 1 ligne. Un changement de signe est détecté. [Grille GDN](checks/I7-gdn.log) et [queues](checks/I7-tails.log) sur 30 couches, avec état initial non nul pour les queues et contrôle d'une échelle erronée pour la grille.
- [AR et MTP1](checks/I7b-schedule.log) comparés octet par octet au calcul normal pour les états, la fin de l'index QSA, la dernière ligne cachée, les logits de préfill et quatre suites forcées. AR à 576, 1 024 et 1 089 entrées et MTP1 à 577 et 1 600. Le test vérifie les compteurs d'exécution par paires. [Premier arrêt sur le témoin](checks/I7-schedule.log) corrigé en incluant les deux identifiants PLE. Le digest historique les omet.
- Sept options combinées, [trois empreintes](checks/I8.digest) de 101 tableaux et 24 pas à 37, 600 et 2 600 entrées identiques à K13 et M6. [Reprise du cache AR](checks/I8-cache.log) vérifiée jusqu'à 3 324 entrées avec édition de l'historique, changement de conversation et réinitialisation.
- Qualification du CLI sur [5 paires AR](I9-q.json) et [3 paires MTP1](I9-m.json). Quatre IDs générés, réponse et cause d'arrêt identiques. Les tests de logits apportent un contrôle plus fin que ce petit ensemble de réponses gloutonnes. Aucune mesure de perplexité ou évaluation sur corpus.
- [Annulation et reprise du service](I11.json). En AR puis MTP1, signal SIGUSR1 envoyé au bridge de test après l'événement de contexte du prompt de 1 024 entrées. Chaque requête a rendu l'événement d'annulation attendu. Le même processus a ensuite rendu le hash de quatre tokens et la réponse attendue à 576 entrées. La reprise était demandée avec le cache global coupé. Ce test ne permet pas de choisir le moment du signal à l'intérieur d'un kernel.
- [Sept cas en release](checks/I13-schedule.log) dont deux frontières supplémentaires à 640 et 1 023 entrées. Le [contrôle de concurrence](checks/I13-guard.log) ne signale aucune activité concurrente pendant cette comparaison. Il a signalé un chevauchement après celle-ci, sur les deux tests HC. Une compilation Rust dans un autre worktree était visible. Le lot complet n'est donc pas retenu comme un contrôle isolé de HC. Les deux répétitions supplémentaires de HC ont été bloquées avant lancement. Les essais isolés I7 et I7b sont conservés.

## Méthode et reproduction

Mac Apple M5, 10 cœurs GPU et 24 Gio, macOS 27.3, MLX 0.32.2, Rust 1.100. Matériel en charge. Modèle Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB à la révision `9dbd905998147feb5f9ffb3bb1f794cbd6d842a1`. Les sources partent de `56c20813c1f7e9dcc633fcc4847071e1e22e259a` sans la PR #296 ni les modifications non liées du checkout Desktop. Les cinq workflows GitHub réussis et les 15 jobs consultés de la PR #295 concernent uniquement ce commit de départ.

- [Compilation et tests](checks/build.txt). CPU sans fonctionnalités par défaut, 726 succès et 13 ignorés. Release `mlx,chat`, bibliothèque 899 succès et 510 ignorés après retrait du diagnostic (511 ignorés avant retrait), binaire mlxl3-rs 115 succès et 21 ignorés. Les sélections physiques sont faites à part. Les 15 tests Python de manifeste et d'inventaire passent après mise à jour des durées et de la liste des preuves. Rustfmt et Clippy strict passent après correction d'un lint dans le contrôle de finitude HC. Avertissement de future incompatibilité du paquet block 0.1.6.
- [Cinq harnais Kani 0.68](checks/kani.txt) sur l'admission et l'arithmétique des entrées symboliques. 485 obligations vérifiées sur les cinq versions finales et 16 points de couverture atteints. Les groupes sont bornés de 1 à 8 par le parseur, les paires et jonctions de 2 à 4 par le sélecteur. Les avertissements de suppression des symboles de débogage par rust-objcopy sont conservés dans les logs locaux. Suite Kani complète non exécutée.
- [CBMC 6.11](checks/cbmc2.log) sur le [lecteur scalaire réel](../../../native/shaders/mia_prefill_k2.h) avec un [adaptateur C](../../../scripts/proofs/mia-prefill-k2.c), arithmétique uint32 et uint16, sans espace d'adressage Metal. 32 demi-mots symboliques, 256 indices possibles, oracle indépendant bit par bit, 19 vérifications et [4 couvertures](checks/cbmc-cover.log). Le [premier essai](checks/cbmc.log) avait conservé un appel de couverture hors mode couverture. Ces vérifications ne prouvent ni le GPU, ni l'ordonnancement concurrent, ni l'équivalence de toutes les générations.
- Les [sources du build 2](checks/isrc2) et [binaires release](checks/bins2.sha) sont identifiés par SHA-256. Les trois différences entre [sources finales](checks/isrc4) et build 2 sont uniquement des tests. Le [patch inverse](checks/reproduce-build2.patch) permet de retrouver le diagnostic exclu et la première version de l'oracle. [Build de test 3](checks/bins3.sha) pour les contrôles HC et planification corrigés. Le [build de test 4](checks/bins4.sha) revérifie ces tests en release en ajoutant deux longueurs. Le code de production de la release est inchangé. Le [journal](../../../opti.md) indique les erreurs intermédiaires et leurs corrections.
- Le [patch du pilote](pilot.patch) est réservé à une copie de travail jetable du commit de départ. Le pilote a passé 18 tests et 70 sous-tests plus Ruff. CrossHair a confirmé la sélection des deux bras sur huit configurations, les quatre propriétés sur chaînes arbitraires restent non confirmées. Les rapports reprennent les données du pilote, les premières requêtes et les empreintes des fichiers bruts. Le répertoire personnel et l'identifiant de batterie ont été masqués. Traces complètes locales dans `/private/tmp/trellis-exl3-prefill-impl-1212`.

```sh
cargo build --locked --release --features mlx,chat --bin trellis
cargo test --locked --no-default-features --lib
cargo clippy --locked --all-targets --features mlx,chat -- -D warnings
cargo kani --lib --no-default-features --harness mia_tail_and_pair_are_bounded
cbmc -I native/shaders scripts/proofs/mia-prefill-k2.c --unwind 34 --unwinding-assertions --bounds-check --pointer-check --signed-overflow-check
cbmc -I native/shaders scripts/proofs/mia-prefill-k2.c -DMIA_COVER --unwind 34 --cover cover
```

Pour reproduire les comparaisons dans la copie jetable avec le pilote appliqué, définir `MIA` et `CLI` sur les chemins du checkpoint et du binaire testé. L'option `MIA_IMPL_ARM` est propre au pilote. Dans Trellis, chaque option du tableau s'utilise séparément, par exemple `TRELLIS_MIA_PREFILL_TAIL=1`.

```sh
export MLXL3_QWEN4_PREFIX_STORE=0 MLXL3_QWEN4_MOE_GROUP=4
export TRELLIS_MIA_K2_STREAM=0 TRELLIS_MIA_HC12=0 MLXL3_MIA_V2_HC=0 TRELLIS_MIA_MTP_HEAD=0
export MIA_IMPL_ARM=TAIL,PIPE,K2,SMALL,HC,GDN,GDN_TAIL
python3 scripts/q4_packed_bridge.py --binary "$CLI" --model "$MIA" --mode qualify --baseline packed --order AB --tokens 4 --repeat 1 --fixed-prompt --lengths 63,128,576,1024,2048 --out I9-q
python3 scripts/q4_packed_bridge.py --binary "$CLI" --model "$MIA" --mode qualify --baseline packed --order AB --tokens 4 --repeat 1 --fixed-prompt --lengths 63,576,1024 --prefill-mtp1 --out I9-m
python3 scripts/q4_packed_bridge.py --binary "$CLI" --model "$MIA" --mode time --baseline packed --order ABBABAAB --tokens 4 --repeat 1 --fixed-prompt --lengths 63,128,576,1024,2048 --out I10-t
```

Pour I12, reprendre les commandes de qualification et de mesure avec `MIA_IMPL_ARM=TAIL`, `--lengths 128,576,640`, en gardant AB puis en utilisant BAABABBA pour la mesure. Pour la contre-épreuve I14 encore à effectuer, reprendre I12 avec `--repeat 2 --order ABBABAAB`. Le pilote conserve les deux passages. Prendre les trois dernières requêtes de chaque processus pour comparer les secondes lectures.
