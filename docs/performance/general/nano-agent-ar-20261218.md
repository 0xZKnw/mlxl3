# Nano en mode Agent sur Apple M5, 18 décembre 2026

## Ce que mesure le compteur de Trellis

Le tour observé dans Trellis Desktop 3.0.4 b140 a produit 1 101 tokens sur trois appels du moteur 3.0.0. [Rune](../../../apps/MLXL3Rune/src/pi.rs) additionne les durées de décodage et divise le nombre d’intervalles par cette somme. Le premier token de chaque appel est imputé au préremplissage. Le résultat est **13,99 tok/s**, soit 71,5 ms par intervalle. Atteindre 25 tok/s demande de descendre à 40 ms. Les résultats d’outils grossissent le contexte du dernier appel.

| Appel | Entrée | Repris | À traiter | Sortie |
|---|---:|---:|---:|---:|
| Initial | 3 772 | 0 | 3 772 | 125 |
| Après le premier outil | 3 927 | 3 712 | 215 | 127 |
| Après le second outil | 17 135 | 3 840 | 13 295 | 849 |

Sur 201,97 s au total, le moteur a passé environ 78,50 s à décoder et 122,88 s à traiter les entrées, d’après les compteurs agrégés. Le premier token a pris 23,45 s. À 25 tok/s, toutes choses égales par ailleurs, les 1 098 intervalles prendraient 43,92 s et le tour environ 167 s. Cette projection suppose que les prompts, les outils et les réponses ne changent pas.

## Reconstitution sur le bridge

M5 24 Gio sur secteur, macOS 27.2, MLX 0.32.2, [Henk0o EXL3 MCG 2,045 bits](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw/tree/9ae5d759dc913e1477eb2f6b006c8bad473cc962). Contexte 131 072, DSA FP8, 10 experts par couche routée, AR, sans MTP. Effort high, température 1, top-p 1, top-k 0, min-p 0,005, répétition 1, présence 0. Graine 37 choisie pour la comparaison. Moteur installé de 34311748d350, développement sur f33cf869b1b0 modifié. Les empreintes et contrôles sont dans [l’essai 53](../../../opti.md#nemochonk-20261218-53--cible-25-toks-en-ar-agent-trellis).

Le catalogue d’outils original n’a pas été conservé. La reconstitution reprend les deux résultats d’outils sans les réexécuter et complète le système par 1 191 tokens synthétiques. Le premier passage prépare la reprise avec 3 927 entrées et une sortie. Le suivant utilise 17 135 entrées dont 3 840 reprises et autorise 849 sorties. Le moteur installé atteint EOS après **470 tokens**, dont 468 fragments de texte et de réflexion. Les deux répétitions réutilisent chacune 17 024 tokens de préfixe. Seul le décodage est comparable entre ces deux régimes. Les fichiers contenant du texte privé restent hors du dépôt suivi.

Le profil initial donne 16,89 tok/s. Sur 1 800 observations du fil principal dans le traitement du tour, 655 tombent dans la lecture groupée des poids, 245 dans le calcul et la récupération des logits, 45 dans l’échantillonnage. Ces appels incluent de l’attente. Le temps GPU seul n’est pas mesuré.

## Choix des variantes

- **A** est le moteur installé, avec cache adaptatif et soumission GPU anticipée.
- **B** conserve ce profil et évite de construire les candidats de poids négligeable avant la sélection. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-sampler.cpp) utilise un seuil logarithmique pour min-p. Ici, pour une température de 1, sans top-k et avec min-p ≥ 0,001, exp(−8) est strictement sous le seuil. La comparaison finale en double précision reste inchangée.
- **C** ajoute à B le démarrage de quatre lecteurs sur les poids manquants confirmés avant de soumettre les projections résidentes. [Flash-MoE](https://github.com/danveloper/flash-moe#key-techniques) emploie aussi des lectures parallèles et du calcul différé. La variante garde le top-10 exact et l’ordre de la réduction. La division du lot ajoute des soumissions GPU et un réordonnancement.
- **D** associe à B un cache LRU qui peut utiliser jusqu’à 192 Mio par couche, en gardant la soumission GPU anticipée. Le moteur réserve la mémoire nécessaire aux états et au contexte dans le plafond de 12 milliards d’octets. Le [port SSD de llama.cpp](https://github.com/alexschiltmans/llama.cpp-per-layer-experts/blob/per-layer-experts/docs/moe-ssd-streaming.md) illustre la dépendance au volume d’experts résidents sur une autre machine. Ses mesures ne sont pas transposées au M5.

## Contrôles avant chronométrage

- Les fichiers de contrôle et les résultats bruts sont locaux dans `build/ar25-1218`. `identity` contient les empreintes des binaires et des entrées, `BCD.sha256` celles des cinq sources Rust. Le moteur installé a pour SHA-256 `e7aec3cedebd582800afd709ffa6e63db8a53c4b9fbb02f4782b3a3bc73e90c9`. Le moteur local a pour SHA-256 `c527de7ec85a85f3b86947bd139e58ed6882f33f93e6ef3c256acfe43d9d13d1`.
- Rust 1.98.1, MLX 0.32.2. `cargo fmt --all -- --check`, `cargo clippy --locked --no-default-features --features mlx,chat --all-targets -- -D warnings`, `cargo build --locked --no-default-features --features mlx,chat --release --bin mlxl3-rs --bin trellis -j 4`, `codesign --verify` et `runtime-info` réussis. Avertissement de compatibilité future de block 0.1.6.
- `cargo test --locked --no-default-features --features mlx,chat --lib --bin mlxl3-rs --test nemochonk_cli -- --test-threads=1` donne 1 076 succès et 572 tests ignorés. Parmi eux, cinq tests GPU lancés individuellement sur le M5 réussissent. Les 567 autres restent ignorés. Les 20 tests Python ciblés des inventaires et du manifeste passent. La CI distante n’a pas été lancée sur le diff local.
- Le test de l’échantillonnage compare les distributions entières, le choix et l’état du générateur avec la sélection sans préfiltre, y compris les égalités, seuils, valeurs non finies et le vocabulaire de 262 144 éléments. Il échoue bien si le seuil de présélection passe à −4. La mutation a été retirée avant la construction.
- Sur le M5, contrôle des octets lus et de la troncature, des 11 répartitions de poids K1/K2, des lots de 1 à 9 résidents et du remplissage à la limite du cache. C donne les mêmes bits pour 89 vecteurs de 262 144 logits finis et les états à cinq points. Sur un prompt de plus de 2 300 positions avec DSA, les profils comparés donnent les mêmes bits pour 64 vecteurs complets. Prévol des quatre moteurs et configurations avec les mêmes 64 identifiants en CLI et les mêmes flux sur 48 tokens via le bridge. La parité du texte à 17 135 entrées ne démontre pas à elle seule celle des logits à cette longueur.
- `cargo kani --lib --no-default-features --harness nemochonk:: --harness sampling::` avec Kani 0.68.0 et CBMC 6.11.0 après les deux harnais ciblés. 14 harnais, 0 échec sur 2 061 obligations, 104/104 couvertures, 13 obligations internes inatteignables. Contrôles symboliques des gardes sur f32, de la frontière −8 et du maximum fini, des choix de politique et des bornes d’admission. Avertissements de fonction externe et de caller_location. Aucune preuve de l’exponentielle, des vecteurs complets, du GPU, de l’allocateur, des E/S ou de la concurrence.

## Pilote sur le dernier appel

Ordre D, A, C, B. Un processus à la fois sur secteur. L’utilisateur a fermé des applications au début de D. Des processus graphiques sont restés actifs. Les répertoires de cache système n’ont pas été purgés. Les trois sorties de chaque ligne ont les 468 mêmes fragments, dans le même ordre de phases et de texte, et la même fin EOS.

| Variante | Décode, reprise 3 840 (tok/s) | Reprise 17 024, deux fois (tok/s) | TTFT du premier appel long (s) | Durée de cet appel (s) | Pic moteur / MLX (Go) | Décompressions cumulées (millions) |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 17,15 | 17,77 / 17,71 | 89,51 | 117,14 | 9,26 / 8,36 | 6,96 |
| A1 | 18,06 | 19,23 / 19,27 | 82,76 | 108,81 | 6,63 / 6,16 | 1,16 |
| C1 | 20,61 | 20,60 / 20,77 | 77,60 | 100,46 | 6,65 / 6,16 | 1,34 |
| B1 | 20,07 | 20,15 / 20,27 | 78,63 | 102,08 | 6,65 / 6,16 | 0,95 |

Le pic d’empreinte du processus et le pic d’allocation MLX se recouvrent. On ne les additionne pas. Le budget de 12 Go porte sur le moteur, hors cache fichiers global de macOS. Le compteur de swap entrant imputé au processus reste à zéro. Les lectures disque rapportées par Darwin, échantillonnées toutes les 200 ms hors bords, donnent environ 57,0 Mo par fragment au premier passage de D, contre 70,1 pour A, 62,5 pour C et 61,1 pour B. Cela ne mesure pas directement le trafic physique du SSD.

Le contrôle CLI de 26 + 64 tokens confirme 2 492 soumissions anticipées dans les quatre cas, 313 projections préparées et 277 coefficients précalculés. D retient 3 574 paires au lieu de 1 529, avec 19 650 utilisations en cache contre 17 355. La place économisée en lectures s’accompagne de davantage de décompressions sur le test long. C scinde 1 415 lots sur le contrôle court, sans modifier la sélection ni le nombre de succès du cache. Les tampons privés sont joints avant publication, le calcul sur deux lots ajoute des lancements et une remise en ordre. La part masquée des E/S reste inconnue. Le préfiltre de B conserve deux parcours linéaires et une allocation, mais évite l’exponentielle sur les candidats éloignés. Les écarts de débit entre B et C sont petits et le volume de lectures varie. Le pilote seul ne permet pas de les attribuer à chaque changement.

## Retour en ordre inverse sur les trois entrées

Le premier essai C2 est interrompu, car la limite de 125 tokens coupe la proposition d’outil. Le rejeu C3 puis A3 utilise un plafond de 849 pour chacun des trois appels et laisse le modèle s’arrêter de lui-même. Les deux moteurs proposent un outil au premier appel et terminent le second sans outil. Les contextes suivants sont injectés depuis l’enregistrement. La suite sert à comparer les moteurs sur les mêmes données. Elle diffère de la session sur la capture.

Les deux bras produisent **126, 427 et 470 tokens** pour 3 772, 3 927 et 17 135 entrées, avec les mêmes 0, 3 712 et 3 840 reprises que la session. Les phases, textes, arguments d’outils, contextes assistant et fins des cinq générations, répétitions incluses, donnent la même empreinte SHA-256 `e42b21f0792349a40591e5a8a7d85eeb36791e86b6264c4d5a7f711ca9b0a629`.

| Mesure | A3 installé | C3 local |
|---|---:|---:|
| Décode par appel (tok/s) | 19,48 / 20,50 / 19,25 | 19,24 / 21,48 / 18,97 |
| Décode agrégé sur 1 020 intervalles (tok/s) | 19,78 | 19,98 |
| Durée du décodage (s) | 51,56 | 51,06 |
| Préremplissage des 17 282 nouveaux tokens (tok/s) | 170,77 | 160,89 |
| TTFT par appel (s) | 19,80 / 2,90 / 78,50 | 21,25 / 3,09 / 83,07 |
| Somme des durées moteur, hors outils et répétitions (s) | 152,99 | 158,72 |
| Deux répétitions du dernier appel à chaud (tok/s) | 19,34 / 19,03 | 20,12 / 20,25 |
| Pic moteur / MLX (Go) | 6,72 / 6,16 | 6,72 / 6,16 |

Le dernier appel lit environ 64,71 Mo par fragment intérieur sur A3 et 63,71 sur C3. C devance A sur les répétitions chaudes dans les deux ordres, mais le dernier appel avec reprise partielle change de sens. Sur la séquence de trois appels, la demi-seconde économisée sur le décodage est inférieur aux 6,21 s de préremplissage supplémentaires. Une seule séquence dans cet ordre ne permet pas de trancher l’effet du cache système, du GPU graphique et de la charge du poste.

## Parcours Agent avec les outils de l’app

Le [test de Rune](../../../apps/MLXL3Rune/src/pi_tests.rs#L666) utilise le composant pi de Trellis Desktop 3.0.4 installé et lance le serveur et son bridge. Les cinq messages passent par l’état de l’app, sans intervention dans la fenêtre de l’utilisateur. Le test vérifie les événements, la lecture de code.txt, le remplacement de CEDAR par PINE, le contenu final, la désactivation de la réflexion sur le dernier tour, le contexte de 131 072 et MTP inactif. Il impose la température zéro. Le préfiltre min-p de B ne s’applique donc pas ici. Le dernier tour produit un seul token et ne fournit aucun intervalle de décodage.

Le test initial `pi::tests::packaged_nano_agent_uses_tools --exact --ignored --test-threads=1 --nocapture` réussit avec A puis C, un test par configuration, 410 autres filtrés à chaque invocation. Les dossiers comportent un UUID. Dès le premier prompt, les comptes diffèrent (2 158 et 2 157 tokens). Les sorties comptent respectivement 124/294/80/159/1 et 124/204/95/180/1 tokens. La lecture et la modification réussissent, mais la comparaison directe de vitesse est écartée. Les traces Aui et Cui restent distinctes des essais suivants.

Pour contrôler l’effet du nom du dossier, une copie isolée du test de Rune utilise un chemin fixe recréé vide entre les moteurs et conserve la réflexion pour la comparaison. L’ordre passe à C puis A. Les deux moteurs utilisent le même exécutable de test `02edb23acd801e823b6b0c0b4a1a41abe229a6ca408b4096045cc3479cc162c4`.

Le dossier fixe se trouve sous la copie locale du projet, avec plus de contexte initial. Les entrées indiquées par l’Agent cumulent les requêtes d’un même tour. Les chiffres ci-dessous correspondent aux traces Aui2/Cui2. Le test vérifie chaque opération et l’état du fichier. Les réponses et les réflexions imprimées coïncident après exclusion des statistiques temporelles, SHA-256 `8db220af0110a3955177209f1193e6a76d325d3d4d4533103688f6907a45e97a`.

| Tour | Entrées | Reprises | Sorties | A installé (tok/s) | C local (tok/s) |
|---|---:|---:|---:|---:|---:|
| Salutation | 5 605 | 0 | 206 | 20,38 | 21,62 |
| Capacités | 5 823 | 5 504 | 260 | 19,74 | 21,69 |
| Lecture | 12 292 | 11 776 | 102 | 18,41 | 19,70 |
| Modification | 12 630 | 12 288 | 215 | 19,26 | 19,68 |
| Réflexion désactivée | 5 864 | 0 | 1 | — | — |

L’Agent rapporte `agent_timing=engine` sur les cinq tours. Pour agréger les vitesses de l’interface, on reconstitue la durée à partir des intervalles de chaque tour et du débit de ce tour. Les quatre premiers tours représentent 783 sorties et six requêtes, donc **777 intervalles**. Le tour final compte dans la durée totale mais ne contribue pas au débit. Le pic d’empreinte est lu via `proc_pid_rusage` (Darwin v4) toutes les 200 ms, en retenant le maximum de l’empreinte instantanée et du pic cumulé pour le processus du modèle. La fenêtre de l’app n’est pas instrumentée.

La répétition Aui3 puis Cui3 reproduit les mêmes compteurs, réflexions et textes. Les quatre tests réussissent, chacun avec 410 autres tests filtrés.

| Ordre | A installé (tok/s) | C local (tok/s) | Durée A / C des cinq tours (s) | Pic moteur A / C (Go) |
|---|---:|---:|---:|---:|
| C puis A | 19,59 | 20,82 | 115,04 / 111,88 | 6,73 / 6,71 |
| A puis C | 20,50 | 21,10 | 112,60 / 111,03 | 6,71 / 6,71 |
| Sur 1 554 intervalles par variante | **20,03** | **20,96** | **113,82 / 111,45** en moyenne | **6,73 / 6,71** au maximum |

Au retour, les quatre tours mesurables donnent 20,36 / 21,70 / 19,93 / 19,57 tok/s sur A et 21,38 / 22,21 / 20,15 / 20,06 sur C. L’écart agrégé observé est de **+4,6 %** et la durée moyenne des cinq tours diminue de **2,37 s**. La variation entre les passages du moteur installé atteint 0,91 tok/s. Deux passages par moteur ne suffisent pas à établir un gain stable. Le maximum de 22,21 tok/s reste sous la cible de 25. Ces résultats ne sont pas directement comparables aux 13,99 de la capture.

## Essai local et décision

Le lanceur local `build/ar25-1218/Trellis AR.command` utilise le [sélecteur de moteur de Rune](../../../apps/MLXL3Rune/src/engine.rs#L349) pour ouvrir Trellis Desktop avec le moteur local. Quitter Trellis avec ⌘Q avant de l’utiliser. Conserver Nano en AR, MTP désactivé. Pour revenir au moteur installé, quitter et rouvrir Trellis depuis Applications. La commande a passé sh -n, ShellCheck et les tests des arguments de lancement, y compris les refus si le moteur manque ou si l’app est déjà ouverte. Le lancement graphique manuel n’a pas été vérifié.

Les variables de C sont `MLXL3_NEMO_DECODE=32`, `MLXL3_NEMO_PIPELINE=concurrent`, `MLXL3_NEMO_DENSE=both`, `MLXL3_NEMO_GDP=1` et `MLXL3_NEMO_EXPERT_ROTATIONS=1`. D emploie `budget` et `scheduled` à la place des deux premières valeurs. B utilise le moteur local sans ces variables.

C reste facultatif. D est écarté du profil par défaut compte tenu du temps passé et de la compression observée. Le moteur installé et les préférences sont inchangés. Pour atteindre 25 tok/s avec les mêmes sorties, il reste à économiser environ 7,7 ms par intervalle sur le parcours Agent à 20,96 tok/s. Les piles observées justifient de mesurer séparément l’attente de lecture et les synchronisations de chaque couche avant d’accroître à nouveau le cache.
