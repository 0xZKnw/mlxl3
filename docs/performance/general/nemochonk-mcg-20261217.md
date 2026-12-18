# Mistral 5 Nano EXL3 : décodage MCG sur Apple M5

Essais locaux [09 à 46](../../../opti.md), à la suite du [profilage 08](nemochonk-decode-20261217.md). M5 24 Gio, MLX 0.32.2, `Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw` à la révision `9ae5d759dc913e1477eb2f6b006c8bad473cc962`. Les options concernent la [version de développement](../../modeles/nemochonk.md). L'application installée sert de témoin pour l'essai 09.

**Avec le même exécutable et six mesures sur secteur par configuration**, les tuiles réglées de MTP1 donnent [29,54 tok/s en comptage et 22,14 en français](#essai-37--comparaison-directe-avec-et-sans-mtp1), contre 23,01 sans MTP dans les deux cas. Sur [le début d’une fonction Python](#essai-40a--génération-de-code-python), le mode compact atteint 23,82 tok/s contre 20,17 sans MTP. Ces trois comparaisons portent chacune sur un seul prompt. Les [prototypes suivants](#essais-39-et-40b--quatre-lecteurs-tête-prédécodée-et-sélection-cpu) ont chacun leur propre témoin.

## Deux échecs numériques distincts

L'instruction « Explique en français, en trois paragraphes détaillés, comment se forme un arc-en-ciel. » occupe 26 tokens. Les positions ci-dessous incluent l'instruction et commencent à 1.

1. À la position 49, le moteur livré avait émis 23 tokens. Trois infinis en sortie de W2 de la couche 71 contaminaient les 262 144 scores. Le moteur conserve désormais l'entrée de ce bloc dense sans état. Si les scores sont invalides, il rejoue ce seul bloc avec une rotation et une mise à l'échelle de W2 en FP32, puis recalcule les scores. Il refuse un deuxième échec.
2. À la position 65, la première correction seule échouait sur le routeur de la couche 12. L'erreur venait de l'expert 428 de la couche 9. Ses 4 096 valeurs W1 avant rotation étaient finies (maximum absolu 855,85). Après rotation et pondération en FP16, une valeur NaN suffisait à contaminer les 768 sorties de W2. Le moteur calcule maintenant les deux rotations W1 sur le GPU et sélectionne, élément par élément, la valeur habituelle si elle est finie. Seule une valeur non finie utilise le calcul FP32 arrondi ensuite en FP16. Le test synthétique couvre le cas où une échelle nulle multiplie une valeur qui a débordé.

## Calcul et mémoire

Les dix experts sélectionnés restent les mêmes. Le lecteur charge les six tenseurs manquants de chaque paire W1/W2 dans des tableaux immuables. Chaque couche conserve la sélection courante, puis les experts les plus récents dans la limite de sa capacité. L'éviction libère la référence du cache ; MLX conserve les poids encore utilisés par un calcul. Le cache est local à une requête.

Le kernel habituel de produit matrice-vecteur sélectionne le bon tampon de poids selon la ligne de la grille. Les W1 sont traitées ensemble et les W2 par largeur K. Le mélange reçoit le résultat remis dans l'ordre du routeur. Les dépendances du graphe remplacent les attentes après chaque historique de convolution et chaque mise à jour GDP. L'attention et l'expert partagé peuvent s'exécuter pendant la lecture des poids routés.

## Protocole

La référence numérique utilise les projections individuelles avec les deux corrections. Le témoin de vitesse est l'exécutable 2.0.67 livré avec Desktop 3.0.1 b137. Chaque commande `nemo` ouvre un processus avec un répertoire temporaire, utilise le décodage glouton et vérifie les identifiants et le texte. Le chronomètre de décodage mesure les intervalles entre tokens émis, hors premier token et EOS. Le délai jusqu'au premier token exclut le chargement.

Les traces locales sont dans `build/nemochonk-20261217/09/` : instrumentation `locate*.patch`, journaux d'échec `locate*.log`, test GPU `physical-*.log`, sources `source2.patch` et `grouped2.rs`, configurations `configs/`, résultats `*-ledger.jsonl`. Les essais interrompus ne participent pas aux médianes.

## Vérification numérique

Sur le M5, les 11 répartitions possibles de K1 et K2 parmi les dix experts ont produit les mêmes valeurs que les projections individuelles, à froid puis à chaud. Sur les 89 positions de l'arc-en-ciel, le mode différé et les trois modes groupés (10, 32, 64) ont produit chacun les mêmes 262 144 scores finis par position, bit à bit, que la référence corrigée. Les états GDP, les historiques Q/K/V et les caches d'attention ont été comparés aux positions 1, 26, 49, 65 et 89. Cette comparaison porte sur les chemins du moteur local. Elle ne mesure pas l'écart de quantification avec le modèle d'origine.

## Choix de la capacité

Pilote `pilot1` sur le binaire `engine2` : 19 tokens d'entrée, 24 tokens émis, 23 intervalles. Les deux contrôles individuels synchrones encadrent les quatre variantes. Une mesure par variante suffit ici pour choisir laquelle comparer plus longuement à l'installation.

| Mode | Décodage (tok/s) | Premier token (s) | Pic MLX (Go) | Pic d'empreinte processus (Go) |
|---|---:|---:|---:|---:|
| Référence corrigée | 3,743 et 3,757 | 6,13 (médiane) | 4,20 | 4,52 |
| Différé | 3,996 | 5,25 | 4,21 | 4,52 |
| Groupé, 10 paires | 7,266 | 3,60 | 4,63 | 4,99 |
| Groupé, 32 paires | 7,829 | 3,29 | 5,52 | 5,90 |
| Groupé, 64 paires | 7,609 | 3,37 | 6,81 | 7,18 |

Le cache de 32 paires a servi 6 874 des 11 760 sélections, préremplissage compris. Avec 64 paires, il en a servi 8 048 pour 1,28 Go d'empreinte supplémentaire. Les mesures de ce pilote ne permettent pas de départager finement leurs débits. Le choix de 32 paires limite la mémoire. L'écart entre le mode différé et le mode groupé inclut à la fois les lectures parallèles, la réutilisation des poids et les projections par lots.

Sur l'arc-en-ciel complet (`quality3`, 26 + 64), la référence corrigée a produit 3,68 tok/s et le mode 32 a produit 6,77 tok/s. Le moteur installé s'arrêtait au bout de 23 tokens ; ces passages uniques de qualification ne donnent donc aucune comparaison directe de vitesse avec lui sur les 64 tokens.

## Comparaison avec le moteur installé

Essai 09h sur secteur, sans MTP. Une chauffe de chaque, puis trois séries ABBA sur la question de comptage du profil 08. Les 24 identifiants et le texte sont identiques à chaque passage.

| Mesure | A : installé | B : `engine2`, mode 32 |
|---|---:|---:|
| Décodage médian, 6 passages | 5,42 tok/s | 12,79 tok/s |
| Extrêmes | 3,73–5,89 tok/s | 7,52–13,68 tok/s |
| Premier token médian hors chargement | 4,50 s | 2,18 s |
| Préfixe français, 2 passages | 5,64 tok/s | 12,91 tok/s |

B gagne les six paires de comptage, avec des rapports allant de 1,74 à 2,57. Les deux moteurs accélèrent après les deux premières paires. L'utilisateur a signalé avoir quitté Roblox pendant la campagne, sans horodatage précis. Le rapport des médianes (2,36) décrit cette série et ne suffit pas à prévoir le gain sur une machine au repos.

## Essai 10 : budget de 12 Go

Les 896 paires du mode 32 servent de point de comparaison. Le moteur lit maintenant 6 144 octets par entrée du vocabulaire et garde les valeurs K/V telles que produites par leurs projections. Les multiplications d'attention restent en FP32. Les caches des 28 couches sont limités en octets, en tenant compte des deux tailles de W2. Le [budget détaillé](../../modeles/nemochonk.md#budget-du-moteur-mcg) inclut une réserve pour les opérations en cours.

Le test de remplissage a forcé 240 sélections distinctes par couche sur les vrais poids. Il a conservé **5 147 paires** (165 à 200 par couche) et les 32 états GDP, avec les huit caches KV à 2 048 positions. Chaque historique avait 2 047 positions synthétiques, suivies d'une projection réelle. L'attention et le contenu du KV élargi sont identiques bit à bit à la référence FP32. Le KV occupe 16 Mio au lieu de 32 Mio. Pic MLX 9,86 Go, empreinte maximale du processus 10,25 Go dont une part importante de mémoire compressée par macOS. Ce test mesure une capacité de stockage ; il ne valide pas 2 048 pas réels de génération.

Le test numérique de 89 positions a été repris face aux projections individuelles avec KV en FP32. Comparaisons des 262 144 scores à chaque position, des états et du KV aux cinq points de contrôle : aucune différence. Six lignes d'embeddings, dont les deux bornes, ont été comparées à la table résidente.

### Débit du cache étendu

Essai `engine3`, une chauffe de chaque, ABBA trois fois pour le comptage et une fois pour la prose. Cette campagne utilise la lecture des embeddings à la demande dans les deux modes. Les deux modes ont produit les mêmes identifiants et le même texte. Le taux de succès inclut le prompt.

| Cas | Capacité | Paires retenues en fin de requête | Succès | Pic du processus | Médiane |
|---|---|---:|---:|---:|---:|
| Comptage, 19 + 24 | 32 | 896 | 58,5 % | 4,28 Go | 16,52 tok/s |
| Comptage, 19 + 24 | `budget` | 3 306 | 71,9 % | 7,69 Go | 14,41 tok/s |
| Français, 26 + 64 | 32 | 896 | 61,2 % | 4,28 Go | 14,36 tok/s |
| Français, 26 + 64 | `budget` | 4 186 | 80,3 % | 8,93 Go | 13,84 tok/s |

Le cache étendu réduit les lectures et perd les huit comparaisons de débit. Sur la prose, le moteur a enregistré 162 788 et 182 516 décompressions avec le cache étendu, zéro en mode 32. La compression mémoire est une explication plausible ; la série n'isole pas son coût de celui des allocations et de la gestion des listes d'experts.

### Contexte presque plein

Avec 2 032 tokens d'entrée et 9 tokens de réponse avant EOS, `engine3` a atteint 2 041 positions réelles en mode `budget`. La réponse à la question sur la capitale de la France, précédée de mots tirés dans une petite liste, correspond au contrôle court (texte et identifiants). Le KV occupait 16 719 872 octets et le processus a culminé à 8,80 Go. Le premier token est arrivé après 108,91 s hors chargement. Les logits de cette séquence longue n'ont pas été comparés.

Ce passage a échoué au critère de remplissage prévu : 3 777 paires retenues, pour une cible supérieure à 4 200. Le cache a servi 98,06 % des sélections. Une longue entrée répétitive ne garantit pas que le routeur demandera assez d'experts distincts pour remplir toutes les couches. Traces : `build/nemochonk-20261217/10/full-00.log`, `full-00.txt` et `full-ledger.jsonl`.

### Comparaison avec 64 paires par couche

Sur le même exécutable, avec une nouvelle chauffe et les mêmes contrôles de sortie, 64 paires par couche donnent 1 792 paires au total. Le pic d'empreinte atteint 5,58 Go. Aucune compression du processus n'a été relevée en 32 ou 64.

| Cas | 32 paires | 64 paires | Nombre de paires de mesures |
|---|---:|---:|---:|
| Comptage, 19 + 24 | 15,40 tok/s | 13,97 tok/s | 6 |
| Français, 26 + 64 | 13,13 tok/s | 13,84 tok/s | 2 |

Le résultat du comptage favorise 32 sur les six passages. Le résultat français favorise 64 sur deux passages, avec un contrôle 32 plus lent que lors de la comparaison précédente. Les médianes de ces deux séries restent séparées.

La contre-vérification française a commencé par 64, avec une chauffe de chaque mode puis trois blocs 64/32/32/64. Les médianes sont 14,11 tok/s pour 32 et 14,29 pour 64. Avec 64, quatre paires sur six sont gagnées, dont les deux comparaisons du même bloc dans un seul des trois blocs. L'écart reste incertain. Le réglage automatique retenu à ce stade est 32.

## Essai 11 : budget de 10 Go et coût des lectures

L'empreinte maximale du processus cible 10 000 000 000 octets, avec les mêmes réserves qu'en 10. Les experts ont une limite de 192 Mio par couche, réduite en fonction de l'empreinte mesurée au chargement. Les modes 32 et 64 étaient déjà en dessous de cette limite. La réduire ne modifie donc pas leur nombre d'experts.

Pour les 14 336 paires de ce checkpoint, les deux treillis sont consécutifs (1 179 648 ou 1 572 864 octets), les quatre vecteurs d'échelles également (19 456 octets). `engine5` vérifie les intervalles au chargement, lit deux plages par défaut de cache dans deux buffers neufs, puis crée six vues. Le lecteur réutilise les threads de la file système de macOS. L'ancien chemin allouait six buffers par paire et créait jusqu'à quatre threads dans chaque couche avec des experts manquants.

Le test de remplissage forcé conserve 3 769 paires et 16 Mio de KV à 2 048 positions pour un pic de 8,35 Go du processus et 7,97 Go côté MLX. macOS a encore compressé des pages (5,61 Go logiques). Cette mesure inclut les autres tests du même processus ; les comparaisons de débit démarrent un processus par requête.

Les contrôles comprennent la lecture d'un fichier synthétique aux deux largeurs de treillis, une troncature après inspection, le rejet d'une fusion à cheval sur deux handles, la comparaison des projections K1/K2, des logits et des états comme en 10. Les résultats sont conservés dans `build/nemochonk-20261217/11/`.

### Où le décodeur attend

Sur `engine5`, les 20 contrôles CLI et bridge sont conformes aux sorties de référence. Une garde de concurrence a interrompu la série après le onzième passage. Les onze sorties ont été vérifiées et les neuf autres requêtes exécutées séparément avant les mesures. Les sondes suivantes portent sur les intervalles entre tokens émis, hors premier token et EOS. Chaque ligne représente un passage instrumenté, sauf les deux passages indiqués en mode 32.

| Tâche et lecteur | Capacité par couche | Paires absentes/token | Plages demandées/token | Allocation et lecture (ms/token) | Attente au routage (ms/token) |
|---|---:|---:|---:|---:|---:|
| Comptage, séparé | 32 | 91,48 | 548,87 | 17,50 | 33,83 |
| Comptage, groupé | 32 | 91,48 | 182,96 | 8,69 et 7,50 | 34,49 et 33,87 |
| Comptage, groupé | 64 | 51,96 | 103,91 | 13,48 | 34,62 |
| Comptage, groupé | `budget` | 38,13 | 76,26 | 14,92 | 37,33 |
| Français, séparé | 32 | 101,86 | 611,14 | 17,32 | 33,76 |
| Français, groupé | 32 | 101,86 | 203,71 | 13,54 et 13,73 | 33,51 et 34,80 |
| Français, groupé | 64 | 68,46 | 136,92 | 12,64 | 34,44 |
| Français, groupé | `budget` | 41,21 | 82,41 | 14,57 | 39,63 |

La recherche et l'éviction dans le cache coûtent au plus 0,34 ms/token dans ces sondes. En comptage, le passage de 32 à 64 réduit le nombre de paires absentes de 43 %, mais leur coût moyen par paire passe de 82–95 à 259 µs. Les deux modes ont zéro compression relevée. Le mode `budget` a subi 33 475 décompressions en comptage et 275 113 en français, sans swap-in comptabilisé. Ces observations distinguent les deux régimes. Les temps de routage incluent le travail GPU précédent qui doit se terminer avant la lecture des scores.

### Démarrer le routage avant de construire le graphe d'attention

Le routeur et l'attention utilisent la même entrée de couche. `engine6` soumet les scores du routeur au GPU pendant que le CPU construit le graphe d'attention. Il garde également une copie CPU des biais constants (28 × 512 valeurs FP32, 56 Kio). Le CPU attend encore les scores avant de sélectionner les dix experts. La sélection, les poids et leur ordre sont inchangés.

Les quatre tests GPU, les cinq tests CLI et les quinze requêtes de qualification ont réussi. En remplissage forcé, la limite de 192 Mio par couche permet de conserver 3 862 paires, 32 états GDP et les huit caches KV de 2 048 positions à 8,55 Go de pic processus. La différence de capacité avec le remplissage précédent découle de la réserve ajustée à l'empreinte initiale.

Pilote à 32 paires par couche, ordre `engine5`, `engine6`, `engine6`, `engine5` : médianes de 16,10 et 16,24 tok/s en comptage, 14,49 et 14,80 en français. Deux passages par variante ne suffisent pas pour isoler un gain. L'attente mesurée au routage varie peu (environ 34 ms/token).

### Lectures disque mesurées depuis macOS

`io_probe.py` observe `ri_diskio_bytesread` du processus `engine5` via `proc_pid_rusage` toutes les 4 ms environ. Il vérifie la taille cumulée du texte d'après les octets Tekken de chaque token. Les douze passages comportent toutes les transitions de la première émission à l'avant-dernière : 22 intervalles en comptage, 62 en français. Ordre : 32, 64, `budget`, `budget`, 64, 32. Le cache système reste actif.

| Capacité | Comptage, Mo lus par intervalle | Français, Mo lus par intervalle |
|---|---:|---:|
| 32 | 54,52 puis 0,00 | 46,33 puis 43,90 |
| 64 | 56,30 puis 56,54 | 47,80 puis 47,58 |
| `budget` | 56,28 puis 56,39 | 49,73 puis 50,28 |

Au dernier passage du comptage, le compteur valait 930 418 688 octets à la première émission et n'a augmenté sur aucun des 22 intervalles. Le moteur a alors atteint 16,09 tok/s, contre 14,46 au premier passage. À 64, le moteur évite davantage de copies depuis les fichiers, mais la part réellement imputée au disque reste élevée. Ce résultat est compatible avec une concurrence entre cache d'experts et cache de fichiers en mémoire unifiée. Le compteur inclut les autres lectures du processus. Il ne mesure ni les accès physiques aux cellules du SSD ni le temps bloqué sur chaque lecture. Aucun swap-in du processus n'a été comptabilisé.

### Lectures parallèles d'un expert

Dans [Strata, `ExpertStream::read_part`](https://github.com/Niko1221/Strata/blob/4f07a6b1821ddb9f367ed113d68341d7761b1ceb/engine/metal/src/engine/stream.cpp#L311-L371), plusieurs lecteurs peuvent se partager un expert. Le réglage amont par défaut est une seule partie. Pour MCG, l'option `split` répartit les deux moitiés d'un bloc de treillis entre les lecteurs disponibles quand il manque une ou deux paires. Chaque moitié fait 576 ou 768 Kio. Les échelles sont lues en une fois. Le moteur attend la fin de toutes les lectures avant de rendre les vues disponibles. Il conserve les fichiers EXL3 et le cache de fichiers macOS.

Les 20 requêtes CLI et bridge de `engine7` sont conformes. Le lecteur a effectivement scindé 451 des 1 195 paires absentes en comptage et 940 sur 4 313 en français, à 64 paires par couche. Les sondes montrent 13,48 → 13,86 ms/token de lecture en comptage et 12,61 → 12,66 ms/token en français. Chaque paire scindée ajoute une plage à valider et à lire, sans réduire le volume demandé. Sur un bloc ABBA sans instrumentation, les médianes de deux passages sont respectivement de 15,70 → 15,65 et 15,72 → 15,66 tok/s. Aucun gain observé sur les quatre paires ; l'écart de 0,34 % est trop faible pour conclure à une régression. L'option reste expérimentale et le lecteur `packed` reste actif par défaut.

### Comparaison finale du réglage par défaut

Sur M5 24 Gio, le moteur choisit 32 paires par couche. Le témoin est `engine4`, la version locale déjà optimisée de l'essai 10. `engine7` ajoute le budget de 10 Go, le lecteur `packed`, le lancement anticipé des scores et la copie CPU des biais. Le découpage `split` est désactivé. Les deux versions gardent 896 paires, avec exactement les mêmes identifiants, textes et nombres de succès. Le changement de budget ne limite pas la capacité à ce réglage.

Une chauffe par version et par tâche, puis trois blocs A/B/B/A, un processus par passage. Les débits et les temps sont les médianes des six passages de chaque version. Les pics correspondent au maximum sur les six processus.

| Tâche | Version | Décodage (tok/s) | Chargement (s) | Premier token avec chargement (s) | Pic processus (Go) |
|---|---|---:|---:|---:|---:|
| Comptage, 19 + 24 | `engine4` | 15,85 | 0,761 | 1,950 | 4,27 |
| Comptage, 19 + 24 | `engine7` | **16,27** | 0,796 | 1,961 | 4,39 |
| Français, 26 + 64 | `engine4` | 14,59 | 1,046 | 2,924 | 4,27 |
| Français, 26 + 64 | `engine7` | **15,52** | 1,096 | 2,829 | 4,39 |

`engine7` gagne les douze comparaisons de décodage. En français, le rapport des médianes donne **+6,42 %** (+5,61 à +6,76 % par paire). En comptage, il donne **+2,69 %**, avec plus de variation (+1,40 à +10,80 % ; le dernier témoin descend à 14,79 tok/s). Le chargement initial prend 35 à 51 ms supplémentaires. Le pic d'empreinte augmente d'environ 0,12 Go. Aucune compression ni entrée de swap n'a été comptabilisée pour les deux versions pendant ces passages.

Ces débits représentent environ 38 à 40 % du plafond optimiste de 40,7 tok/s obtenu en supposant une seule lecture de 2,82 Go par étape à 114,9 Go/s. Ce calcul exclut les relectures, les attentes et le calcul GPU. Les résultats s'appliquent aux deux prompts et à la composition testée sur cette machine. Les mesures et leurs empreintes sont dans `build/nemochonk-20261217/11/final7.json`, `final7-{count,fr}-ledger.jsonl` et `sources7.sha256`.

### Contexte long sous 10 Go

En mode `budget`, `engine7` a traité le même prompt de 2 032 tokens que l'essai 10d, puis émis les neuf mêmes tokens et EOS. Le KV des 2 041 positions occupe 16 719 872 octets. Le cache a servi 96,22 % des sélections et conservé 3 368 paires. Le pic d'empreinte atteint **8,26 Go** (pic MLX 7,46 Go). La compression reste active : 3,53 Go logiques au pic et 404 263 décompressions comptabilisées. Le processus n'a enregistré aucune entrée de swap.

Le préremplissage reste lent : 104,87 s jusqu'au premier token après 1,10 s de chargement. La question sur Paris vient à la fin du prompt. Ce contrôle vérifie la continuité de la génération et le budget. La parité des logits sur toutes les positions longues et la capacité à retrouver une information enfouie restent à vérifier. Traces : `11/quality-long7-ledger.jsonl` et `11/quality-long7-00.log`.

## 18 décembre — cache adaptatif, prélecture et calcul des experts résidents

Essai local 12, `engine8` (`564f82040bf053e5d7d455416be34f11dcbed0e739eea3b63cae601b4161ac04`), M5 24 Gio, MLX 0.32.2, sur batterie. Le mode par défaut reste `off`. Les [options du moteur](../../modeles/nemochonk.md#essais-de-cache-et-de-prélecture-moteur-local) nécessitent le mode groupé 32. Aucun changement de quantification, du nombre d’experts ou de la limite de 2 048 positions.

### Contrôles numériques

Pour les 26 tokens de l'instruction en français et les 63 positions suivantes, chaque variante a produit 89 vecteurs de 262 144 logits finis, identiques bit pour bit à ceux des projections individuelles. Même résultat pour les états GDP, les historiques de convolution et les clés et valeurs reconverties en FP32 aux positions 1, 26, 49, 65 et 89. Le passage de secours du bloc dense reste nécessaire à la position 49.

| Variante | Cibles finales par couche | Paires utilisées / préchargées | Lots scindés |
|---|---:|---:|---:|
| `adaptive` | 28–74 | 0 / 0 | 0 |
| `ahead` | 32 | 2 527 / 4 157 | 0 |
| `overlap` | 32 | 0 / 0 | 1 667 |
| `all` | 28–74 | 2 059 / 3 699 | 1 415 |

Le test des projections individuelles couvre les onze répartitions possibles entre W2 K1 et K2 et, pour chacune, un à neuf experts déjà présents. Les cas à un et neuf gardent le lot unique. Les tests de lecture vérifient les octets de poids, le rejet d’une plage hors fichier, l’abandon d’une prédiction inutile et la récupération après échec d’un `pread` asynchrone. Une seconde erreur à la demande remonte à l’appelant.

Les soumissions GPU et les prélectures sont comptées au niveau du moteur. Une paire utilisée a pu attendre la fin d'une lecture. Une paire inutilisée peut avoir été lue depuis le cache système. Ces compteurs ne suffisent donc pas à établir un gain de vitesse.

### Résultats CLI et bridge

Les cinq configurations ont reproduit les sorties archivées d’`engine7` : mêmes identifiants de tokens et mêmes textes pour 15 requêtes CLI, mêmes textes pour 10 requêtes bridge. Trois configurations invalides ont été refusées avant émission. Les interruptions dues aux compilations externes et les reprises figurent dans `opti.md`, essai 12d.

| Requête complète | Paires lues en `off` | `adaptive` | `all` : à la demande + en avance | Pic du processus CLI en `all` |
|---|---:|---:|---:|---:|
| Comptage, 42 positions | 4 886 | 4 120 | 3 125 + 1 992 = 5 117 | 5,54 Go |
| Français, 89 positions | 9 664 | 7 565 | 5 506 + 3 699 = 9 205 | 5,89 Go |
| Paris, 22 positions | 2 597 | 2 466 | 1 841 + 979 = 2 820 | 5,02 Go |

En français, le cache adaptatif seul réduit les lectures de paires de 21,7 % et conserve 1 529 paires à la fin, contre 896 avec la capacité fixe. Le réglage change à la fois la taille et la sélection des entrées conservées. La prélecture déplace une partie des lectures plus tôt, mais ajoute des lectures inutilisées. En comptage et sur Paris, le total du mode combiné dépasse celui du témoin. La comparaison de débit sur secteur et la qualification sur contexte long restent à faire.

## Essai 13 : débit sur batterie sans MTP

M5 24 Gio, MLX 0.32.2, batterie de 93 à 87 %, économie d’énergie désactivée. Même checkpoint et mêmes exécutables que pour les essais 11–12. Le moteur produit un token à la fois en mode glouton, avec les dix experts et sans décodage spéculatif. `ahead` anticipe des lectures de poids uniquement.

Une chauffe par configuration et par tâche, puis trois blocs aller-retour en faisant tourner l’ordre des variantes. Les 60 générations mesurées ont reproduit les textes et identifiants attendus. Débit médian de six passages par case, hors chargement et préremplissage : 63 intervalles pour le français (26 + 64 tokens), 23 pour le comptage (19 + 24). Les pics mémoire et les lectures concernent ici le français. Médiane des octets lus imputés au processus par macOS, sur les 62 intervalles observables avec la sonde de l’essai 11.

| Version et réglage | Français (tok/s) | Comptage (tok/s) | Pic processus (Go) | Lectures (Mo/intervalle) |
|---|---:|---:|---:|---:|
| `engine7`, 32 | 19,39 | — | 4,39 | 46,96 |
| `engine8`, 32 | 18,97 | 19,18 | 4,39 | 46,46 |
| `engine8`, `adaptive` | **19,50** | **19,36** | 5,88 | 49,46 |
| `engine8`, `ahead` | 18,18 | — | 4,39 | 49,87 |
| `engine8`, `overlap` | 19,22 | — | 4,39 | 46,84 |
| `engine8`, `all` | 18,86 | — | 5,89 | 56,00 |
| `engine8`, `budget` | 17,91 | 18,31 | 8,14 | 52,03 |

En français, `adaptive` varie de 18,33 à 19,59 tok/s et `engine7` de 18,52 à 19,53. Leur écart de médianes de 0,6 % est trop petit pour conclure à un gain. Avec `budget`, les six passages sont plus lents qu’avec `adaptive`. Le cache étendu conserve 3 574 paires, mais la compression du processus atteint 3,72 Go logiques au pic et le compteur de décompressions atteint 194 979 en médiane. Le cache adaptatif conserve 1 529 paires et sa médiane de décompressions est nulle. L’empreinte du moteur ne représente qu’une partie de la mémoire que se partagent les applications, le GPU et le cache de fichiers macOS.

Le système a enregistré 1 004 pages de swap sortantes pendant la campagne, sans attribution à un processus particulier. Aucune entrée de swap n’a été imputée aux processus mesurés. Ces essais sur batterie ne permettent pas de conclure à une différence avec le secteur. Données locales : `build/nemochonk-20261217/13/{ledger.jsonl,summary.json,inputs.sha256}`.

## Essai 14 : projections MCG et coefficients fixes

Sur M5, `engine9` prépare les trois kernels de chaque projection hors experts et conserve les vues des treillis. Il calcule les coefficients fixes une fois au chargement. Les 313 projections sur 14 formes donnent les mêmes résultats au bit près sur le stimulus de contrôle. Les 277 coefficients précalculés et les projections préparées ensemble passent la comparaison des logits et des états de l’essai 12 ainsi que les deux CLI et le bridge français.

Mesures sur batterie, sans MTP, après chauffe, trois blocs A/B/B/A par prompt, cache adaptatif dans les deux cas. Chaque cellule donne la médiane de six processus. Le premier token inclut le chargement.

| Cas | `engine8` (tok/s) | `engine9 both` (tok/s) | Premier token (s) | Pic processus candidat (Go) |
|---|---:|---:|---:|---:|
| Français 26 + 64 | 18,16 | 18,90 | 2,76 → 2,68 | 5,88 |
| Comptage 19 + 24 | 18,76 | 19,49 | 2,26 → 2,17 | 5,53 |

Les douze paires favorisent `engine9`. En français, le témoin varie de 17,60 à 18,82 tok/s et reste en dessous de la médiane de l'essai 13. Le gain de 4,10 % sur cette série concerne la combinaison des changements. Il ne permet pas de prédire le débit d'une autre session. Données : `build/nemochonk-20261217/14/engine9-both-{pilot,confirm}.jsonl`, `inputs9.sha256`, `sources9.sha256`.

## Essai 15 : récurrence GDP

`engine10` ajoute aux options de l’essai 14 un kernel pour les 32 couches GDP. Chaque groupe SIMD garde 16 colonnes de l’état pendant les trois corrections et la lecture. La décroissance reste séparée. Le premier essai en FP32 a échoué dès le premier élément de l’état. Le produit externe de rang un de MLX 0.32.2 sur M5 tronque ses opérandes en TF32. Sur 196 608 produits finis, cette troncature reproduit toutes les valeurs observées, contre 50 175 pour l’arrondi au plus proche. Seul ce produit reprend la troncature. Le kernel corrigé passe huit pas successifs contre les opérations MLX, puis les mêmes contrôles sur modèle que l’essai 14.

Sur batterie (80 → 77 %), mêmes prompts et trois blocs A/B/B/A après chauffe. Le témoin reste `engine8 adaptive`. Les douze comparaisons favorisent la combinaison. Les écarts entre essais 14 et 15 ne mesurent pas la contribution isolée du kernel GDP.

| Cas | `engine8` (tok/s) | `engine10` (tok/s) | Premier token avec chargement (s) | Pic processus candidat (Go) |
|---|---:|---:|---:|---:|
| Français 26 + 64 | 17,74 | 19,65 | 2,71 → 2,60 | 5,88 |
| Comptage 19 + 24 | 18,37 | 19,40 | 2,26 → 2,26 | 5,52 |

Traces locales : `build/nemochonk-20261217/14/` : `component10.log`, `tf32.log`, `component10b.log`, `engine10-first-00.log`, `engine10-both-{pilot,confirm}.jsonl`, `sources10b.sha256`, `inputs10.sha256`.

## Essai 16 : lancer le travail partagé avant d'attendre les scores

Avec `scheduled`, le moteur soumet les calculs indépendants du choix des experts dès que leur graphe est prêt. Il peut ensuite lire les scores en attendant uniquement leur événement MLX. Chaque couche fait toujours une seule sélection de dix experts et lit les poids après cette sélection. Le test vérifie les 2 492 soumissions anticipées sur 89 positions et leur absence sur le chemin de référence. Les contrôles numériques de l’essai 15 et les réponses CLI et bridge restent conformes.

Sur batterie, six mesures par version et prompt, après chauffe. Trois blocs aller-retour, en changeant la version qui passe en premier à chaque bloc. `engine10` et `engine11` utilisent les mêmes projections et le même kernel GDP.

| Version | Français (tok/s) | Comptage (tok/s) | Premier token FR, chargement compris (s) | Pic FR (Go) |
|---|---:|---:|---:|---:|
| `engine8 adaptive` | 18,11 | 18,21 | 2,69 | 5,88 |
| `engine10 adaptive` | 19,60 | 19,85 | 2,62 | 5,87 |
| `engine11 scheduled` | **20,84** | **21,63** | 2,53 | 5,88 |

`engine11` devance les deux autres versions sur chaque paire. Les extrêmes sont 20,20–21,49 tok/s en français et 20,01–21,98 en comptage. Le volume de lectures imputé au processus varie peu en français entre `engine10` et `engine11` (53,23 et 53,17 Mo par intervalle). Sur deux passages instrumentés distincts, le temps du routage passe de 21,43 à 17,21 ms/token et celui des lectures de 14,39 à 14,36. Le premier inclut du travail antérieur et dépend de l’endroit où commence l'attente. Il ne mesure pas à lui seul le gain de bout en bout.

Données locales : `build/nemochonk-20261217/14/engine11-{pilot,confirm}.jsonl`, `sources11.sha256`, `inputs11.sha256`, `rainbow11.log`, `fallback11.jsonl`.

## Essai 17 : rotations des experts

`engine12` lit les vecteurs d’échelle de chaque expert à leur emplacement d’origine. Un groupe de huit threads transforme 128 valeurs. Le kernel prépare aussi l’ordre d’entrée du produit quantifié. À la sortie de W1, il calcule les deux rotations nécessaires au traitement des débordements puis applique l’activation. Les deux largeurs de W2 restent séparées et le moteur restitue les dix lignes dans l’ordre du routeur avant la pondération.

Le test synthétique couvre des lots de 1, 3 et 10 lignes, avec entrée commune ou individuelle. Il inclut un débordement à 128 000 et vérifie le repli pour une échelle nulle et une non nulle. Le test sur checkpoint compare les onze répartitions de largeurs et les sous-lots à la référence individuelle. Traces : `build/nemochonk-20261217/14/{component12,groups12}.log`.

Les contrôles sur le parcours complet passent avec les autres options activées : 313 projections, 89 positions de logits et cinq comparaisons d’état, deux générations CLI et une génération bridge. Les mesures suivantes utilisent le même ordre alterné qu’en 16, sur batterie (69 → 65 %).

| Version | Français (tok/s) | Comptage (tok/s) | Premier token FR, chargement compris (s) | Pic FR (Go) |
|---|---:|---:|---:|---:|
| `engine8 adaptive` | 18,63 | 19,31 | 2,74 | 5,89 |
| `engine11 scheduled` | **22,28** | 22,87 | 2,55 | 5,89 |
| `engine12 scheduled`, rotations activées | 21,67 | **23,38** | 2,53 | 5,88 |

`engine11` franchit 22 tok/s sur quatre passages français et cinq passages de comptage sur six. Ses deux premiers passages français donnent 20,98 et 20,03 tok/s, puis les quatre suivants 22,22 à 22,84. Le témoin progresse aussi. `engine12` devance `engine11` trois fois sur six en français et cinq fois en comptage. Le temps CPU utilisateur moyen par intervalle, en médiane sur les six processus français, passe de 14,66 à 12,87 ms. Cela ne garantit pas une réduction équivalente du temps écoulé.

Traces locales : `build/nemochonk-20261217/14/engine12-{pilot,confirm}.jsonl`, `sources12.sha256`, `inputs12.sha256`, `final12.jsonl`.

### Confirmation avec un seul binaire candidat (17b)

Sur batterie (65 → 62 %), les six mesures par configuration de `engine12` donnent **21,60 / 21,74 tok/s** en français et **22,12 / 22,56 tok/s** en comptage, rotations désactivées / activées. Le témoin `engine8` donne 18,42 et 18,73. Aucun passage français ne retrouve les 22 tok/s de `engine11`. Le moteur avec rotations retrouve les deux codes attendus à 1 015 et 2 000 tokens d’entrée ; la parité numérique en contexte long reste à vérifier. Traces : `14/check12.jsonl`, `14/evidence12.json`.

## Essai 19 : tête MTP de l’export Shelf 3.25bpw

La [branche de poids](https://huggingface.co/kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8/tree/791d8242d4a87ee782be21033d3b712e08f8886c) fournit les 4 142 tenseurs MTP dans le sixième fichier. `scripts/nemo_mtp.py` garde les octets et les dtypes, et reconstruit les offsets. La [spécification Shelf](https://github.com/kusuriya-labs/shelf/blob/3a5db4ec195cb6c31392fd910f6745c696d836dc/include/shelf/quantization/exl3/exl3_int8.h) impose une permutation de tuile particulière, le multiplicateur `0x00dcd12d` et le pas `887/32768`. Les tenseurs indiquent 3 bits pour W1, 3,5 pour W2 et 6 pour les projections d’attention, le FFN partagé et la projection d’entrée. Le moteur charge la tête avant de fixer le budget du cache des experts de la cible.

Les fichiers `tekken.json` et `params.json` sont identiques dans les deux exports (SHA-256 et identifiant de blob Git respectivement). Le calcul suit le [bloc MTP de Mistral](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mtp.py). Le cache auxiliaire associe la sortie normalisée de la cible à la position *t* avec l’embedding du token confirmé à *t+1*. Pendant la lecture du prompt, seules les clés et valeurs du bloc sont utiles. En génération, la tête propose un token. Un passage complet de la cible vérifie la proposition, avec priorité au plus petit ID en cas d’égalité. Une proposition refusée ne modifie aucun état de la cible.

Tests M5, MLX 0.32.2, options de 17b avec rotations :

- Le kernel Metal reproduit exactement 384 produits scalaires entiers mis à l’échelle sur trois matrices synthétiques. Le test utilise les fonctions de dépaquetage CPU et la disposition de Shelf.
- Le contrôle de la cible compare 89 vecteurs de 262 144 logits finis bit à bit et cinq positions pour les états persistants. Il ne valide pas les logits de la tête contre une exécution ROCm indépendante.
- La CLI retrouve les mêmes IDs et octets qu’en 17b. Accords : 29/63 pour l’arc-en-ciel, 22/23 pour le comptage et 8/9 pour la capitale de la France (EOS compris). Le bridge reproduit le dernier résultat après quatre tours sans MTP.

Traces locales : `build/nemochonk-20261217/19/{sources.sha256,check.jsonl,cli.jsonl,clibridge.txt,kani2.log}`. [Mode d’emploi](../../modeles/nemochonk.md#tête-mtp-de-shelf-expérimental-moteur-local).

### Coût de la vérification séquentielle

Sur M5 24 Gio, batterie 57 → 56 %, le même binaire local (`d6df0728659ff46c3a70c934b7ff0e9cd8e9874e7bef8ceb8550cb61489c65b5`) exécute les deux configurations. Une chauffe par tâche et configuration, puis quatre passages mesurés par configuration en ordre ABBA BAAB, inversé pour le comptage. Médianes des débits de décodage et du délai avant le premier token, chargement compris ; pics mémoire maximums. Aucun swap entrant du processus ni alerte thermique relevés. Journal : `19/cost.jsonl`.

| Tâche | MTP | Débit (tok/s) | Premier token (s) | Pic processus (Go) | Pic MLX (Go) |
|---|---|---:|---:|---:|---:|
| Français | Désactivé | 22,56 | 2,38 | 5,88 | 5,55 |
| Français | Activé | 18,44 | 3,06 | 7,31 | 6,95 |
| Comptage | Désactivé | 22,59 | 2,08 | 5,53 | 5,20 |
| Comptage | Activé | 18,10 | 2,76 | 6,95 | 6,60 |

La tête ajoute environ 10 à 11 ms par intervalle. Même avec 22 propositions correctes sur 23, la cible effectue un passage complet pour chaque token. Une accélération demanderait de partager le travail de vérification entre plusieurs positions, en écartant les mises à jour d’état associées aux propositions refusées. Le MTP reste désactivé par défaut.

## Essai 20 : vérifier deux positions par passage

Dans [Strata pour Metal](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/metal/src/engine/window.cpp#L3085-L3119), `Window::commit` applique à l’état récurrent les seules positions confirmées. La [préparation du tour suivant](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/metal/src/engine/window.cpp#L3604-L3629) alimente le cache de la tête avec les positions acceptées avant de calculer la nouvelle proposition.

Le moteur local utilise ces deux principes. Le kernel de projection EXL3-MCG décode une tuile de poids pour deux lignes. Chaque ligne conserve sa réduction, ses arrondis et ses dix experts dans l’ordre du routeur. Le calcul de la seconde ligne part de l’état obtenu après la première. Les tenseurs MLX de la première ligne restent disponibles jusqu’à la décision de la cible. Une erreur de prédiction libère les états et les poids chargés pour la seconde ligne, sans incrémenter les fréquences de réutilisation de ses experts. Une prédiction juste permet d’utiliser ses logits au tour suivant et d’éviter un appel complet de la tête.

Sur le M5, le test physique vérifie les 313 projections sur deux entrées distinctes, puis les 89 vecteurs de 262 144 logits de la cible contre la référence scalaire. Ils sont identiques bit à bit. Le test vérifie aussi la reprise en FP32 à la position 48 et compare les états GDP, les historiques de convolution et les KV après chaque fenêtre. En français, 41 fenêtres donnent 21 accords et 20 refus. Une vérification simple termine la réponse. Les 42 propositions suffisent donc aux 63 décisions après le premier token. Le nombre de propositions diffère de l’essai 19 puisque le moteur saute la proposition suivante après un accord.

Traces : `build/nemochonk-20261217/20/{sources.sha256,unit.jsonl,unit-2-mlx.log,kani-all.log,suite.log}`.

### Premier pilote, préremplissage à une ligne

Chaque passage CLI démarre un processus. Sur batterie (51 → 48 %), une chauffe puis quatre passages mesurés par configuration et par tâche, ordres `012 210 120 021` en français et `210 012 021 120` en comptage. Le binaire est `6425ec1ccf1da4fd1f1d6659c644d5109154159bf7b48a54289a2e7f4b22e6a4`. Les 30 sorties reproduisent les textes, les IDs, les reprises FP32, les tailles de KV, les hits et les capacités du cache attendus. Les débits sont des médianes.

| Tâche | 0. Sans tête | 1. MTP séquentiel | 2. MTP par fenêtre |
|---|---:|---:|---:|
| Français | 22,73 tok/s | 18,28 tok/s | 17,25 tok/s |
| Comptage | 22,58 tok/s | 17,96 tok/s | 21,50 tok/s |

En français, une vérification par fenêtre coûte en moyenne 87 ms par tour sur le passage médian. Elle donne 1,5 décision par tour. Au débit mesuré sans MTP, il faudrait descendre à 66 ms pour atteindre la même vitesse. Les deux positions partagent la lecture des poids fixes, mais chacune sélectionne dix experts par couche et exécute ses calculs récurrents. La tête continue de projeter le vocabulaire complet. Le coût inclut également la première utilisation des kernels de fenêtre dans chaque processus. Le pic processus atteint 7,44 Go en français et 7,08 Go en comptage. Traces : `20/{cli.jsonl,cost.jsonl,sources-a.tar}`.

### Bridge persistant et contrôle du mode adaptatif

Avec le même binaire, dans un processus qui garde la tête chargée, le bridge alterne `mtp: false` et `mtp: true` sur 20 requêtes. Après une chauffe de chaque bras par tâche, médianes de quatre requêtes, contexte 128, batterie 48 → 47 %. En français, le débit passe de 21,29 à 17,44 tok/s et la durée totale de 4,20 à 4,89 s. En comptage, de 24,37 à 22,60 tok/s et de 1,74 à 1,82 s, avec dérive baissière des deux séries. La première compilation ne suffit donc pas à expliquer la perte. Pic processus 7,44 Go. Trace : `20/warm.jsonl`.

Le binaire local suivant (`502e41eef9271d1f9f104bf5858b48b7afc5cf4be491f9aa715de3eabc57adaf`) traite aussi le prompt par paires. Le mode `auto` coupe la tête au deuxième refus parmi huit propositions. Sur l’arc-en-ciel, il accepte trois propositions sur cinq puis laisse la cible prendre les 55 décisions restantes. En comptage, il garde la tête jusqu’au bout (11/12). Les compteurs repartent à zéro à la requête suivante. Les deux modes reproduisent chacun 89 vecteurs de 262 144 logits de la cible bit à bit, ainsi que les états GDP, convolution et KV aux frontières confirmées. Les contrôles CLI et bridge passent. Le débit de ces deux variantes reste à qualifier. Traces : `20/{sources-c2.sha256,unit-c.jsonl,cli-c.jsonl,cli-d.jsonl}`.

## Essai 21 : où réduire le coût du MTP

Le seuil dépend à la fois du travail par tour et du nombre de décisions utiles. Pour une seule proposition, on a au mieux deux décisions. Sur le pilote CLI 20a, en divisant la durée médiane du décodage par le nombre de tours réellement effectués :

| Tâche | Décisions / tours | Coût observé | Budget pour égaler la cible seule | Économie nécessaire |
|---|---:|---:|---:|---:|
| Arc-en-ciel | 63 / 42 | 87,0 ms | 66,0 ms | 21,0 ms/tour |
| Comptage | 23 / 12 | 89,2 ms | 84,9 ms | 4,3 ms/tour |

Ce calcul inclut le dernier tour simple du français. En comptage, améliorer encore l’accord ne peut pas réduire les douze tours : onze tours ne produiraient que 22 décisions au maximum.

**Projection de proposition.** Le fichier Henk0o contient `output.trellis` en I16 `[192, 16384, 96]`, soit 576 Mio hors échelles. `State::draft` effectue cette projection après le calcul des dix experts Shelf. `window::run` la refait pour la cible en partageant les tuiles entre deux lignes. Une lecture de 576 Mio à 114,9 Go/s (référence historique de l’essai 11) représente 5,26 ms de transfert idéal. Ce calcul ne mesure ni la durée du kernel ni le gain d’une projection compacte. Le surcoût complet estimé de la tête en série, environ 11 ms, est lui-même inférieur aux 21 ms à économiser en français.

**Travail écarté.** Dans `window::moe`, les deux routages sont connus avant `Cache::forward` puis `Cache::stage`. La seconde ligne réutilise déjà les experts encore résidents après la première. Chaque ligne garde toutefois son lot de projections, ses rotations et son ordre de réduction. Les 20 refus français correspondent à 20 × 28 × 10 = **5 600 contributions d’experts** de la cible écartées ; le comptage en écarte 280. Les compteurs de cache ne comptabilisent la seconde ligne qu’à la confirmation. Ils ne mesurent donc pas les octets lus puis abandonnés. La première mesure à ajouter est le nombre de lectures et d’octets propres à la seconde ligne, séparé selon l’issue du tour.

### Comparaison du code amont

- **Strata.** [Le gestionnaire Metal](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/metal/src/engine/stream.cpp#L725-L839) déduplique les experts sur toute la fenêtre, protège les résidents et sépare la soumission des lectures de l’attente. [La politique de proposition](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/src/spec/draft_policy.cpp#L977-L1018) corrige la confiance selon les accords observés et compare les décisions attendues par milliseconde avec une ligne seule. Son [vocabulaire compact](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/metal/src/engine/window.cpp#L3202-L3226) repose sur des lignes GGUF copiables individuellement.
- **TensorFold.** [La règle de profondeur](https://github.com/ashhart/TensorFold/blob/c9a35738b54fb4163b588b50ff6f98c1ce7cad68/zig/src/core/draft_depth.zig#L55-L94) vérifie systématiquement la première proposition. Elle compare les suivantes au coût marginal de la vérification et de chaque étape. À notre profondeur de un, cette règle seule n’évite aucun refus. [Flash Next](https://github.com/ashhart/TensorFold/blob/c9a35738b54fb4163b588b50ff6f98c1ce7cad68/zig/src/families/flashnext/drafts_cost.zig#L7-L53) suit le coût par profondeur et la probabilité conditionnelle d’accord. Sur [Qwen4 Metal](https://github.com/ashhart/TensorFold/blob/c9a35738b54fb4163b588b50ff6f98c1ce7cad68/zig/src/families/qwen4/mtp_gpu_chain_exec.zig#L243-L295), le maximum et le token suivant restent sur GPU pendant la chaîne. Le moteur local lit actuellement 1 Mio de scores FP32 par proposition et 2 Mio par fenêtre sur CPU.
- **Sushi** fournit le comparateur architectural le plus proche. Son [bloc Mistral 5](https://github.com/beamivalice/sushi/blob/82c37bf65f9dd918f9fc8e294c9c554ef6eeec98/src/mistral5/mistral5_mtp.zig#L33-L105) distingue experts résidents et chargés à la demande. Il peut arrêter une chaîne selon la confiance cumulée. [Le planificateur](https://github.com/beamivalice/sushi/blob/82c37bf65f9dd918f9fc8e294c9c554ef6eeec98/src/spec/planner.zig#L42-L115) calibre cette confiance. [Le chemin FAST8](https://github.com/beamivalice/sushi/blob/82c37bf65f9dd918f9fc8e294c9c554ef6eeec98/src/mistral5/mistral5_shortlist.zig#L277-L360) présélectionne ici 1 024 candidats, les reclasse et ne renvoie que l’ID et la confiance. Cette confiance est normalisée sur les candidats. Sa [fiche Nano](https://github.com/beamivalice/sushi/blob/82c37bf65f9dd918f9fc8e294c9c554ef6eeec98/docs/bench/v1.11.0/NemoChonk-Nano-95B-A7B-Preview-Sushi.md) utilise un M5 Ultra 256 Go sur secteur et des contextes de 4k à 128k ; aucune comparaison de débit directe avec le M5 24 Gio.
- **MTPLX.** [La liste dynamique optionnelle](https://github.com/youssofal/mtplx/blob/e7d32597646a98a00f74c04d64ec6c46961f068a/mtplx/draft_shortlist.py#L1-L32) combine le contexte et les choix récents de la cible. [La profondeur adaptative](https://github.com/youssofal/mtplx/blob/e7d32597646a98a00f74c04d64ec6c46961f068a/mtplx/adaptive_ev_depth.py#L1094-L1164) tient compte de la longueur du cache.

Le format local impose une précaution : `_lane_epilogue.metal` mélange 128 sorties par transformée de Hadamard. Pour conserver le calcul de chaque logit sélectionné, il faudrait prendre des blocs complets ou reconstruire une matrice auxiliaire pour la proposition. Les IDs Qwen déjà intégrés dans `mtp_projection.rs` ne s’appliquent pas à Tekken. Un simple préfixe de 65 536 IDs exclut 10 des 64 tokens émis en français, 0/24 en comptage et 1/9 pour Paris. Ce sont des tokens cibles, pas des taux de couverture des propositions. Conserver le vocabulaire complet de la cible dans tous les cas.

## Essai 22 : pourquoi la tête se trompe-t-elle ?

Sur ces six réponses courtes, **la fenêtre reproduit exactement la tête séquentielle aux positions où elle propose un token**. Les trois réponses explicatives concentrent 84 des 91 désaccords séquentiels. Ces exemples ne permettent pas d’isoler l’effet de la langue ou de la quantification.

| Réponse | Accords en série | Gagnant cible dans les deux premiers de la tête | Accords en fenêtre |
|---|---:|---:|---:|
| Arc-en-ciel, français | 29/63 (46 %) | 40/63 | 21/42 |
| Feuilles en automne, français | 36/63 (57 %) | 46/63 | 23/40 |
| Arc-en-ciel, anglais | 40/63 (63 %) | 49/63 | 22/41 |
| Comptage | 22/23 (96 %) | 23/23 | 11/12 |
| Fusion de listes en Python | 58/63 (92 %) | 61/63 | 31/33 |
| Recopie en français | 62/63 (98 %) | 63/63 | 32/32 |

Le premier token est produit par la cible seule. Chaque accord utile en fenêtre donne aussi le token suivant, qui ne nécessite plus de proposition. Les dénominateurs diffèrent donc entre les colonnes. Une proposition au dernier emplacement peut être correcte sans générer de token supplémentaire.

### Contrôles sur M5

Le test `nemochonk::generate::mtp::acceptance::shelf_matches_serial_on_every_proposed_position` exécute la fenêtre, la série et la cible seule sur chaque prompt, en glouton, jusqu’à 64 tokens (24 en comptage). Même configuration que 20c, batterie 41 → 39 %, pic processus 7,83 Go. Les trois chemins donnent les mêmes IDs, EOS, reprises, hits d’experts et tailles de KV. Les 63 et 23 décisions après le premier token des deux témoins correspondent aussi à la CLI release de 20c.

La sonde utilise la longueur du cache de la tête pour retrouver la position. Elle vérifie que l’embedding demandé est celui du dernier token confirmé. Les **200 × 262 144** logits de proposition communs aux deux modes sont finis et identiques bit à bit. Si on compare volontairement les propositions au token précédent, on obtient 0 accord sur 338. Ces contrôles écartent un décalage entre les deux parcours testés. Les deux utilisent la même implémentation Shelf ; voir le [contrôle indépendant](#contrôle-indépendant-de-shelf) de l’essai 26.

Dans le [bloc Mistral](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mtp.py#L277-L304), la tête réutilise les embeddings et la projection de sortie de la cible. Ici ces deux composants proviennent de Henk0o. L’export Shelf complet les stocke en `int8_w32`. Le `params.json` commun impose un biais sur le score sigmoïde, dix experts, une renormalisation à 3,16 et un epsilon RMS de 10⁻⁵. Le moteur respecte ces paramètres et concatène l’embedding normalisé de *t+1* avant l’état normalisé de *t*. La différence d’exports reste une hypothèse à contrôler.

### Décider quand vérifier deux positions

Sur les trois textes explicatifs, le token cible arrive premier 105 fois sur 189, dans les deux premiers 135 fois et dans les cinq premiers 161 fois. Parmi les 84 refus, seulement cinq ont un écart inférieur ou égal à 0,5 entre le logit du gagnant cible et celui de la proposition, mesurés par la cible. L’écart médian est de 5,59. Vérifier systématiquement deux propositions alternatives ajouterait donc du calcul pour récupérer au plus 30 décisions de premier rang supplémentaires sur ces positions.

La probabilité softmax du premier choix de la tête distingue une partie des refus. Pour les trois textes, la cible accepte **11/55** propositions sous 0,50, **38/68** entre 0,50 inclus et 0,90 exclu, et **56/66** à partir de 0,90. Le tableau rejoue les choix sur ces traces en recalculant les positions sautées après chaque succès.

| Seuil pour lancer la fenêtre | Fenêtres | Refus | Décisions supplémentaires |
|---|---:|---:|---:|
| Aucun | 121 | 55 | 66 |
| 0,50 | 86 | 25 | 61 |
| 0,90 | 48 | 10 | 38 |

À 0,50, on évite 30 refus et on perd cinq décisions supplémentaires. **C’est une simulation.** Obtenir la confiance coûte toujours la projection de la tête ; les tours où elle s’abstient exigent une vérification simple. La recopie réussit aussi ses cinq propositions de confiance inférieure à 0,50. Pour un prochain essai, distinguer la décision d’appeler la tête (coût observé, historique, répétitions) de celle de vérifier deux positions après l’appel (confiance calibrée). Tester sur de nouveaux prompts et mesurer le temps total contre la cible seule avant toute activation.

Traces locales : `build/nemochonk-20261217/22/{sources.sha256,acceptance.jsonl,acceptance.log,acceptance.txt,replay.py,replay.log}`. Le diagnostic est compilé pour les tests uniquement. Aucun débit n’est tiré du binaire de test.

## Essai 23 : viser 30 tok/s en décodage glouton

Pour une réponse sans EOS de 64 tokens, le premier token termine le préremplissage. Les 63 décisions restantes doivent prendre au plus 2,10 secondes. À 21 bonus, la cible effectue 42 passages : le temps moyen disponible pour chaque passage, proposition comprise, est de **50 ms**. Même avec un accord parfait, 32 passages resteraient nécessaires, soit 65,63 ms chacun. Le pilote 20a prenait 87 ms en moyenne. Le travail de vérification doit donc lui aussi diminuer.

### Projection de proposition sur 320 blocs

Le mode `compact` lit 320 des 2 048 blocs de la projection MCG de sortie. Il garde les 256 premiers, puis donne la priorité aux 64 derniers blocs distincts rencontrés hors de cette plage dans le contexte confirmé. Il complète la sélection par ordre croissant d’ID et la trie pour respecter le départage des égalités. Le kernel lit le treillis d’origine et conserve les blocs entiers de 128 sorties. Les échelles de sortie sont rassemblées séparément. La cible garde la projection complète, les dix experts et le même ordre de réduction.

Ce choix réduit le treillis demandé par la proposition de **576 à 90 Mio**. Il change aussi les propositions. Sur l’arc-en-ciel, huit des 21 accords obtenus avec le vocabulaire complet portaient sur des blocs d’indice ≥ 320. Six d’entre eux n’étaient pas encore apparus dans les décisions consignées par la sonde 22. Ce décompte ne comprend ni le prompt ni le premier token. En comptage, les onze accords se situaient tous dans le préfixe.

| Tâche | Accords complets | Accords compacts | Bonus complets → compacts | Budget par tour à 30 tok/s |
|---|---:|---:|---:|---:|
| Arc-en-ciel | 21/42 | 16/47 | 21 → 16 | 50,00 → 44,68 ms |
| Comptage | 11/12 | 11/12 | 11 → 11 | 63,89 → 63,89 ms |
| Paris, avec EOS | 5/5 | 4/6 | 4 → 3 | — |

Sur M5, les trois sélections testées reproduisent chacune les 40 960 scores correspondants de la projection complète bit à bit. Deux sélections non contiguës permettent de détecter le remplacement par un préfixe. Les modes `2` et `compact` reproduisent les logits et les états confirmés du témoin sur les 89 positions de contrôle. Les requêtes CLI et bridge de 23a passent, avec un pic processus de 7,42 Go en CLI. Le nombre de tours supplémentaires en français rend le gain de vitesse incertain.

### Lecture anticipée des experts de la deuxième position

`2-io` et `compact-io` lancent la lecture des paires manquantes propres à la deuxième position dès que les deux routages sont connus. La première position peut évincer une paire encore utile à la seconde. La seconde réexamine donc les entrées présentes, demande les manquantes et rétablit l’ordre de ses dix experts. Si une lecture anticipée échoue, elle est retentée à la demande. Les paires de cette position ne rejoignent le cache qu’à la confirmation.

Sur l’arc-en-ciel, les deux modes utilisent respectivement 4 335 et 4 776 paires anticipées, prompt inclus. Ce décompte inclut les propositions refusées. Il mesure le travail consommé par le calcul et ne permet pas de déduire le temps masqué ou le trafic physique. Les accords sont inchangés face à chaque variante sans anticipation. Les six sorties CLI de 23b et les deux séries de neuf requêtes bridge ont passé leurs contrôles. Le pic processus maximal de la CLI est de 7 432 837 288 octets.

## Essai 24 : intégration du préremplissage de `d0a889a8c`

Le [préremplissage par blocs](../../measurements/nemochonk-expert-reads-m5-20261218/README.md) et la vérification MTP partagent le chargement à la demande des lignes d’embedding et le dernier FFN avec reprise en FP32. Sur quatre exemples, le préremplissage à 128 produit les mêmes identifiants que le calcul séquentiel. Les écarts L2 relatifs des premiers logits vont toutefois de 0,003931 à 0,019420. Pour préserver la cible du MTP glouton, le chargement refuse un bloc non nul avec une tête MTP.

En mode blocs, les reprises à 128 et 384 positions donnent les mêmes premiers logits bit à bit que le calcul à froid du même mode. En MTP, les deux fenêtres avec lecture anticipée reproduisent les 89 vecteurs de la cible et les états confirmés sur le contrôle court après intégration. Ces résultats ne qualifient ni le débit ni la parité MTP sur 2 048 tokens.

Les six réponses CLI en MTP (arc-en-ciel, comptage et Paris pour chaque variante) reproduisent le texte, les identifiants et les compteurs d’accord de 23b. Les 18 requêtes du bridge passent également. Le plus grand pic processus de ces six commandes est de 7 430 101 160 octets. Le budget de 10 000 000 000 octets reste en vigueur. Les contrôles ont tourné sur batterie ; la série alternée de débit sur secteur reste à effectuer.

Le bridge sans tête avec `TRELLIS_NANO_BLOCK=128` reproduit les quatre réponses de la PR #322 sur 66, 184, 199 et 424 tokens d’entrée. Pic processus : 5 222 453 904 octets. Le premier vérificateur attendait `ready` avant l’événement `loading`. La trace initiale a été conservée et vérifiée après correction, puis les quatre requêtes ont été rejouées.

Traces locales : `build/nemochonk-20261217/24/{sources-b.sha256,nano.jsonl,mtp.jsonl,paths.jsonl,bridge.jsonl,bridge-2.jsonl}`. Binaire de développement `24/engine`, SHA-256 `4410395694a19ed2fe7d3c9962d14dc57d1dd20b03b2a95a8b861621566c8eec`. Aucun changement du moteur installé.

## Essai 25 : calcul conjoint des experts des deux positions

Avec `MLXL3_NEMO_MTP_JOINT=1`, les vingt contributions des deux positions sont calculées dans l’ordre du routeur. Le premier produit utilise deux vecteurs latents distincts. Pour le second, chaque groupe Metal lit la largeur K1 ou K2 de son expert. Les deux sommes pondérées restent séparées. Le moteur attend les poids des deux lignes avant de lancer le produit commun ; une proposition refusée ne modifie ni les fréquences ni le contenu confirmé du cache.

Cette organisation passe de 12 à 18 appels de rotation et de produit à six par paire et par couche routée, hors réductions et opérations MLX auxiliaires. Elle supprime aussi les permutations de sortie, mais peut retarder le premier produit si la deuxième lecture tarde. Seul un chronométrage comparatif permettra de départager ces effets.

### Contrôles sur M5

Les 21 répartitions des largeurs W2, avec deux latents distincts, reproduisent les projections individuelles bit à bit à froid et à chaud. Les tests incluent aussi les mêmes dix experts pour les deux positions. Les modes `2-io` et `compact-io` reproduisent chacun les 89 vecteurs de 262 144 scores de la cible et les états confirmés sur le contrôle court. Les six réponses CLI correspondent à celles de l’essai 24. Les 18 requêtes du bridge passent. Pic processus maximal des six commandes : 7 427 578 000 octets.

| Tâche et fenêtre | Accords | Lots conjoints, prompt inclus | Contributions écartées en décodage | Temps moyen maximal par tour pour 30 tok/s |
|---|---:|---:|---:|---:|
| Français, `2-io` | 21/42 | 1 484 | 5 600 / 23 240 (24,1 %) | 50,00 ms |
| Français, `compact-io` | 16/47 | 1 652 | 8 680 / 26 320 (33,0 %) | 44,68 ms |
| Comptage, chaque fenêtre | 11/12 | 588 | 280 / 6 720 (4,2 %) | 63,89 ms |

Chaque position utilise dix experts sur chacune des 28 couches routées. En français, `2-io` vérifie 41 paires et une position seule. Sur les 83 positions calculées, 63 sont confirmées et 20 écartées. Le mode compact vérifie 47 paires, dont 31 perdent leur seconde position. En comptage, chaque variante écarte une seule position sur 24. Ces proportions ne donnent ni le temps perdu ni le trafic SSD : certaines matrices sont déjà en cache et une prélecture utilisée par une paire confirmée est déjà comprise dans les défauts de cache de la cible.

Sur le prompt de 2 032 tokens de l’essai 11g, `2-io` avec calcul conjoint retrouve les neuf identifiants de sortie, le texte et la fin de séquence du témoin sans MTP. Le moteur traite 1 015 paires du prompt puis quatre fenêtres de décodage. Le cache KV contient 2 041 positions (16 719 872 octets). Pic processus : 7 650 056 672 octets. Le contrôle porte sur la réponse et la taille du cache ; l’égalité numérique des états et des logits à 2 048 positions reste à vérifier.

Traces locales : `build/nemochonk-20261217/25/{sources-2.sha256,component.jsonl,mtp.jsonl,paths.jsonl,long.jsonl,expert-demand.txt}`. Moteur de développement `25/engine`, SHA-256 `d984af398bc9449e54faa8a7ac7bc2626b9d1124ca89f4ff87b25c26b7e1ad0a`. Le mode reste expérimental et désactivé par défaut. Les contrôles sur batterie ne qualifient pas le débit.

### Débit sur secteur

Sur M5, secteur de 29 à 34 % de charge, mode économie désactivé, aucune alerte thermique signalée. Chaque tâche comprend une chauffe puis six passages par configuration, en ordre alterné et inversé. Les 70 processus CLI reproduisent les identifiants, les textes et les compteurs attendus. Pic processus maximal : 7 432 870 032 octets. Le débit exclut le chargement, le préremplissage et le premier token.

| Version et fenêtre | Français (tok/s) | ms/tour | Comptage (tok/s) | ms/tour |
|---|---:|---:|---:|---:|
| 24, `2-io` | 17,66 | 84,96 | 22,44 | 85,43 |
| 25, `2-io` | **17,69** | 84,80 | 22,79 | 84,11 |
| 25, `2-io` conjoint | 16,90 | 88,76 | 21,44 | 89,40 |
| 25, `compact-io` | 16,52 | 81,16 | **23,95** | 80,02 |
| 25, `compact-io` conjoint | 15,62 | 85,81 | 22,77 | 84,19 |

Le calcul conjoint ralentit les 24 comparaisons appariées. La baisse des médianes va de 4,47 à 5,91 %, avec une dérive entre demi-séries pouvant atteindre 5,29 % en comptage. Les compteurs confirment les lots conjoints attendus. Attendre les deux groupes de poids avant le premier produit peut coûter une partie du recouvrement des lectures avec le calcul. La durée de cette attente n’a pas été isolée. L’option reste désactivée.

En français, le mode compact économise environ 3,64 ms par tour, mais exige cinq tours de plus. **À 30 tok/s, les 63 décisions doivent tenir dans 2,1 s.** En fenêtre complète, il faudrait passer de 84,80 à 50 ms par tour avec les accords actuels. Même une tête parfaite demanderait au moins 32 tours, soit un budget de 65,63 ms chacun. Au coût moyen observé du compact, ces 32 tours donneraient 24,26 tok/s. Cette projection suppose le coût par tour inchangé. En comptage, les 12 tours sont déjà le minimum ; il faut descendre de 80,02 à 63,89 ms.

Traces locales : `build/nemochonk-20261217/25/{sector25.py,sector-01.jsonl,inspect25.py,sector-analysis.json}`. Le témoin est le moteur 24 avec Shelf. Aucune mesure du moteur 25 sans MTP dans cette campagne.

## Essai 26 : changer de tête pour Nano

**Sur l’arc-en-ciel en français, les deux variantes récupèrent un refus de Shelf et perdent un de ses accords.** Les trois têtes exigent 42 tours pour les 63 décisions. Le comptage reste à 12 tours, le minimum pour 23 décisions à cette profondeur. Sur les trois textes explicatifs réunis, le nombre d’accords en série passe de 105 à 106 sur 189.

| Réponse | Shelf | MLX oQ3e | BF16 + MXFP4 | Tours Shelf / MLX / BF16 |
|---|---:|---:|---:|---:|
| Arc-en-ciel, français | 29/63 | 29/63 | 29/63 | 42 / 42 / 42 |
| Feuilles en automne, français | 36/63 | 37/63 | 36/63 | 40 / 38 / 39 |
| Arc-en-ciel, anglais | 40/63 | 40/63 | 41/63 | 41 / 40 / 39 |
| Comptage | 22/23 | 22/23 | 22/23 | 12 / 12 / 12 |
| Fusion de listes en Python | 58/63 | 59/63 | 59/63 | 33 / 33 / 33 |
| Recopie en français | 62/63 | 62/63 | 62/63 | 32 / 32 / 32 |
| **Total** | **247/338** | **249/338** | **249/338** | **200 / 197 / 197** |

Les trois colonnes d’accords portent sur toutes les positions après le premier token. La dernière colonne simule les fenêtres de deux positions, en sautant le token supplémentaire obtenu à chaque accord utile. Le rejeu de Shelf retrouve les tours observés en 22. Les deux autres variantes ont été testées hors ligne. Une économie de trois tours sur six réponses ne suffit pas à prévoir le débit.

### Poids et méthode

Les exports examinés correspondent à [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/734979ee6f2e51b194a223139ce58b00f7a6dde2). La recherche n’a identifié aucune tête réentraînée spécifiquement pour la cible Henk0o. Le chargeur actuel accepte seulement Shelf.

- [MLX oQ3e](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp/tree/7bad37e7cb303f4d96d07dab591f05c02864cd19) : la tête extraite en 19b conserve ses experts MXFP4 par groupes de 32, avec des projections BF16 et affines 8 bits par groupes de 64.
- [BF16 + MXFP4](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-MLX-MXFP4-BF16-MTP/tree/0044d9058e7a01e0035213963d65a79265d79718) : 18 tenseurs denses et de normalisation, biais compris, extraits du dernier fichier (154 181 120 octets). Les experts proviennent de l’extraction MLX locale. Douze plages de 4 096 octets concordent avec cet export sur les experts 0, 255 et 511. Le contrôle est échantillonné. L’indexeur reste inutilisé sur ces contextes courts.

La capture séquentielle conserve l’état normalisé à *t* et l’embedding de *t+1*. Les 338 décisions de la cible concordent avec 22 ; réinjecter les états dans la projection Henk0o retrouve aussi les 338 tokens attendus. Les deux variantes utilisent les mêmes entrées, dix experts par position et la même projection finale. Le calcul de la tête est en FP32 après déquantification. Le dépaquetage MXFP4 a été vérifié sur CPU pour trois lignes de chacune des deux matrices de trois experts. Les 262 144 scores de chaque proposition ont été contrôlés pour la taille et la finitude.

Chaque variante change 14 propositions de Shelf, corrige cinq erreurs et perd trois accords. Les deux variantes diffèrent entre elles sur deux positions. La faible précision de Shelf explique donc peu des refus observés sur ces textes. Le rôle des activations et de la projection partagées avec la cible EXL3 reste ouvert. Ces mesures n’isolent pas la précision des poids de tous les autres écarts de calcul.

Traces locales : `build/nemochonk-20261217/26/{hf-*.json,dense.log,capture.sha256,capture.jsonl,control.jsonl,mlx-head.jsonl,bf16-head.jsonl,mlx.jsonl,bf16.jsonl}`. Les étapes sont séparées en plusieurs processus ; leurs pics mémoire ne qualifient pas le chargement simultané de la cible et d’une nouvelle tête.

### Contrôle indépendant de Shelf

L’oracle CPU recalcule la tête Shelf sur les mêmes activations. La projection finale Henk0o sur M5 reste commune. **Les 338 premiers choix concordent**, mais 136 des 338 vecteurs de logits dépassent le seuil de distance L2 relative de 0,001. Avant projection, le maximum est de 0,000844 ; après, il atteint 0,002504. Les scores de sortie passent par un arrondi FP16. Sept tokens cibles changent de rang. Ce contrôle confirme les décisions gloutonnes de la tête sur ces exemples ; la parité numérique demandée échoue. Traces : `26/{shelf-cpu.jsonl,shelf-verify.jsonl,shelf-diff.txt,shelf.sha256}`.

## Essai 27 : acceptation publiée pour Nano

Revue du 18 décembre 2026. **Aucune mesure trouvée sur les mêmes questions françaises avec la même cible Henk0o EXL3 à 2,045 bits par poids.** Le point de comparaison le plus proche pour le code est le premier rang d’oMLX : 92,2 % sur une génération Python, contre 93,9 % sur notre fusion de listes. Les prompts, longueurs et poids diffèrent.

Chez MLXL3, une fenêtre de deux positions contient **une** proposition. En glouton, tête Shelf et vocabulaire complet, l’[essai 22](#essai-22--pourquoi-la-tête-se-trompe-t-elle-) donne 44/82 en prose française (53,7 %), 22/41 pour l’explication anglaise (53,7 %), 31/33 sur Python (93,9 %), 11/12 en comptage (91,7 %) et 32/32 en recopie française (100 %). Total : 140/200 (70,0 %). Chaque position proposée compte, même en fin de réponse. Les 247/338 de la sonde séquentielle incluent aussi les positions sautées en fenêtre.

| Source et matériel | Propositions par tour | Acceptation publiée ou recalculée | Conditions |
|---|---:|---|---|
| [oMLX #6567](https://github.com/jundot/omlx/pull/6567), M3 Ultra | profondeur 3 annoncée | 92,2 % au premier rang ; 80,1 % global | Python, 256 tokens, température 0, tronc affine 8 bits et experts MXFP4 |
| [oMLX #6583](https://github.com/jundot/omlx/pull/6583), M5 Max | adaptatif jusqu’à 3 | 66,4 → 68,3 % sur 25 requêtes ; 70,0 → 63,3 % sur 3 répétitions | oQ4e, raisonnement élevé, sorties différentes entre versions |
| [llama.cpp / Pondhouse](https://www.pondhouse-data.com/blog/mistral-5-nano-nemochonk-local-benchmark), Strix Halo | maximum 1 / 2 / 3 | 97/158 (61,4 %) / 124/262 (47,3 %) / 127/382 (33,2 %) | BF16 + MXFP4, Vulkan, glouton, 256 tokens, effort faible |
| [Basalt #3023](https://github.com/jesdga95/basalt/pull/3023), RTX 5090 | non précisé pour la mesure | 66–92 % | PR en cours, experts MXFP4, corpus, échantillonnage et dénominateur non publiés |
| [NInfer #955](https://github.com/iamwavecut/ninfer-all/issues/955), RTX 5090 | 2 | 66 / 61 / 63 % | MXFP4, température 0, 256 tokens après 4 096 / 32 768 / 128 000 tokens |
| [vLLM sur DGX Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark/blob/340d87d68cd44bc9f7c4ee44d89de993028b1b9a/results/stock_mtp.log) | 3 | 3 943/8 634 (45,7 %), 4 089/8 775 (46,6 %), 3 952/8 610 (45,9 %) | poids d’origine, huit catégories dont prose, concurrence et température variables |
| [Xyntetik #1255](https://github.com/Joakimpalm-Zen/xyntetik-runner/pull/1255), RTX 5060 Ti | 3 | 616/1 140 (54,0 %) | huit prompts Rust et C, glouton, 998 tokens identiques avec et sans MTP |

Le [commentaire corrigé de vLLM](https://github.com/vllm-project/vllm/pull/75326#issuecomment-7825685047) donne 1,19/3 (environ 40 %) sur du code à température 0,7. Le premier relevé comptait deux fois les acceptations. Le [tableau Sushi](https://github.com/beamivalice/sushi/blob/82c37bf65f9dd918f9fc8e294c9c554ef6eeec98/docs/bench/v1.11.0/NemoChonk-Nano-95B-A7B-Preview-Sushi.md) sépare prose et code en tok/s sans donner de taux d’acceptation.

### Pourquoi les pourcentages diffèrent

Avec trois propositions dont la première est correcte et la deuxième refusée, [llama-server](https://github.com/ggml-org/llama.cpp/blob/ea376968dc58bfe2b75dfb53be22d14506896392/tools/server/server-context.cpp#L3995) compte trois propositions émises, soit **1/3**. Le [compteur par rang d’oMLX](https://github.com/jundot/omlx/blob/89611ae6cfb9dba6bff1f8c2133d68789b54c715/omlx/patches/mlx_lm_mtp/batch_generator.py#L5350-L5371) s’arrête au premier refus. Son [journal standard](https://github.com/jundot/omlx/blob/89611ae6cfb9dba6bff1f8c2133d68789b54c715/omlx/patches/mlx_lm_mtp/batch_generator.py#L4319-L4342) affiche donc **1/2** ; les copies sont séparées. La PR #6583 annonce acceptées/proposées. Sans ses compteurs bruts, on ne peut pas établir si elle a utilisé ce journal ou compté toutes les propositions produites. Au premier rang, cette différence disparaît.

### Ce que les autres moteurs font de plus

- **oMLX** [enchaîne les états produits par la tête](https://github.com/jundot/omlx/blob/89611ae6cfb9dba6bff1f8c2133d68789b54c715/omlx/patches/mlx_lm_mtp/batch_generator.py#L3489-L3504). Son [contrôleur](https://github.com/jundot/omlx/blob/89611ae6cfb9dba6bff1f8c2133d68789b54c715/omlx/patches/mlx_lm_mtp/batch_generator.py#L2761-L2799) estime les accords conditionnels et le temps par profondeur pour maximiser les tokens par seconde. MLXL3 amorce déjà le cache de la tête avec les couples état normalisé et token suivant, et partage embeddings et projection avec la cible. Son mode `auto` coupe le MTP après deux refus parmi huit propositions et ne le reprend plus pendant la réponse.
- **Basalt** transmet les [probabilités des propositions](https://github.com/jesdga95/basalt/blob/d2028fcb863f09a668ece90dad193a2fd0f1f2c4/src/models/mistral5/session_mtp.cpp#L106-L119) au serveur. Il peut [choisir une fenêtre ou reprendre une suite du contexte](https://github.com/jesdga95/basalt/blob/d2028fcb863f09a668ece90dad193a2fd0f1f2c4/src/program/serve/session_request.cpp#L30-L64) selon les [coûts et la confiance calibrée](https://github.com/jesdga95/basalt/blob/d2028fcb863f09a668ece90dad193a2fd0f1f2c4/src/spec/draft_policy.cpp#L180-L244). La CLI dispose aussi d’un mode fixe. La PR ne permet pas d’attribuer ses 92 % à un mécanisme précis.
- **[NInfer](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html)** propose avec une copie Q4_0 de la projection de sortie couvrant le vocabulaire, puis vérifie en BF16. Notre mode compact réduit le vocabulaire à 40 960 entrées : il perd cinq accords sur l’arc-en-ciel français. Une projection auxiliaire complète à bas coût mérite un test hors ligne sur les mêmes états, avec validation finale par la cible EXL3 inchangée et contrôle du budget de 10 Go.

**Priorité pour le M5 : mesurer les tokens confirmés par milliseconde.** Dans le rejeu de l’essai 22, limiter les fenêtres utiles aux propositions de confiance ≥ 0,50 fait passer le taux de 66/121 (54,5 %) à 61/86 (70,9 %) tout en perdant cinq tokens supplémentaires. Les deux derniers emplacements sans bonus possible sont exclus de ce calcul. Chez Pondhouse, deux propositions donnent le meilleur débit malgré une acceptation plus faible qu’à une. En comptage, MLXL3 atteint déjà le minimum de 12 tours à une proposition. Tester une deuxième proposition dans les passages prévisibles exigerait de vérifier les états confirmés après chaque longueur de préfixe acceptée. À profondeur inchangée, il faut réduire le coût de vérification pour atteindre 30 tok/s.

Sources archivées localement : `build/nemochonk-20261217/27/sources.sha256` et fichiers voisins. Revue du code et des chiffres publiés, sans exécution des moteurs tiers.

## Essai 28 : projection auxiliaire et décision de spéculer

Les prototypes sont isolés dans `build/nemochonk-20261217/28/`. Ils utilisent les mêmes poids Henk0o, la même tête Shelf, dix experts par couche et le même ordre de réduction. Seule la cible décide du prochain token en glouton. Les variantes utilisent une fenêtre `2-io` avec au plus une proposition :

- **q** : la projection auxiliaire couvre les 262 144 tokens. `q4.py` reconstruit hors ligne la matrice EXL3 MCG de sortie par tranches de 4 096 colonnes, avec les deux rotations et les échelles, puis la quantifie au format affine MLX à 4 bits par groupes de 32. Cette adaptation de NInfer occupe 503 316 480 octets supplémentaires. La cible conserve sa projection K6.
- **d** : la décision de spéculer repose sur le temps observé pour une ou deux lignes et la fréquence récente des succès. La politique essaie à nouveau après six sauts, conserve les clés et valeurs de la tête et renonce aux propositions de probabilité inférieure à 0,50. Elle peut reprendre le token suivant un suffixe de quatre tokens répété dans la réponse. Cette adaptation combine des idées d’oMLX et de Basalt. Les coûts initiaux de 45 et 85 ms et la confiance initiale de 90 % sont des hypothèses.
- **e** : dès que les scores de routage sont disponibles après construction du graphe d’attention, le moteur lance jusqu’à deux lectures de la première position avant de construire les projections de l’expert partagé. La prélecture de la deuxième position reste active.
- **qde** : les trois modifications ensemble.

### Contrôles de correction

Sur les 338 entrées de 26c, la reconstruction CPU avant requantification retrouve les 338 premiers choix de la projection Metal, avec un écart L2 relatif maximal de 0,001627. Après requantification, huit propositions changent, l’écart maximal atteint 0,11184 et les accords avec la cible passent de 247 à 250. Le produit MLX 4 bits sur la première entrée concorde avec le premier choix du calcul CPU 4 bits, avec un écart relatif de 0,0007604 sur les 262 144 scores. La requantification est réservée à la proposition.

Sur M5, les quatre variantes retrouvent bit à bit les 89 vecteurs de 262 144 logits de la cible et les états confirmés contrôlés par `compare_decode`. Ce contrôle porte sur l’explication de l’arc-en-ciel, avec reprise numérique à la position 48 (indice à partir de zéro). Le coût observé peut modifier les fenêtres choisies par la politique entre deux exécutions.

Les douze parcours CLI de correction reproduisent les réponses gloutonnes de référence (français, comptage et Paris avec fin de séquence). Les 36 requêtes du bridge et les douze cas de configuration invalide donnent les résultats attendus. Sur une consigne répétitive distincte, **d** et **qde** proposent chacun 24 tokens par recopie et retrouvent les 64 identifiants, les octets et les compteurs de cache du témoin sans tête.

Les traces `unit-01.jsonl`, `paths-01.jsonl` et `copy-01.jsonl` sont dans le répertoire de l’essai. Ces contrôles courts ne vérifient pas les états sur tout le contexte de 2 048 tokens.

### Débit avec et sans MTP

Sur secteur, de 75 à 79 % de charge, sans alerte thermique ni mode économie, 84 processus CLI ont reproduit les textes et identifiants attendus. Pour chaque tâche et chaque configuration, une chauffe précède six mesures en ordre alterné et inversé. Le chronomètre exclut le premier token. Chaque tour produit une décision, plus un éventuel bonus. Le tableau donne les médianes. La dérive entre les trois premières et les trois dernières mesures reste inférieure à 1,2 % en valeur absolue.

| Configuration | Français (tok/s) | ms/tour | Comptage (tok/s) | ms/tour |
|---|---:|---:|---:|---:|
| 25 sans MTP | **23,15** | 43,20 | 23,15 | 43,19 |
| 25 MTP `2-io` en français, `compact-io` en comptage | 18,44 | 81,35 | **24,83** | 77,20 |
| 28 q, projection auxiliaire 4 bits | 18,16 | 82,62 | 22,49 | 85,22 |
| 28 d, politique adaptative | 21,64 | 47,72 | 22,13 | 49,49 |
| 28 e, lectures avancées | 17,23 | 87,03 | 22,06 | 86,89 |
| 28 qde, combinaison | 20,83 | 49,58 | 20,82 | 52,60 |

En français, **d** devance le MTP `2-io` sur les six comparaisons (+17,4 % sur les médianes), mais perd 6,5 % face au décodage sans tête. La politique saute 52 propositions et en écarte cinq après avoir payé la projection. Elle en vérifie quatre et obtient deux bonus. Le maintien du cache de la tête permet de reprendre huit fois. En comptage, cinq mesures sur six de **d** prennent 21 tours. La sixième prend 14 tours et descend à 16,35 tok/s. Les temps lissés des deux types de tours augmentent sur ce passage ; la trace ne permet pas de l’attribuer à une cause précise. Ce passage reste dans la série.

Le gain d’accords hors ligne de **q** ne réduit le nombre de tours sur aucune des deux tâches. En français, le tour coûte 1,27 ms de plus qu’avec `2-io`. Les lectures de **e** sont toutes utilisées : 6 467 au lieu de 4 335 en français. Leur lancement impose de récupérer les scores du routeur plus tôt et scinde certaines lectures. Le temps par tour augmente de 5,68 ms. En comptage, le témoin compact exploite 40 960 scores contre 262 144 dans les prototypes : les écarts combinent ce changement et celui du mécanisme testé.

Pics sur les 84 processus : 7 927 863 800 octets pour le pic interne du processus, 7 918 934 472 pour la surveillance externe échantillonnée et 7 561 087 796 pour les allocations MLX. Ces indicateurs se recouvrent. Journal local : `28/bench-01.jsonl`, contrôle `28/audit.py bench-01`.

**Le gain en comptage concerne le décodage après le premier token.** Sur cette réponse courte, le délai médian avant le premier token passe de 0,767 s sans tête à 1,011 s en MTP compact. En mesurant pour chaque passage le temps jusqu’au dernier token, préremplissage compris et chargement exclu, les médianes sont donc de 1,762 s sans tête et 1,937 s en MTP compact.

## Essai 29 : deux propositions dans une vérification

Le prototype de `build/nemochonk-20261217/29/` reprend la projection auxiliaire **q**. La tête calcule la deuxième proposition à partir de sa première sortie normalisée et d’une copie temporaire de son cache KV. La cible traite ensemble le dernier token confirmé et les deux propositions. Les projections fixes partagent les lectures des poids sur trois lignes. Les calculs récurrents suivent l’ordre des positions et chaque ligne garde ses dix experts. Pour la troisième ligne, le moteur simule les évictions qui auraient suivi l’admission de la deuxième. Il conserve uniquement les états du préfixe confirmé et réaligne la tête sur les sorties de la cible.

Le contrôle sur M5 reproduit les 89 vecteurs de 262 144 logits de l’explication française et les états vérifiés aux frontières de chaque fenêtre. Pic processus surveillé : 8 176 360 144 octets. Sur 38 fenêtres triples, la cible refuse la première proposition 21 fois, en accepte une 11 fois et les deux 6 fois. **Seulement 17 des 38 secondes propositions calculées sont donc vérifiables.** Six donnent un token supplémentaire. Les compteurs de premier rang incluent aussi les tours courts de fin de réponse : 17 accords sur 40. Le total passe de 42 à 40 tours pour les mêmes 63 décisions. Il faudrait tenir 52,5 ms par tour pour atteindre 30 tok/s dans ce cas.

En comptage, la CLI calcule huit secondes propositions : une perd sa première proposition et les sept autres sont acceptées. La réponse demande neuf tours. Il faut donc descendre à 85,19 ms par tour pour émettre 23 tokens après le premier en 0,767 s. Les trois parcours CLI reproduisent les réponses et compteurs de cache de référence. Les neuf requêtes du bridge couvrent les limites de un à quatre tokens, la désactivation, une profondeur incompatible, l’échantillonnage et deux réponses complètes. Dans cette copie isolée, le bridge n’active la chaîne que pour une demande gloutonne avec `mtp_depth=2` et au moins deux places disponibles.

Sur secteur, les douze comparaisons appariées favorisent une seule proposition. Même projection Q4 dans les deux bras, une chauffe et six mesures alternées par tâche et profondeur, dérive maximale entre demi-séries de 1,19 %. Pic processus : 8 130 550 384 octets. Traces : `29/bench-01.jsonl`.

| Tâche | Une proposition (tok/s) | Deux propositions (tok/s) | Coût par tour (ms) |
|---|---:|---:|---:|
| Français | 18,07 | 12,22 | 82,99 → 128,93 |
| Comptage | 22,40 | 19,86 | 85,58 → 128,68 |

La troisième ligne partage les poids fixes, mais nécessite un nouvel appel de la tête, un troisième groupe d’experts, la simulation des évictions et le rapatriement d’un troisième vecteur de logits. L’économie de deux tours en français et de trois en comptage ne compense pas ce coût.

## Essai 30 : coût de la vérification à une proposition

Sur l’arc-en-ciel, le MTP `2-io` produit 63 décisions en 42 tours : 41 fenêtres à deux positions puis un dernier tour simple. Avec les mêmes accords, il doit passer sous **64,80 ms par tour**, proposition comprise, pour dépasser le témoin sans MTP de l’essai 28. Cela demande de gagner 16,55 ms sur les 81,35 ms mesurées. Pour 30 tok/s, il faut passer à 50 ms.

Le prototype conserve deux lots de dix experts et lance le premier produit pendant les lectures de la seconde position. Pour chaque lot, le kernel de la seconde projection des experts reçoit les dix largeurs de quantification K1 ou K2 dans l’ordre du routeur. Cette variante évite le tri, la séparation des lignes selon leur largeur, la concaténation et la permutation de sortie. Elle ajoute un tableau de dix entiers et rend la largeur variable au sein du kernel. L’essai 25 regroupait les vingt contributions dans un même produit.

Les sondes chronomètrent les appels sur l’hôte sans ajouter de synchronisation GPU. La durée du corps de la fenêtre va de l’embedding à la construction du graphe précédant la dernière couche dense. La lecture finale comprend cette couche, la projection du vocabulaire et le retour des scores sur l’hôte. La décision inclut les contrôles de finitude, l’éventuelle reprise en FP32 et la confirmation du cache. Les travaux GPU différés peuvent apparaître dans l’attente suivante. Les octets de la seconde position correspondent aux tenseurs absents du cache après l’admission de la première position. Ils ne mesurent pas le trafic physique du SSD.

Le composant reproduit les projections individuelles sur les 21 répartitions de largeurs testées, à froid et à chaud. Avec et sans tri, en `2-io` et `compact-io`, les quatre comparaisons retrouvent les 89 vecteurs de 262 144 scores et les états confirmés au bit près. Les 12 CLI, 36 requêtes du bridge et 12 cas de configuration invalide donnent les résultats attendus. La première tentative de profilage a rencontré la garde qui interdit d’instrumenter les fenêtres dans le moteur. Seule la copie `30p` lève cette restriction. Le binaire de mesure du débit reste celui de `30`.

### Débit sans instrumentation

| Tâche | Avec tri (tok/s) | Sans tri (tok/s) | Coût par tour (ms) |
|---|---:|---:|---:|
| Français, `2-io` | 17,48 | 17,16 | 85,83 → 87,42 |
| Comptage, `compact-io` | 24,58 | 24,23 | 77,98 → 79,09 |

Le témoin avec tri gagne 11 des 12 comparaisons par rang de répétition. Les compteurs confirment 2 968 lots par réponse française et 1 176 en comptage dans le nouveau chemin, préremplissage compris. Sur secteur, une chauffe et six passages par configuration et par tâche, dérive maximale des demi-séries de 1,19 %. Pic processus : 7 430 510 736 octets. Le témoin français a varié entre les essais 28 et 30 ; la comparaison du tableau utilise le même exécutable pour ses deux colonnes. Journal : `30/bench-01.jsonl`.

### Coût des fenêtres et des refus

| Témoin | Proposition | Corps | Sortie | Décision | Vérification totale | Données écartées / chargées en deuxième position |
|---|---:|---:|---:|---:|---:|---:|
| Français | 9,60 ms | 65,62 ms | 9,49 ms | 0,93 ms | 76,04 ms | 2,175 / 4,361 Go |
| Comptage | 4,53 ms | 65,88 ms | 9,17 ms | 0,46 ms | 75,51 ms | 0,129 / 1,079 Go |

Médianes de deux passages instrumentés après chauffe (`30p/profile-02.jsonl`). Le temps de proposition est calculé par tour, celui de vérification par fenêtre à deux positions. En français, le corps de la fenêtre dépasse à lui seul le budget moyen de 64,80 ms. Les appels de routage, attente comprise, prennent 22,31 ms par tour et les lectures principales 17,70 ms. Ces temps hôte incluent des attentes sur des travaux GPU antérieurs. On ne peut pas les additionner à la durée du corps ni les interpréter comme du temps intégralement récupérable.

## Essai 31 : trois propositions avec la tête récurrente

La [configuration de Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json) indique `mtp.n_layers = 1` et `mtp.depth = 3`. L’index Henk0o installé ne contient aucun poids MTP. Le prototype réutilise le bloc Shelf `mtp_layers.0` trois fois, avec la sortie normalisée du bloc et le token proposé à chaque étape. La cible EXL3 vérifie quatre positions ensemble et ne conserve que le préfixe confirmé.

Chaque fenêtre complète demande 4 × 28 × 10 = 1 120 sélections d’experts de la cible. Un même expert peut servir plusieurs positions de sa couche. Pour les deux dernières, le prototype simule les admissions et évictions précédentes, emprunte les poids présents et garde les nouveaux poids en attente. Il réserve au maximum 840 paires supplémentaires à 1 638 400 octets, plus 512 Mio de marge. Au-delà de 8 086 873 088 octets déjà occupés, il revient à une proposition. La limite applicative reste de 10 milliards d’octets.

La projection auxiliaire Q4 de l’essai 29 déclenche un repli sur la réponse française. En passant de 512 à 128 Mio de cache libre MLX, le repli subsiste. Les pics processus sont respectivement de 8,25 et 8,23 Go. Les deux sorties sont conformes, mais ces passages sont exclus de la comparaison à profondeur fixe. Le protocole suivant partage la projection de sortie EXL3 entre la tête et la cible dans les deux bras, ce qui économise les 503 316 480 octets de Q4 et peut changer les propositions.

### Experts chargés à chaque rang

Avec la projection partagée, les deux profondeurs reproduisent les 89 vecteurs de 262 144 scores et les états de la cible aux frontières confirmées. Les six sorties CLI et les dix-huit requêtes du bridge passent les contrôles. Sur les fenêtres complètes du MTP3, les résultats sont les suivants (`31/paths-03*.log`) :

| Tâche et rang | Accords / propositions vérifiables | Accords / fenêtres complètes | Experts chargés par fenêtre | Poids chargés | Part écartée |
|---|---:|---:|---:|---:|---:|
| Français 1 | 16/33 | 16/33 | 75,7 | 3,516 Go | 54,7 % |
| Français 2 | 7/16 | 7/33 | 75,7 | 3,500 Go | 79,7 % |
| Français 3 | 4/7 | 4/33 | 76,3 | 3,527 Go | 86,7 % |
| Comptage 1 | 5/6 | 5/6 | 68,3 | 0,588 Go | 22,0 % |
| Comptage 2 | 5/5 | 5/6 | 60,0 | 0,511 Go | 29,0 % |
| Comptage 3 | 5/5 | 5/6 | 63,5 | 0,564 Go | 23,4 % |

Une fenêtre française sélectionne en moyenne 25,2 experts distincts par couche pour 40 sélections, position de départ comprise. Les trois propositions nécessitent ensemble 228 chargements sur 840 sélections grâce au cache et au partage. En comptage, on trouve 28,3 experts distincts par couche et 192 chargements. Les volumes sont cumulés sur les fenêtres complètes de la réponse, hors préremplissage, position de départ, tête et fin de réponse plus courte. Le compteur « écarté » mesure les octets chargés pour des positions dont l’état a été abandonné. Il ne permet pas de déduire le temps que leur suppression ferait gagner.

Le troisième rang coûte donc encore environ 107 Mo par fenêtre française. Dans 26 des 33 fenêtres, la cible rejette déjà l’une des deux premières propositions. Les quatre confirmations au troisième rang ne font gagner que trois tours à l’échelle de la réponse, car le découpage des fenêtres suivantes change.

### Quand approfondir la fenêtre ?

Le [contrôleur d’oMLX](https://github.com/jundot/omlx/blob/89611ae6cfb9dba6bff1f8c2133d68789b54c715/omlx/patches/mlx_lm_mtp/batch_generator.py#L2911-L2944) met à jour chaque probabilité d’accord jusqu’au premier échec. Par exemple, après un refus au premier rang, les deux autres rangs n’ont pas été testés. Leur coût, lui, a déjà été payé. Il faut donc distinguer deux mesures :

- Pour prévoir les décisions supplémentaires, estimer la probabilité d’accord à chaque rang **sachant que les rangs précédents ont réussi**.
- Pour estimer les lectures évitables, compter aussi toutes les positions calculées après le premier échec.

Avec trois propositions, le nombre attendu de décisions est `1 + p1 + p1×p2 + p1×p2×p3`. Une politique adaptative peut diviser cette valeur par le temps complet du tour et retenir la meilleure profondeur admissible, y compris zéro. Elle doit choisir avant de lancer les lectures, tenir compte du nombre de places restantes et utiliser des durées qui incluent la proposition et la remise à jour du cache auxiliaire. En profondeur zéro, conserver ce cache pour une reprise a également un coût. Les mesures sans tête de l’essai 28 donnent donc seulement une référence pour ce cas.

En comptage, l’essai 28 atteint déjà le minimum de douze tours à une proposition pour 23 décisions. La marge de progression à cette profondeur vient du temps par tour : passer de 77,20 à 63,89 ms pour atteindre 30 tok/s. À deux propositions, les 128,68 ms de l’essai 29 exigeraient 3,86 décisions par tour à ce débit, alors que le maximum est trois. Ce calcul garde le coût moyen constant. Un segment plus facile peut aussi charger moins de poids.

Avec la projection partagée, passer de deux à trois propositions réduit le nombre de tours de 39 à 36 en français et de 9 à 7 en comptage. Le coût d’un tour peut donc augmenter au maximum de **8,3 % en français** et de **28,6 % en comptage** pour rester à égalité avec deux propositions. Pour viser 30 tok/s aux accords observés, il faut descendre à 58,33 ms et 109,52 ms respectivement. Ces seuils concernent les deux réponses courtes testées.

### Débit avec la projection de sortie partagée

| Tâche | MTP2 | MTP3 | Coût par tour MTP2 → MTP3 | Variation du débit |
|---|---:|---:|---:|---:|
| Français | 12,36 tok/s | 6,97 tok/s | 130,66 → 251,12 ms | −43,6 % |
| Comptage | 20,34 tok/s | 13,98 tok/s | 125,63 → 234,97 ms | −31,3 % |

Sur secteur, une chauffe et six passages par configuration et par tâche, ordre alterné, dérive maximale des demi-séries de 1,33 %. MTP2 gagne les douze comparaisons par rang de répétition. Pic processus : 7 754 717 544 octets. Les compteurs de chargement sont identiques aux contrôles CLI. Le coût augmente de 92 % en français et de 87 % en comptage, bien au-delà des seuils calculés. Traces : `31/bench-01.jsonl`.

Le nombre d’experts chargés ne suffit pas à expliquer cette hausse. Le produit dense à quatre lignes utilise jusqu’à 128 accumulateurs FP32 par thread. Les décompressions mémoire du processus augmentent aussi : en français, les médianes passent de 66 356 à 220 875. Ces observations ne permettent pas d’attribuer la variation à une seule cause.

## Essai 32 : réduire la largeur des tuiles à quatre positions

Pour les projections denses de moins de 16 384 colonnes, l’essai 32 calcule deux tuiles de seize sorties par groupe au lieu de quatre. Il double le nombre de groupes et ramène à 64 le nombre d’accumulateurs FP32 par thread. La projection de vocabulaire, déjà à deux tuiles, reste identique. Ce réglage conserve le même ordre de réduction, les quatre positions et les dix experts. Les contrôles comparent aussi le nombre de chargements et les octets écartés à chaque rang avec les relevés de l’essai 31.

| Tâche | MTP3 initial | MTP3 à tuiles réduites | Coût par tour | Dérive initiale / variante |
|---|---:|---:|---:|---:|
| Français | 7,07 tok/s | 11,44 tok/s | 247,36 → 152,98 ms | +0,20 / +1,61 % |
| Comptage | 13,46 tok/s | 21,51 tok/s | 244,21 → 152,75 ms | +5,67 / +3,56 % |

Sur secteur, après une chauffe, la variante est devant dans les six paires de chaque tâche. La dérive entre demi-séries rend l’ampleur de l’amélioration incertaine en comptage. Le pic processus atteint 7 753 259 320 octets. Les scores et états contrôlés sur 89 positions, les trois sorties CLI et les neuf requêtes du bridge sont conformes. Aucun repli mémoire ; les chargements et les octets écartés sont identiques dans les deux bras. Traces : `32/bench-01.jsonl`.

Le calcul à quatre lignes explique donc une partie du surcoût observé dans l’essai 31. Le compteur de décompressions mémoire varie également ; on n’a pas mesuré directement l’usage des registres. Le nouveau MTP3 et le MTP2 n’ont pas été comparés dans la même série.

À environ 153 ms par tour, 30 tok/s exigeraient 4,59 décisions par tour, pour quatre possibles. Même avec tous les accords, à durée moyenne inchangée, les réponses courtes plafonneraient à 25,74 tok/s en français et 25,09 en comptage. Ces estimations ne constituent pas une limite matérielle. La priorité est de réduire le coût de la vérification à une proposition et d’évaluer une politique qui puisse aussi la désactiver. La variante à tuiles réduites reste disponible dans le prototype.

## Essai 33 : tuiles des projections à deux positions en MTP1

Pour chacune des 313 matrices fixes, les trois largeurs de tuile reproduisent bit à bit les deux projections individuelles sur les entrées de contrôle. Les temps ci-dessous incluent la soumission et la synchronisation du lot. Chaque forme fait l’objet de douze mesures par largeur après chauffe, dans les six ordres possibles répétés deux fois.

| Exemple de forme | NT1 | NT2 | NT4 | Taille du lot |
|---|---:|---:|---:|---:|
| 3 072 × 9 216 K4 | 123,96 µs | 124,41 µs | 299,13 µs | 24 |
| 4 096 × 3 072 K4 | 64,69 µs | 63,54 µs | 146,08 µs | 24 |
| 3 072 × 262 144 K6 | 4,977 ms | 4,988 ms | 9,261 ms | 2 |

Temps médian par projection dans le lot. La table sélectionne NT1 pour sept formes et NT2 pour sept autres. Les très petits écarts entre NT1 et NT2, notamment sur le vocabulaire, peuvent relever du bruit : la dérive entre demi-séries atteint 6,5 % sur une forme. Le témoin utilise NT4 sauf pour le vocabulaire, déjà en NT2.

Les quatre contrôles sur 89 positions, avec les deux tables et les deux variantes de tête, reproduisent les scores et les états confirmés. Les 12 CLI conservent les textes, identifiants, compteurs de cache et reprises FP32. Les 36 requêtes du bridge passent. Traces : `33/{sweep-01,unit-01,paths-01}.jsonl`.

| Tâche et proposition | MTP1 initial | MTP1 réglé | ms/tour avant → après | Budget pour 30 tok/s |
|---|---:|---:|---:|---:|
| Français, complète | 17,93 tok/s | 21,34 tok/s | 83,66 → 70,30 | 50,00 ms |
| Comptage, compacte | 24,02 tok/s | 28,98 tok/s | 79,79 → 66,13 | 63,89 ms |

Sur secteur, après une chauffe et six passages alternés par bras et par tâche, la table est devant dans les douze paires. Chaque bras utilise le même exécutable. Les accords restent à 21/42 et 11/12. Dérive entre demi-séries : +2,12 % et −1,02 % en français, −2,78 % et +2,51 % en comptage. Le premier témoin français descend à 15,16 tok/s avec environ deux fois plus de décompressions que les autres répétitions. La plage du candidat est de 20,86–21,79 en français et 27,59–29,50 en comptage. Pic processus : 7 429 953 656 octets. Traces : `33/bench-01.jsonl`.

En comptage, la réponse entière prend 1,834 s en médiane avec le candidat, chargement exclu. C’est mieux que les 2,046 s du témoin MTP1. La campagne 28 mesurait 1,762 s sans tête. L’écart entre ces deux campagnes distinctes justifie un contrôle direct avant de choisir un mode pour les réponses courtes.

## Essai 34 : partager uniquement les experts communs

Chaque fois qu’au moins deux experts sont communs aux deux positions, le prototype décode une seule fois les poids de chaque expert commun pour ses deux activations. Les experts restants sont traités séparément. Le moteur rétablit les dix rangs de chaque liste avant de mélanger les contributions. Les deux configurations utilisent les tuiles denses de 33.

| Tâche | Experts communs sur dix, moyenne | Couples de produits économisés | Sans partage | Avec partage | Paires gagnées |
|---|---:|---:|---:|---:|---:|
| Français | 4,25 | 6 196 / 29 680 | 21,84 tok/s | 21,89 tok/s | 2/6 |
| Comptage | 2,34 | 1 256 / 11 760 | 29,11 tok/s | 29,38 tok/s | 4/6 |

Les compteurs incluent le préremplissage par paires. Le cache réutilisait déjà les lectures communes. Le découpage des lots entraîne des opérations de regroupement et de remise en ordre. La médiane change peu ; le meilleur passage à 30,23 tok/s en comptage est isolé. Le gain de débit reste incertain. Pic processus : 7 427 446 928 octets. Traces : `34/{unit-01,paths-01,bench-01}.jsonl`.

## Essai 35 : quand vaut-il la peine de s’abstenir ?

**Simulation sur les 63 décisions françaises.** On reprend les propositions de l’essai 22. Chaque tour simple coûte par hypothèse 43,20 ms (essai 28). Pour les 41 fenêtres à deux positions, on estime un coût de 70,73 ms chacune en soustrayant du temps de l’essai 33 un dernier tour simple avec 9,60 ms de proposition (sonde 30). La première colonne de débits suppose que l’on peut anticiper le seuil gratuitement. La seconde facture la proposition sur tous les tours simples.

| Politique simulée | Fenêtres | Bonus | Abstention gratuite | Tête déjà calculée |
|---|---:|---:|---:|---:|
| Toujours proposer | 41 | 21 | 21,41 tok/s | 21,34 tok/s |
| Confiance ≥ 0,50 | 25 | 17 | 23,55 tok/s | 21,90 tok/s |
| Confiance ≥ 0,90 | 12 | 10 | 24,05 tok/s | 20,91 tok/s |
| Connaissance des accords futurs | 21 | 21 | 26,33 tok/s | 24,29 tok/s |

Dans le scénario le plus favorable, en connaissant à l’avance les refus et en les évitant gratuitement, il faudrait encore réduire le coût d’une paire à 56,80 ms pour atteindre 30 tok/s. Ces estimations dépendent des réponses, du coût des tours simples et de la stabilité des temps par position. Aucun nouveau débit n’a été mesuré ici. Calcul et traces : `35/{replay35.py,ledger-02.jsonl}`.

## Essai 36 : quatre lecteurs pour la seconde position

Avec les tuiles de 33, quatre lecteurs sont demandés pour 4 008 des 4 335 paires de poids anticipées en français et 1 793 des 1 905 en comptage. Le reste des lots contient seulement deux plages de lecture. Les quatre contrôles des logits et des états confirmés, les douze commandes CLI et les 36 requêtes du bridge passent.

| Tâche | Deux lecteurs | Jusqu’à quatre lecteurs | Paires gagnées | Dérive des deux bras |
|---|---:|---:|---:|---:|
| Français | 21,78 tok/s | 22,02 tok/s | 5/6 | +0,18 % / +1,38 % |
| Comptage | 29,26 tok/s | 29,33 tok/s | 4/6 | +1,06 % / −1,96 % |

Le délai médian par tour baisse de 0,77 ms en français et de 0,16 ms en comptage. La variation entre demi-séries est trop grande pour conclure à un gain stable. Le prototype reste disponible pour un essai combiné. Pic processus : 7 424 661 624 octets. Traces : `36/{unit-01,paths-01,bench-01}.jsonl`.

## Essai 37 : comparaison directe avec et sans MTP1

Sur M5, le moteur local accepte maintenant `MLXL3_NEMO_MTP_TILES=1` pour une fenêtre à deux positions. La table modifie 313 projections de la cible. Le mode sans tête et les largeurs de tuiles d’origine restent accessibles avec le même exécutable. Les cinq contrôles physiques sur l’explication de l’arc-en-ciel retrouvent les logits et les états confirmés de la référence sur 89 positions. Les 15 commandes CLI et les 36 requêtes du bridge ont passé leurs contrôles.

| Tâche et configuration | Décodage | ms/tour | Chargement | Premier token après chargement | Réponse hors chargement |
|---|---:|---:|---:|---:|---:|
| Français sans MTP | 23,01 tok/s | 43,47 | 1,092 s | 1,346 s | 4,079 s |
| Français `2-io` initial | 18,23 tok/s | 82,30 | 1,290 s | 1,350 s | 4,796 s |
| Français `2-io` réglé | 22,14 tok/s | 67,74 | 1,286 s | 1,258 s | 4,112 s |
| Comptage sans MTP | 23,01 tok/s | 43,45 | 1,055 s | 1,067 s | 2,061 s |
| Comptage `compact-io` initial | 24,43 tok/s | 78,46 | 1,252 s | 1,081 s | 2,024 s |
| Comptage `compact-io` réglé | 29,54 tok/s | 64,90 | 1,251 s | 1,042 s | 1,816 s |

Médianes de six mesures sur secteur après une chauffe par configuration et par tâche, avec les six permutations des trois configurations. Les tuiles réglées devancent le MTP initial dans les douze comparaisons. Face au mode sans tête, le débit baisse de 3,76 % en français et augmente de 28,33 % en comptage. En français, le premier token plus rapide réduit à 32 ms l’écart des médianes de durée de réponse hors chargement. En comptage, le temps de chargement supplémentaire de la tête absorbe une grande partie du gain pour une seule réponse à froid.

Les accords restent à 21/42 en français et à 11/12 en comptage. Il manque 17,74 et 1,01 ms par tour pour tenir 30 tok/s. Les dérives entre demi-séries vont de −1,21 % à +2,49 %. Pic processus : 7 426 349 200 octets. Traces : `37/{unit-01,paths-01,bench-01}.jsonl`. L’[essai 45](#essai-45--parité-à-la-limite-de-contexte) complète ces contrôles sur une requête de 2 048 tokens en `2-io`.

## Essai 38 : prédécodage de la tête Shelf

Le prototype convertit une fois les sept matrices fixes en codes entiers. Les 70 778 880 codes et les 21 projections testées sont identiques bit à bit à leurs références. Les quatre contrôles numériques courts, 12 CLI et 36 requêtes du bridge passent. Le prédécodage ajoute environ 19 ms au chargement et 17,8 Mo de mémoire active MLX.

Sur six paires par tâche, le débit médian passe de 20,47 à 20,45 tok/s en français et de 27,53 à 28,22 tok/s en comptage. Le candidat gagne trois paires en français et cinq en comptage. Son débit en français baisse de 10,68 % entre les deux moitiés de la série. Ce résultat reste incertain. Pic processus : 7 460 870 312 octets. Traces : `38/{unit-01,paths-01,bench-01}.jsonl`.

## Trois tâches de décodage

| Tâche | Prompt exact | Limite de sortie | Décisions chronométrées |
|---|---|---:|---:|
| Prose française | Explique en français, en trois paragraphes détaillés, comment se forme un arc-en-ciel. | 64 | 63 |
| Comptage | List the numbers from 1 to 30, separated by commas. | 24 | 23 |
| Code Python | Write a Python function that merges two sorted lists. Include a short example. | 64 | 63 |

Le débit mesure le temps entre le premier et le dernier token émis. Le comptage s’arrête après `1, 2, 3, 4, 5, 6, 7, 8, `. Les 64 tokens du test Python couvrent le début de la fonction `merge_sorted_lists`, jusqu’à la première incrémentation de `i`. Ce test permet de comparer les vitesses sur le même préfixe et les mêmes choix de la cible. Il ne vérifie ni la fonction complète ni son exécution.

## Essai 40a : génération de code Python

Sur M5, le même moteur local que pour l’essai 37 traite un prompt de 21 tokens. Chaque configuration passe une chauffe puis six mesures sur secteur, dans les six ordres possibles. Les deux modes MTP1 utilisent les tuiles de l’essai 37. [Commande et variantes](../../modeles/nemochonk.md#mesurer-la-génération-de-code-python-sur-m5).

| Configuration | Débit médian | Accords | Tokens bonus | Durée par tour | Réponse hors chargement |
|---|---:|---:|---:|---:|---:|
| Sans MTP | 20,17 tok/s | — | 0 | 49,58 ms | 4,387 s |
| MTP1 `2-io` | 22,94 tok/s | 31/33 (93,9 %) | 30 | 83,23 ms | 3,917 s |
| MTP1 `compact-io` | 23,82 tok/s | 30/34 (88,2 %) | 29 | 77,79 ms | 3,867 s |

La tête compacte demande un tour de plus, mais chaque tour coûte en médiane 5,44 ms de moins. Elle dépasse la tête complète dans cinq des six paires. Les deux modes MTP1 devancent le témoin sans tête dans les six paires. La dérive entre demi-séries est de +2,74 %, +3,30 % et −0,02 % respectivement. Ces résultats portent sur ce seul début de fonction.

Les trois configurations reproduisent les 64 identifiants attendus en CLI et les 212 octets du texte dans le bridge. Les compteurs du cache concordent ; les états internes n’ont pas été comparés élément par élément sur cette tâche. Pic du processus pendant les mesures : 7 699 011 920 octets. Traces : `40/{paths-01,bench-01}.jsonl`.

## Essais 39 et 40b : quatre lecteurs, tête prédécodée et sélection CPU

La sélection conserve quatre maxima en parallèle puis cherche la première occurrence du maximum global. Sur 262 144 scores synthétiques, la vérification d’une proposition passe de 122,68 à 73,95 µs et le choix glouton de 473,06 à 73,93 µs. Les mesures suivantes portent sur les trois changements ensemble, avec les tuiles de 37 dans les deux configurations.

| Tâche | Témoin | Ensemble | Paires gagnées | Dérive témoin / ensemble |
|---|---:|---:|---:|---:|
| Français `2-io` | 20,18 tok/s | 21,88 tok/s | 5/6 | +9,79 % / +2,86 % |
| Comptage `compact-io` | 28,52 tok/s | 28,14 tok/s | 3/6 | +0,64 % / −6,29 % |
| Python `2-io` | 23,95 tok/s | 24,77 tok/s | 6/6 | −0,74 % / +0,68 % |

La règle définie avant l’essai 40a retenait la tête complète si la tête compacte produisait moins de 30 tokens bonus. Elle en a produit 29. En Python, la durée par tour passe de 79,70 à 77,08 ms avec les mêmes 31 accords sur 33. Pour atteindre 30 tok/s, il reste 13,45 ms à gagner par tour. La dérive des autres séries limite la portée du résultat. Traces : `39/{micro-02.log,unit-01.jsonl,paths-01.jsonl,bench-01.jsonl,code-01.jsonl}`.

Sur ce préfixe Python, le premier token arrive en 1,164 s contre 1,145 s après le chargement. La durée médiane des 64 tokens, premier token compris, baisse de 3,785 à 3,711 s. Les deux configurations retrouvent les mêmes 14 944 accès servis par le cache et utilisent les 4 159 prélectures. Le pic processus atteint 7 718 852 968 octets sur l’ensemble des contrôles et mesures Python.

## Essai 41 : où passe le temps de vérification ?

La largeur de quatre tuiles reste la plus rapide pour les 21 formes des experts. Les 156 comparaisons de matrices et de lots sont identiques bit à bit. Sur W1 avec dix experts, les largeurs 4, 2 et 1 coûtent respectivement 98,96, 107,54 et 124,39 µs par appel. Pour W2, les moyennes des médianes de un à dix experts sont 62,49, 67,37 et 79,45 µs en K1, puis 62,62, 67,63 et 80,39 µs en K2. Les largeurs qui accéléraient les projections fixes de deux lignes ne conviennent donc pas à ces produits indépendants.

Sur le témoin réglé de 37, après une chauffe et deux passages instrumentés en ordre inverse sur secteur :

| Tâche | Proposition (ms/tour) | Corps (ms/fenêtre) | Sortie (ms/fenêtre) | Décision (ms/fenêtre) | Vérification totale (ms/fenêtre) |
|---|---:|---:|---:|---:|---:|
| Français `2-io` | 9,93 | 56,20 | 8,31 | 0,98 | 65,49 |
| Français `compact-io` | 4,66 | 51,43 | 7,88 | 0,77 | 60,08 |
| Comptage `compact-io` | 5,17 | 54,16 | 7,84 | 0,47 | 62,48 |
| Python `compact-io` | 5,12 | 61,03 | 7,91 | 0,64 | 69,58 |
| Python `2-io` | 10,18 | 63,35 | 8,09 | 0,70 | 72,13 |

En mode compact, proposer un token coûte presque autant en Python qu’en comptage. L’écart apparaît dans le corps de la vérification. La première position demande en moyenne 89,74 paires absentes du cache par tour en Python contre 58,58 en comptage. La préparation et la lecture de ces paires prennent 24,80 contre 18,87 ms par tour. La préparation de la seconde position après soumission du premier calcul prend 7,75 contre 6,56 ms. Ces durées sont déjà incluses dans le traitement des couches. Elles comprennent les attentes côté hôte et ne mesurent pas isolément le SSD ou le GPU.

Le dernier tour peut être scalaire : Python compact compte 34 propositions et 33 fenêtres. La décision inclut le contrôle des valeurs finies, la sélection du premier gagnant et la confirmation éventuelle de la seconde position. Le choix du token bonus est effectué plus tard. En français `2-io`, la vérification varie de 69,99 à 60,98 ms entre les deux passages. Ces sondes servent au diagnostic. Traces : `41/{sweep-01,unit-01,paths-01,profile-01}.jsonl`.

## Essai 42 : lire huit codes en une fois

Chaque thread extrait huit indices de 16 bits qui se chevauchent. Du premier au dernier indice, il suffit de 23 bits en K1 ou 30 en K2. Le prototype lit deux mots adjacents, y compris au retour en début de tuile, et aligne les bits une seule fois. La table de décodage MCG, les huit multiplications-additions et leur ordre restent identiques. La comparaison porte sur les trois produits des experts, avec les largeurs de l’essai 41.

Le décodage Metal concorde avec le décodeur bit à bit pour 262 144 indices ; les 82 comparaisons de projections passent également. Sur 252 lots de 24 appels, le temps médian de W1 monte de 96,24 à 101,78 µs par appel. La médiane des dix tailles de lots de W2 passe de 62,30 à 63,02 µs en K1 et de 61,33 à 64,01 µs en K2. Seul W2 K1 avec un expert est plus rapide. Le lecteur existant adresse déjà les mêmes mots pour ses deux groupes de quatre indices ; une seule extraction ne garantit donc pas moins de lectures physiques. Le test sur le modèle complet n’a pas été déclenché. Traces : `42/sweep-01.{jsonl,log}`.

## Essai 43 : les deux rotations entre W1 et W2

[mlx-exl3](https://github.com/Weschera/mlx-exl3/blob/0746e01a44c9374214ecafbcb3b42bc2f5313053/src/mlx_exl3/kernels.py#L2680-L2710) regroupe la fin du calcul des experts, l’activation et la transformation de l’entrée de la projection suivante. [Ijah](https://github.com/publicExcess/ijah/blob/b8d000e571d3256a5aa7dc1e07aca3e787b093b2/kernels/fn_moe.metal#L349-L385) effectue ce travail au début du produit descendant. [Meld Turbo](https://github.com/MeldlabsAI/meld-turbo/blob/52b93670c04c4566a88896996e7aa3baf46efb45/patches/0013-Meld-Turbo-0.1.1-quality-profile-EXL3-experts-prompt.patch#L2805-L2826) conditionne la fusion à la forme et à l’activation du modèle. [TurboEXL3](https://github.com/davidtai/turboexl3/blob/965f1fdb2c48b307359c373f98ccb45d94c45eaa/src/core/kernels/decode/down.metal#L27-L48) prépare le vecteur dans le produit descendant, par bloc de sortie. [Sushi](https://github.com/beamivalice/sushi/blob/56fd2e7f158ed6143c20ffcbc031d441a1e35a90/src/expert_stream/decode_overlap.zig#L27-L40) traite séparément les experts en cache et les lectures en cours hors spéculation, une voie proche de l’essai 12.

Pour Nano, l’entrée de W2 comporte 4 096 valeurs par expert. Le prototype prépare ces valeurs une fois pour tous les blocs de sortie. Il conserve le calcul `tanh` puis ReLU au carré de Nano, les arrondis FP16 et la reprise FP32 de W1 en cas de débordement. Sur 28 couches et deux positions, cela évite de matérialiser 56 tableaux FP32 de 10 × 4 096 éléments. Le nombre de lectures physiques évitées dépend des caches du GPU.

Sur la couche 5, les 40 960 valeurs FP16 intermédiaires concordent bit à bit avec les rotations séparées, y compris en présence d’un débordement et d’une échelle nulle. Les onze répartitions K1/K2 reproduisent les dix projections individuelles. Après chauffe, la fusion réduit le temps médian dans neuf répartitions sur onze. La médiane de ces onze temps passe de 227,59 à 222,76 µs par appel (six lots de 24 par variante et par répartition). À titre d’ordre de grandeur, 56 fois cet écart représente 0,27 ms par fenêtre avant prise en compte du chevauchement avec les lectures. Traces : `43/sweep-01.{jsonl,log}`.

Les quatre contrôles sur 89 positions, les 16 CLI et les 40 requêtes du bridge retrouvent les références. Sur secteur, les 42 passages comprennent six chauffes et six paires par tâche :

| Tâche | Témoin → fusion (tok/s) | Témoin → fusion (ms/tour) | Paires gagnées | Dérive témoin / fusion |
|---|---:|---:|---:|---:|
| Français `2-io` | 18,95 → 19,34 | 79,15 → 77,58 | 4/6 | +10,18 % / +6,78 % |
| Comptage `compact-io` | 27,39 → 27,79 | 69,98 → 68,99 | 3/6 | +4,01 % / −2,32 % |
| Python `compact-io` | 23,58 → 23,36 | 78,59 → 79,32 | 3/6 | −2,09 % / −5,21 % |

La fusion s’exécute bien 56 fois par fenêtre et les compteurs d’experts concordent. La dérive entre demi-séries dépasse les petits écarts de débit. Aucun gain global n’est confirmé. Pic processus : 7 702 600 040 octets. Traces : `43/{unit-01,paths-01,bench-01}.jsonl`.

## Essai 44 : charger les échelles des experts une seule fois

[Sushi](https://github.com/beamivalice/sushi/blob/56fd2e7f158ed6143c20ffcbc031d441a1e35a90/src/expert_stream/decode_overlap.zig#L239-L252) peut réutiliser les petites échelles d’un expert alors que ses poids principaux doivent être relus. Sur Nano, le prototype charge les quatre vecteurs FP16 des 512 experts de chacune des 28 couches au démarrage. Cela représente 278 921 216 octets utiles. Chaque défaut de cache nécessite ensuite une seule plage de lecture au lieu de deux. Le volume économisé par défaut est faible : 19 456 octets face à un treillis de 1 179 648 ou 1 572 864 octets. L’intérêt éventuel dépend du coût de soumission de chaque lecture et du nombre de réponses sur lequel le chargement est amorti.

Le contrôle sur M5 retrouve les 14 336 plages d’échelles octet par octet par lecture indépendante du fichier. Sur chaque couche, le test charge dix experts dans un ordre imposé, une fois en lecture synchrone et une fois en lecture anticipée. Les 56 lots demandent chacun dix plages et restituent les treillis et les échelles dans l’ordre attendu. Un fichier temporaire sert à vérifier les erreurs de lecture, dont la reprise après échec asynchrone. Trace : `44/component-01.jsonl`.

Les quatre contrôles sur 89 positions réussissent. En CLI, le premier essai sur le français retrouve le texte et les 64 identifiants mais sert 17 352 accès depuis le cache, contre 17 355 pour le témoin. Le moteur calcule la place disponible après le chargement : la limite par couche tombe de 147 589 019 à 137 447 317 octets. L’essai 44b s’arrête à cette différence avant toute mesure de vitesse. Pour isoler le coût des lectures, 44c fixe la même limite de 128 Mio par couche dans les deux configurations et refuse de démarrer si le budget de 10 Go ne le permet pas. Traces : `44/{unit-01,paths-01}.jsonl`.

À capacité égale, les compteurs concordent entre les deux configurations. Les quatre contrôles sur 89 positions, les 16 CLI et les 40 requêtes du bridge passent. Sur secteur, après une chauffe par tâche et par variante, six paires donnent les médianes suivantes :

| Tâche | Décodage (tok/s) | Paires gagnées | Dérive témoin / préchargement | Chargement (s) | Premier token après chargement (s) | Durée totale (s) |
|---|---:|---:|---:|---:|---:|---:|
| Français `2-io` | 21,47 → 21,80 | 5/6 | +0,07 % / −1,28 % | 1,333 → 1,691 | 1,289 → 1,314 | 5,558 → 5,901 |
| Comptage `compact-io` | 29,23 → 29,48 | 5/6 | +1,58 % / +1,73 % | 1,297 → 1,595 | 1,087 → 1,081 | 3,168 → 3,455 |
| Python `compact-io` | 25,09 → 25,67 | 6/6 | −0,38 % / +0,39 % | 1,283 → 1,627 | 1,124 → 1,124 | 4,923 → 5,199 |

Le résultat le plus régulier est celui de Python : 73,85 → 72,19 ms par tour, 30 accords sur 34 et 29 bonus dans les deux cas. En comptage, l’écart est inférieur à la dérive. La durée totale médiane, chargement compris, augmente sur les trois tâches. L’intérêt éventuel pour plusieurs réponses avec un modèle déjà chargé reste à mesurer. Le processus culmine à 7 886 723 576 octets sur l’ensemble des contrôles. Traces : `44c/{unit-01,paths-01,bench-01}.jsonl`.

## Essai 45 : parité à la limite de contexte

Sur M5, le mode `2-io` avec `MLXL3_NEMO_MTP_TILES=1` reproduit le calcul scalaire sur une requête de **1 984 tokens d’entrée et 64 tokens de réponse**. Le texte commence par 1 958 mots de l’essai 11g et se termine par la question sur l’arc-en-ciel. Le dernier token émis n’est pas réinjecté. L’oracle compare donc 2 047 distributions de 262 144 logits, y compris pendant le préremplissage. Les **536 608 768 valeurs** sont finies et identiques bit à bit.

Le test compare les états GDP, les historiques de convolution et les clés et valeurs d’attention à chacune des 1 036 frontières confirmées. Les 991 paires de préremplissage et les 20 fenêtres acceptées avancent de deux positions. Les 22 fenêtres rejetées avancent d’une seule position. La CLI de l’essai 37 retrouve les 64 identifiants de référence, avec 20 accords sur 43 propositions et 20 tokens bonus. Les 31 767 prélectures sont utilisées. Le pic du processus CLI atteint 7 732 615 720 octets, celui des allocations MLX 6 909 476 380 octets.

Ce contrôle porte sur une seule séquence, avec la tête complète. La question est à la fin de l’entrée. La récupération d’une information enfouie, la tête compacte, les autres prototypes et les contextes au-delà de 2 048 tokens restent hors de ce contrôle. Traces : `45/long-01.jsonl`, `45/long-01{,-cli}.{txt,log}`.

## Essai 46 : sélection CPU, rotations fusionnées et échelles résidentes

Le même exécutable permet d’activer ou de désactiver ensemble les trois modifications des essais 39a, 43 et 44c. Les deux configurations gardent les tuiles de 37 pour les projections fixes, quatre tuiles pour les experts, deux lecteurs secondaires et 128 Mio de cache par couche. Les compteurs de cache et d’utilisation des échelles sont comparés à ceux de 44c. La sélection des tokens de référence conserve la recherche scalaire du premier maximum. Le test mesure l’effet de l’ensemble sur trois prompts, sans attribution à un composant particulier.

Sur secteur, après une chauffe par configuration et par tâche, six paires donnent les médianes suivantes. La durée à froid inclut le chargement, le premier token et le décodage.

| Tâche | Décodage (tok/s) | Temps par tour (ms) | Paires gagnées | Dérive témoin / ensemble | Durée à froid (s) |
|---|---:|---:|---:|---:|---:|
| Français `2-io` | 21,51 → 20,86 | 69,74 → 71,90 | 2/6 | −4,44 % / −0,85 % | 5,555 → 6,049 |
| Comptage `compact-io` | 28,01 → 30,02 | 68,44 → 63,85 | 4/6 | +5,29 % / −1,20 % | 3,270 → 3,437 |
| Python `compact-io` | 24,07 → 24,40 | 76,98 → 76,00 | 4/6 | +0,83 % / −6,20 % | 5,206 → 5,472 |

En comptage, les six débits du prototype sont 27,10, 30,28, 30,33, 30,13, 28,18 et 29,91 tok/s. La médiane dépasse de peu 30 tok/s. La variation du témoin et les trois passages sous le seuil limitent la conclusion. Sur Python, le cinquième passage ralentit dans les deux configurations (18,19 et 19,00 tok/s) ; les deux valeurs sont conservées. En français, la médiane baisse. Les trois requêtes sont plus lentes à froid.

Les quatre contrôles français sur 89 positions retrouvent les logits et les états confirmés. Les 16 CLI, 40 requêtes du bridge et 24 configurations invalides passent. Les accords restent à 21/42, 11/12 et 30/34, avec respectivement 21, 11 et 29 bonus. Le pic du processus atteint 7 888 296 440 octets. Le contrôle long de l’essai 45 concernait uniquement le témoin de 37.

Le prototype de l’essai 46 reste désactivé. L’[archive du prototype et des mesures](../../measurements/nemochonk-mtp1-20261218/README.md) fournit le patch applicable à `8de53c74b`, les empreintes des sources et les trois traces JSONL. Les mesures précèdent l’intégration de la PR #323.
