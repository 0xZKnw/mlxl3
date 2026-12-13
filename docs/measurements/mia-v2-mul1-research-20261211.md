# Mia v2 sur M5 · Recherche sur le decode MUL1, 11 décembre 2026

Le regroupement des experts communs aux deux lignes MTP1 donne **34,42 tok/s**, contre **34,50 tok/s** pour le chemin déjà livré. La variation médiane des quatre paires est de **−0,09 %**. La quantité de poids que le moteur peut mutualiser est mesurable, mais le panneau générique ne transforme pas cette économie en gain de decode sur la salutation de l’Agent.

## Même prompt dans le contrôleur Agent

MLXL3 Desktop v3 bêta 2 build 121, Apple M5 24 Go, MLX 0.32.2, Mia v2 à la révision `9dbd9059`. Le banc exerce le contrôleur Rune de production sans rendu de fenêtre, Pi livré, le serveur HTTP instrumenté commun et le bridge natif. Le moteur expérimental contient les deux chemins. Son réglage sélectionne l'un ou l'autre au lancement. La fusion HC et MTP à profondeur 1 sont actifs dans les deux bras.

Chaque mesure ouvre un processus, un modèle et une tête de proposition neufs. Le modèle évalue les 3 242 tokens du prompt avec les huit outils de l’Agent. Aucun token du cache de préfixe n’est réutilisé. Le cache de fichiers de macOS peut rester chaud. Température 1, top-k 20, top-p 0,95, effort élevé, même graine dans chaque paire. Ordre des bras inversé à chaque graine, une paire par graine. Mac sur batterie de 15 à 14 % pendant la série chronométrée, sans alerte thermique ou de performance rapportée.

| Graine | Tokens générés | Propositions acceptées | Témoin en tok/s | Panneau en tok/s | Écart |
|---:|---:|---:|---:|---:|---:|
| 42 | 41 | 16/25 | 36,47 | 36,44 | −0,07 % |
| 43 | 61 | 25/37 | 34,75 | 34,72 | −0,10 % |
| 44 | 70 | 25/45 | 33,51 | 33,87 | +1,10 % |
| 45 | 43 | 17/26 | 34,25 | 34,12 | −0,38 % |

Le débit médian vu par le bridge est de 34,24 tok/s dans les deux bras. Le TTFT médian de l’Agent passe de 10,83 à 10,89 s, et le temps total médian de 12,24 à 12,61 s. Les distributions de ces mesures courtes sont sensibles à la graine. Les trois tours de qualification sont exclus du temps publié.

Le contrôle numérique sur la graine 42 couvre 25 vérifications × 40 couches × 4 096 valeurs FP32. Les 4 096 000 valeurs de sortie du MoE, partie partagée comprise, sont finies et identiques au bit. Pour les quatre graines, chaque variante retrouve les empreintes de la requête, des tokens générés et de l’historique, ainsi que les acceptations du moteur installé. Au total, 83 propositions sur 133 sont acceptées (62,4 %). La graine et les compteurs du tour affiché à 28,4 tok/s dans la capture ne sont pas enregistrés.

## Ce que les microbenchmarks permettent d’écarter

| Essai | Mesure sur M5 | Décision |
|---|---|---|
| Replier la somme des octets de MUL1 par multiplication entière | −7,31 % de débit sur gate/up à deux lignes et −6,71 % sur down dans le premier banc MLX | Écarté |
| Traiter deux affines FP16 en `half2` | Temps GPU reconverti en débit, −1,60 % sur gate/up M2, −1,35 % sur down M2, −1,52 % sur down M1 | Écarté |
| Reconstruire huit états de treillis K2 à la fois | Le premier chronomètre MLX indique +7,43 % sur gate/up M2. L’horloge GPU donne −6,60 %. Sur down M2, −0,61 % | Écarté |
| Réutiliser H128 entre gate et up | Sur 10 240 experts et 40 couches, zéro paire possède des échelles d’entrée identiques au bit | Inapplicable au checkpoint v2 |
| Optimiser l’arithmétique de la tête cible K6 | 381,42 Mo de treillis, 3,111 ms pour deux lignes. Une ablation qui remplace le décodage par une valeur fausse donne 3,032 ms, soit ~0,08 ms de différence entre médianes | Priorité faible pour cette forme |

Le criblage K2 porte sur les poids réels de la première couche et des activations déterministes après H128. Chaque variante reproduit la table CPU indépendante sur les 65 536 états et les 221 184 partiels FP32 contrôlés. La contre-épreuve à l’horloge matérielle utilise 24 blocs croisés de 16 dispatches par forme. Les travaux de TensorFold sur les paires FP16 et les lecteurs de treillis spécialisés d’ExLlamaV3 ont orienté le choix des variantes. [TensorFold, shader Metal K4](https://github.com/ashhart/TensorFold/blob/f8ce2c2a7f3138ed20a131f0adb7cf2a5e2578b9/zig/kernels/metal/qwen4/moe_exl3.metal#L72-L126) · [ExLlamaV3, lecteurs CUDA](https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/quant/exl3_dq.cuh#L173-L217)

Pour la tête K6, les 496 640 partiels de deux lignes correspondent au bit à deux appels sériels d’une ligne. Sur les 24 blocs croisés, l’ablation du décodage réduit le temps apparié de 2,63 %. Remplacer les lectures de poids par un calcul d’indices le réduit de 13,10 %. Ces deux ablations changent les résultats numériques et servent à estimer le coût des opérations.

## Pourquoi essayer de partager les poids des experts

La sonde sur le vérificateur MTP1 compte **4,144 experts communs sur 8**, en moyenne sur **5 320 décisions de couche**. Un partage idéal éviterait **25,90 % des 16 décodages logiques de poids d’experts** par couche et par paire de tokens. Le routage, les échelles propres à chaque ligne, les produits scalaires, les autres couches et l’échantillonnage ont encore un coût.

Sur la première couche isolée, le panneau générique atteint +5,54 % quand quatre experts coïncident et +27,20 % quand les huit coïncident. Ce banc lance les deux projections avec des entrées indépendantes. Le parcours Agent ajoute notamment la dépendance réelle entre gate/up, l’activation GLU et down. Il donne le résultat du tableau ci-dessus. Des implémentations apparentées exploitent aussi la localité des experts ou un traitement par panneaux. [oMLX, ordre des experts](https://github.com/jundot/omlx/pull/5572) · [MTPLX, panneaux d’experts](https://github.com/youssofal/MTPLX/blob/3890be556160af48887d5bfbf5304c4ad5b9417f/mtplx/models/inkling/fast/experts.py#L870-L882)

## Essai d’écriture directe

Une seconde variante fait toute la projection en un seul dispatch. Quand les deux tokens choisissent le même expert, un seul groupe décode les poids et écrit les deux résultats directement aux bonnes positions. Trouver le partenaire dans le noyau et garder les deux accumulateurs a un coût. Voici les variations médianes appariées de débit à l’horloge Metal sur 24 blocs par cellule.

| Experts communs sur huit | Gate/up | Down |
|---:|---:|---:|
| 0 | −30,90 % | −26,49 % |
| 4 | −18,46 % | −10,92 % |
| 8 | +14,88 % | +21,47 % |

Huit experts identiques n’apparaissent que 82 fois sur 5 320, soit 1,54 % des cas dans l’Agent. Le résultat gate/up dérive entre les moitiés de série et la médiane down à quatre experts communs régresse d’environ 11 % dans chaque moitié. Variante écartée au criblage. Les 1 769 472 valeurs FP32 vérifiées couvrent les neuf intersections avec deux ordres de routes, contre un oracle CPU à impulsions et contre le noyau MLX de production sur des entrées denses. Deux mutations qui suppriment la seconde écriture sont détectées.

## Pistes encore ouvertes

La première mesure que je ferais porte sur les projections MUL1 K5 des 30 couches GDN. Leurs treillis de poids totalisent 629,1 Mo pour QKV, Z et la projection de sortie. Un profil GPU sur les couches distinctes, avec les deux lignes MTP1, permettrait de voir si le temps vient du décompactage ou de la lecture des poids. Les résultats de la tête K6 ne permettent pas de le déduire.

Une deuxième piste porte sur le prélèvement des logits après la tête. Le chemin d’échantillonnage MTP peut relire 2 × 248 320 FP32, soit 1,99 Mo par vérification avant les copies CPU. Le réglage expérimental existant `MLXL3_TOPK_READBACK=1` permet de tester une relecture réduite avec contrôle du nombre d'utilisations et de replis. Son effet sur ce prompt reste à mesurer.

## Reproduction et portée

Les [mesures brutes expurgées](mia-v2-mul1-research-20261211.json) contiennent les chronos individuels, empreintes, compteurs, histogrammes par couche, géométries et conditions. Le banc et les deux moteurs de recherche sont conservés dans le worktree local `mia-v2-decode/mlxl3` sous `build/mul1-research-20261211/`. Les exécutables partagent les bibliothèques de l’app installée. Les campagnes écrivent dans des répertoires neufs et nécessitent que le modèle de l’interface soit déchargé pour qu’un seul moteur utilise le GPU.

```sh
r=build/mul1-research-20261211
python3 "$r/trace_campaign.py" "$r/trace-replay" "$r/route-probe/engine-route"
python3 "$r/wave_panel.py" "$r/panel-agent-replay" "$r/panel-probe/engine-panel"
```

Le criblage Metal utilise l’environnement Python MLX 0.32.2 du projet. CBMC valide l’identité entière expérimentale sur tous les mots non signés de 32 bits. Deux harnais Kani vérifient les gardes du panneau et deux autres des propriétés bornées de la sonde de routes. Les comparaisons sur le GPU physique couvrent les sorties et les charges détaillées ci-dessus. Les prototypes sont restés dans le worktree. Le moteur installé de la bêta 2 conserve l’empreinte `ae85fd6d…dc1339`.
