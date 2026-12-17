# Mistral 5 Nano EXL3 : coût du décodage sur M5

Le 17 décembre 2026, sur un M5 de 24 Gio, le moteur installé a produit **3,92 tokens/s** en médiane sur un comptage court. Les deux postes à travailler sont les évaluations MLX qui synchronisent les couches et la reconstruction des matrices des experts. **Un arrêt reproductible sur du texte français limite la portée du diagnostic.** Aucun changement de vitesse n’a été déployé.

## Ce que coûte un token après le premier

Durées murales moyennes de la sonde, en ms par intervalle. Les colonnes portent sur deux tâches différentes. Le temps est imputé à l’appel qui rend la main au CPU ; MLX peut y terminer des calculs demandés plus tôt. Le coût propre des synchronisations et le temps GPU seul restent inconnus.

| Appel | Comptage, 3 × 23 intervalles | Explication en français, 15 intervalles |
|---|---:|---:|
| Fin de couche (`streams.eval`, 44 appels) | 95,21 | 89,58 |
| Historique des convolutions (`next.eval`, 96) | 39,74 | 39,68 |
| État récurrent (`state.eval`, 32) | 16,34 | 15,73 |
| Allocation et lecture des tenseurs d’experts | 59,08 | 80,80 |
| Vérifications et construction des projections d’experts | 17,00 | 20,55 |
| Construction des calculs des experts | 7,07 | 8,13 |
| Routage et lecture des scores | 7,06 | 8,42 |
| Projection du vocabulaire et lecture des scores finaux | 8,32 | 9,37 |
| Autres opérations dans le pas de génération | 6,81 | 7,57 |
| **Total** | **256,63** | **279,82** |

Chaque token active 10 experts dans chacun des 28 blocs à routage. Dans [`Weights::routed`](../../../native/src/nemochonk/generate.rs#L118), le moteur recrée **560 projections** et charge **1 680 tenseurs**. Sur le préfixe français, cela représente 411,69 Mo de poids demandés par token, dont le compteur de lectures disque du processus macOS indique 86,02 Mo en moyenne. Les lectures peuvent profiter du cache de fichiers. Le temps de lecture inclut l’allocation et la copie. Accélérer seulement le SSD laisserait ces coûts et les évaluations MLX.

Un passage séparé du même préfixe a distingué les 44 fins de couche, avec les mêmes identifiants de tokens et les mêmes choix d’experts. **Les 28 blocs à experts concentrent 93,10 des 104,01 ms de fin de couche (89,5 %)**, contre 10,90 ms pour les 16 autres blocs. Le total de ce passage était de 258,92 ms/token. Ces appels terminent aussi des opérations partagées et des calculs d’attention. Leur durée ne mesure pas directement le coût des seuls experts.

## Arrêt au 24e token de réponse

Sur l’explication de l’arc-en-ciel, la sonde a contrôlé les tableaux à la position 49 (26 tokens de prompt et 23 sorties déjà émises). Les lectures supplémentaires de ce passage excluent toute interprétation de ses temps.

| Point de contrôle | Résultat |
|---|---|
| Sortie de la couche 70 | 9 216 valeurs finies |
| Entrée de `layers.71.ffn.ffn.w2` | 12 288 valeurs finies, maximum absolu 250,30 |
| Sortie de cette projection dense | **3 infinis** sur 3 072 valeurs |
| Flux résiduels en sortie de couche 71 | 9 infinis sur 9 216 valeurs |
| Entrée de la projection du vocabulaire | 3 NaN sur 3 072 valeurs |
| Scores finaux | 262 144 NaN sur 262 144 valeurs |

La première anomalie observée se situe dans la projection dense W2 de la couche 71. Les deux vecteurs d’échelle du fichier sont finis. Le [chemin de sortie EXL3](../../../native/src/linear.rs#L1224) convertit en FP16 avant la transformée de Hadamard et la multiplication par les échelles. Il faut comparer les intermédiaires à une référence en FP32 pour identifier l’opération qui déborde. Conserver le rejet des scores non finis. L’arrêt est reproductible pour ce prompt ; il ne définit pas une limite générale de 23 tokens.

## Ordre des essais proposés

1. **Rétablir une référence numérique stable.** Utiliser le cas d’arrêt ci-dessous, puis vérifier les logits, les états récurrents et les routes avant tout essai de vitesse. Comparer les tokens seuls masquerait une dérive qui ne change pas encore le meilleur score.
2. **Conserver les projections prêtes à utiliser.** Commencer par 32 paires de matrices par couche avec une limite de mémoire globale. Préserver les dix experts du token courant jusqu’à la fin des calculs. Le surcoût des objets MLX et la pression sur le cache de fichiers doivent être mesurés. Un cache de 64 paires double le budget pour environ 12 points de réutilisation supplémentaires en français.
3. **Regrouper les experts par largeur réelle.** Les 14 336 matrices W1 sont K2. Les W2 sont K1 pour 6 560 experts et K2 pour 7 776. Leurs segments peuvent être disjoints. Un lot W1 et un ou deux lots W2 par couche ramèneraient les 560 projections à 76,33 groupes en moyenne sur le préfixe français, 80,30 sur le comptage. Le travail mathématique reste le même. Conserver l’ordre du top-10 avant la pondération, les arrondis et la réduction. Le prototype [`Bank`](../../../native/src/nemochonk/experts.rs#L112) suppose MUL1 ; cette quantification utilise MCG.
4. **Regrouper les évaluations de la récurrence.** Tester une évaluation conjointe des trois historiques Q/K/V et de l’état, sans changer l’ordre des trois mises à jour de `delta`. Contrôler que le graphe reste borné. Le routeur dépend de l’entrée de couche : on peut aussi tester le recouvrement des lectures d’experts avec l’attention et le calcul partagé. Chronométrer séparément ces essais.

### Simulation du cache par couche

Simulation LRU sur les identifiants réellement sélectionnés, préremplie avec le prompt et le premier token. Chaque groupe de dix est consulté avant l’éviction. On compte 6 440 sélections sur une trace de comptage (les trois sont identiques) et 4 200 en français.

| Paires par couche | Plafond des poids seuls | Succès, comptage | Succès, français | Octets logiques réutilisés, français |
|---:|---:|---:|---:|---:|
| 10 | 0,45 Go | 19,2 % | 41,3 % | 42,5 % |
| 32 | 1,43 Go | 67,3 % | 62,5 % | 63,7 % |
| 64 | 2,85 Go | 81,4 % | 74,7 % | 75,7 % |
| 96 | 4,28 Go | 85,3 % | 79,7 % | 80,5 % |

Le plafond utilise 28 couches × capacité × 1 592 320 octets. L’autre format de paire occupe 1 199 104 octets. Aucun gain de débit ni volume SSD évité ne se déduit directement des taux de succès.

## Protocole et limites

Trellis Desktop 3.0.1 b137, moteur 2.0.67, MLX 0.32.2, source `6a555eddeef06a9c6d9dc04aa24f17880504b16a`, M5 sur secteur sans mode économie. Un seul modèle à la fois : `Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw` à la révision `9ae5d759dc913e1477eb2f6b006c8bad473cc962`. Mesures CLI `nemo` en décodage glouton, un processus par passage. Le débit exclut le chargement, le prompt et le premier token.

- Contrôle : réponse Paris et fin de séquence correctes sur les deux binaires. Une chauffe de chaque, puis installé/sonde, sonde/installé, installé/sonde avec `List the numbers from 1 to 30, separated by commas.` (19 tokens en entrée, `-n 24`). Texte et 24 identifiants conformes à l’essai 06b. Installé : 3,917 / 3,780 / 3,976 tokens/s ; sonde : 3,873 / 3,878 / 3,877. Premier token installé médian 6,62 s hors chargement. Pic MLX 4,20 Go, empreinte du processus environ 4,52 Go sur la sonde. Les 6,91 tokens/s historiques sur batterie ont été mesurés dans d’autres conditions. La cause de l’écart reste ouverte.
- Cas d’arrêt : `Explique en français, en trois paragraphes détaillés, comment se forme un arc-en-ciel.` (26 tokens en entrée, `-n 64`). Le moteur installé et la sonde s’arrêtent avec `invalid NemoChonk logits` après le même texte de 111 octets. La sonde a émis 23 tokens et échoue au 24e. Aucun débit retenu pour ces passages.
- Préfixe séparé avec `-n 16` : 16 identifiants et texte identiques, 3,186 / 3,554 / 3,820 tokens/s (installé, sonde, installé). La dérive empêche toute comparaison fine. Ce préfixe ne permet pas de prédire une réponse longue.

Voir le [journal des essais 08 à 08e](../../../opti.md) et les traces locales dans `build/nemochonk-20261217/08/`. Les données de profilage proviennent d’une copie instrumentée. Aucun réglage de l’application installée n’a changé.
