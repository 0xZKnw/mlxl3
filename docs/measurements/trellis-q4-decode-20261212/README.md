# Trellis · génération de Qwen4-35B-A3B sur M5

**Sur quatre requêtes de code, EXLR8 passe de 10,88 à 22,52 tok/s et FITQ de 12,09 à 17,70 tok/s.** Les huit comparaisons appariées favorisent les nouveaux kernels. Le modèle Mia EXL3 v2 installé atteint 27,65 tok/s sur les mêmes prompts en génération gloutonne. Les 4 tok/s signalés dans l’app ne se reproduisent pas ici.

| Modèle | P1 en tok/s | Optimisé en tok/s | Variation du débit cumulé | Gain par paire |
|---|---:|---:|---:|---:|
| [EXLR8 K2](ex.json) | 10,88 | 22,52 | +106,9 % | +97,5 % à +118,7 % |
| [FITQ 3.20 A8](fq.json) | 12,09 | 17,70 | +46,5 % | +27,9 % à +57,2 % |

Chaque prompt contient 128 tokens et chaque réponse 128 tokens générés. Les mesures excluent le premier token, soit 508 intervalles chronométrés par bras. Le test utilise le vrai bridge du CLI local, quatre processus en ordre ABBA et deux requêtes mesurées par processus. Les deux bras exécutent exactement le même chemin pour [EXL3](mia.json), qui sert de témoin de variabilité. Ses huit réponses sont regroupées pour la comparaison (1 016 intervalles).

| Modèle | A · tok/s par prompt | B · tok/s par prompt |
|---|---|---|
| EXLR8 | 11,81 / 11,70 / 10,35 / 9,92 | 23,76 / 23,10 / 21,66 / 21,69 |
| FITQ | 11,85 / 12,03 / 12,31 / 12,16 | 18,63 / 15,39 / 18,56 / 18,72 |
| EXL3, chemin inchangé | 27,94 / 30,18 / 25,86 / 26,64 | 27,94 / 28,72 / 26,90 / 27,48 |

24/24 relevés sur batterie, charge 60 → 56 %, 24/24 relevés sans alerte de température ni de performance. Le swap était actif. Les débits de référence EXLR8 baissent en fin de série. La réponse FITQ la plus lente est conservée. Le gain est observable sur chaque paire, son ampleur reste propre à cette série. Ces mesures n’évaluent ni l’interface de l’app, ni un long historique Agent, ni d’autres températures d’échantillonnage.

## Le seuil EXL3

En conservant ces checkpoints et la génération token par token, rattraper EXL3 demanderait encore **+22,8 %** de débit pour EXLR8 et **+56,2 %** pour FITQ. Le temps par intervalle devrait passer de 44,4 ou 56,5 ms à moins de 36,2 ms. EXLR8 est le candidat le plus proche. La tête de vocabulaire et les flux de poids actifs expliquent une partie des contraintes, sans imposer à eux seuls une limite théorique. Les checkpoints diffèrent et cette comparaison ne permet pas de classer les formats à qualité égale.

## Correction et intégration

Les empreintes des logits et de l’état correspondent à P1 pour 37, 600 et 2 600 tokens d’entrée sur les deux checkpoints, et les 144 IDs vérifiés sont identiques. Les onze tests physiques de projections, routage et décodage des poids et les deux tests d’empreintes passent. Sur le bridge, les empreintes des tokens et les textes sont identiques entre A et B pour chaque paire du même modèle. Aucune mesure de perplexité sur corpus.

Les changements sont locaux au moteur et au pilote, avec repli via `TRELLIS_Q4_DECODE=0`. Aucune mise à jour de l’application installée. Les traces compactes lient les résultats au binaire testé et aux rapports bruts locaux.

[Protocole, formats et limites](reproduction.md) · [Sources modifiées, binaires et contrôles](checks.json) · [Microbenchmarks](micro.json)
