# Trellis · préfill de Qwen4-35B-A3B sur Apple M5

Le préfill de 512 tokens prend environ deux fois moins de temps sur les deux profils texte essayés. Ce résultat compare deux chemins du même binaire. La base Git `f615bff6fd74d11a5df793c00a50949c25dd4e1b` refuse les deux checkpoints Qwen4. La référence A utilise donc le nouveau chargeur avec les optimisations de calcul désactivées. Cette comparaison ne mesure aucun écart avec EXL3, une autre quantification, une autre application ou une release antérieure.

## Résultats sur le bridge

M5 à 10 cœurs GPU et 24 Gio, macOS 27.3 (26C60), MLX 0.32.2, Rust 1.100.0. Compilation release avec mlx et chat, binaire SHA-256 `4e1863342e2460b46525cfcfb808fefacbfd31e897028437b2da492743856b7d`. Un modèle à la fois, quatre paires en ordre ABBABAAB, prompts texte de 512 tokens évalués intégralement, génération gloutonne de quatre tokens, cache de préfixe et spéculation désactivés. Chaque processus commence par une chauffe de 512 tokens puis un contrôle de 96 tokens. Le pilote vérifie Paris, les identifiants générés et le motif d’arrêt.

| Profil | Débit A → B en tok/s | Gain médian apparié | Premier token A → B en s | Variation médiane appariée |
| --- | ---: | ---: | ---: | ---: |
| [EXLR8 K2 small, série P4](exlr8.json) | 9,94 → 19,49 | +94,73 % | 51,52 → 26,28 | −48,65 % |
| [FITQ 3.20 A8](fitq.json) | 12,44 → 25,51 | +105,04 % | 41,15 → 20,07 | −51,22 % |

Les colonnes A et B sont des médianes de temps ou débits. Les variations sont calculées paire par paire avant d’en prendre la médiane. Le temps jusqu’au premier token exclut l’ouverture du modèle. En B celle-ci prend 3,75 s pour K2 et 21,44 s pour FITQ en médiane. L’effet relatif est cohérent quel que soit l’ordre. Le faible nombre de paires ne permet pas de généraliser à d’autres puces, tailles de prompt ou usages simultanés.

| Variation du débit | AB 1 | BA 2 | BA 3 | AB 4 |
| --- | ---: | ---: | ---: | ---: |
| EXLR8 K2 P4 | +92,76 % | +98,21 % | +93,91 % | +95,55 % |
| FITQ | +109,75 % | +102,11 % | +104,78 % | +105,29 % |

- FITQ est resté sur secteur aux 16 relevés, de 60 à 75 % de batterie. Le débit B varie entre 25,43 et 25,55 tok/s. Trois étapes de décodage, avec des écarts sensibles, ne suffisent pas à caractériser la vitesse de génération.
- La [première série K2](exlr8-mixed-power.json) a subi une baisse de débit des deux bras pendant une transition batterie vers secteur. Nous la conservons séparément. P4 démarre sur secteur à 75 % et atteint 80 %. Quinze relevés sur seize indiquent le secteur, le dernier signale une décharge. Le débit B varie entre 18,81 et 19,80 tok/s.
- Le [contrôle P5 de la quatrième paire K2](exlr8-pair4.json) rejoue exactement les trois prompts Archive 04 dans chaque bras. Les quatre relevés signalent la batterie à 80 %. Même binaire et mêmes IDs, 10,70 → 19,68 tok/s (+83,89 %). Remplacer la quatrième paire P4 par cette répétition donne +93,33 % en médiane et −48,27 % au premier token. Ce contrôle confirme le sens du gain. Aucune des séries EXLR8 complètes ne permet de conclure à un débit propre au secteur.
- Le swap était actif. Aucun avertissement thermique n’apparaît aux relevés des campagnes retenues. Chaque comparaison utilise les mêmes poids dans les deux bras. Quatre paires ne constituent pas une étude de performance intermodèles.
- Le [compte analytique des projections](reproduction.md) donne 0,0559 → 0,1095 TFLOP/s équivalents en K2 et 0,0699 → 0,1433 en FITQ, avec des maxima observés de 0,1112 et 0,1436 en B. Ce calcul ne renseigne ni sur le pic physique du M5 ni sur le taux d’utilisation des unités matricielles.

## Kernels et chemins de chargement

En K2, le lecteur spécialisé extrait un état de 16 bits depuis un ou deux mots de 32 bits de la tuile. Le lecteur générique assemble quatre octets. À partir de 16 lignes, un tri GPU regroupe les affectations par expert. Le kernel partage le décodage des poids entre au plus quatre affectations contiguës du même expert. Les résultats retournent dans les emplacements du routage initial avant la réduction pondérée. Les projections denses Q8 de groupe 32 réutilisent le poids sur deux ou quatre lignes. La PLE NF4 reste accessible ligne par ligne.

Le profil FITQ contient des experts de débits différents. Le calcul A8 utilise une accumulation entière et partage les activations de gate/up. L’optimisation regroupe les affectations à partir de 32 lignes. Les projections denses réutilisent le décodage de quatre valeurs sur plusieurs lignes. QKV et Z du GDN peuvent partager la rotation et la préparation A8 lorsque leurs signes, dimensions et paramètres correspondent. Les tables int8row utilisent des offsets de données et d’échelles distincts. La vérification complète du conteneur conserve SHA-256 et permet les instructions matérielles sur macOS arm64.

## Correction et portée

- [Sorties physiques détaillées](metal.md). Les six comparaisons A/B des empreintes de logits et d’état coïncident, pour 37, 600 et 2 600 tokens et 24 étapes gloutonnes à chaque longueur. Chaque empreinte couvre 11 919 360 octets de logits et 101 tableaux d’état. Les IDs concordent. Les mesures de vitesse sont limitées à 512 tokens.
- La comparaison séquentiel contre lot est un contrôle distinct. Même top-1 sur 45 tokens, KL de 0,00187 en K2 et 0,0165 en FITQ, seuil de 0,05. Découper 48 lignes en deux lots de 24 préserve exactement les logits. Changer les suffixes à 45 et 98 tokens préserve les positions antérieures.
- K2, 4 096 valeurs de la couche 0 comparées à un oracle scalaire FP64. Erreur absolue maximale de 1,58 × 10⁻⁷ avant arrondi, 12 écarts face à un arrondi direct depuis FP64. Les trois lecteurs Metal comparés sont identiques au bit en FP32 et FP16 sur cet échantillon. FITQ, L2 relatif et erreur maximale nuls à 1 et 33 lignes face au calcul indépendant par le décodeur C99 normatif et NumPy. Le test détecte une permutation des experts. Aucun de ces tests ne garantit la qualité sur un corpus complet.
- Les JSON conservent les temps par requête, les empreintes des prompts, les réponses, les IDs, les conditions, l’ordre, les agrégats et l’empreinte du rapport brut. Les chemins locaux, l’identifiant de batterie et les données de démarrage propres à la machine sont écartés. Le [protocole reproductible](reproduction.md) détaille les modèles, options et contrats. Les résultats négatifs et limites de vérification figurent dans [le journal](../../../opti.md), entrée TRELLIS-Q4-PACKED-20261211.
