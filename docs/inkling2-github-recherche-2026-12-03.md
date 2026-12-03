# Inkling 2 Mini — panorama des implémentations GitHub (AR et DFlash2), 2026-12-03

Entrée du journal : `RESEARCH-2026-12-03-INK2M-GITHUB-ALL` (`opti.md`). Lecture seule : `gh search`, `gh api`,
clones superficiels dans le bloc-notes de session (temporaires, non conservés) ; rien exécuté, compilé ni téléchargé
(poids), aucun code repris. **Chiffres = ceux des auteurs, non reproduits.** Nos chiffres de référence (journal
d'`origin/main` `57072ca10`) : M5 10 cœurs GPU, ≈ 153 Go/s ; AR ≈ 36 ms/token au harnais (≈ 28 tok/s au bridge) ;
vérification de T lignes ≈ 37 ms + ≈ 10,1 ms par ligne en plus (panneau exact L3-3) ; DFlash2 sur `gencode1`
(code anglais, T = 1) 28,3 → 37,6 tok/s (×1,33, indicatif).

## 1. Recensement

`gh search repos` (« inkling 2 mini », « inkling2 », « Inkling-2-Mini », « inkling2_loop », « Inkling-2-Mini-DFlash2 »,
« inkling mlx », « inkling apple silicon ») et `gh search code "Inkling-2-Mini-DFlash2"` : **≈ 120 dépôts** au
2026-12-03. Après tri : ≈ 25 moteurs avec du code d'inférence propre, ≈ 15 dépôts qui utilisent DFlash2, le reste =
recettes de service (vLLM/SGLang/TensorFold/Strata en conteneur), quantifications, entraînement/LoRA, applications.
Déjà lus avant ce passage (seuls les changements depuis comptent) : Maya, MTPLX, Splash, Exo, llama.cpp, Ollama,
ExLlamaV3, vLLM, SGLang, mlx-vlm/Neywa, Sushi, Loom, TensorFold, Delphi.

## 2. Moteurs Apple Silicon (le plus directement transposable)

| Projet (SHA lu) | Machine | AR | Avec drafter | Facteur | Remarques |
|---|---|---|---|---|---|
| **Nous** | M5 (≈ 153 Go/s) | ≈ 28 tok/s (EXL3 3,33, denses et tête 8 bits) | DFlash2 37,6 (code) | ×1,33 | vérif. +10,1 ms/ligne ≈ 0,28 pas |
| **llama.cpp patché** `vasanthsreeram/inkling-apple-silicon` `c9c386b8` | **M5 Air** (même puce de base) | **31,9–33,7 tok/s** (tout 4 bits, 3,0 Go/token) | DSpark **plus lent** | < 1 | ≈ 2 086 kernels / 1 593 barrières par token |
| **tqLLM** `turbo-tan/tqllm` `9a813d93` (moteur MLX + Metal) | M5 Pro (≈ 2× notre bande passante) | 40,4 exact (BF16 denses, NVFP4) ; 48,3 denses 8 bits | DFlash2 exact 63,5 → 79,3 ; denses 4 bits 90,3 | ×1,55–1,9 | 5 prompts sans réflexion (code, maths, JSON, prose, résumé) |
| **Tessera** `kindlingai/tessera` `2bb0a734` + recette `bertholomus/…-mac24` `ad0624b6` | M4 Mac mini (≈ 120 Go/s) | 13–14 tok/s (EXLR8 2,25 bpw, KV FP8) | DFlash2 35–41 code, 26 prose | ×2,5 code, ×1,9 prose | AR lent → une ligne vérifiée coûte ≈ 9 % d'un pas (modèle de coût `mtp_metal` : 118 ms + 10,5 ms/ligne) |
| **mlx-vlm** `internet-projects/inkling2-mlx` `a1c2d354` | M5 Max | 83–87 (4 bits) | DFlash2 : chat 66–67 (**perte**), code 98 ; avec arrêt auto chat 82–85 | 0,8–1,15 | « auto-off » par requête |
| **EternaPeptix** `inkling-mini-2-mlx` `13a696af` | M3 Ultra | 106 | DFlash2 Q4 + arbre W 8 : 136–148 ; + recherche dans le prompt jusqu'à ×3,05 | ×1,3–1,4 | tout bit à bit ; lots C = 2..32 |
| **mlx-serve** `ddalcu/mlx-serve` `0bccd7fc` (plugin `inkling2`, Zig + MLX) | Apple9+ | — | DFlash2 en arbre sur GPU | — | règles d'ingénierie détaillées (`src/plugins/inkling2/AGENTS.md`) |

Lecture : **sur une puce de base (M5 / M5 Air / M4), personne ne fait mieux que ×1,3–1,5 avec DFlash2 sur du code
quand l'AR est déjà rapide** ; les gros facteurs publiés viennent d'un AR lent (Tessera M4) ou de puces à grande
bande passante (M5 Pro/Max, M3 Ultra) où une ligne vérifiée coûte peu par rapport au pas. Sur la prose et le chat,
mlx-vlm (M5 Max) et llama.cpp (M5 Air) **perdent** sans arrêt automatique. Notre ×1,33 est donc dans la norme ; le
levier principal reste le coût par ligne (≈ 10,1 ms contre un plancher en octets estimé à ≈ 5–6 ms).

En AR, le point de comparaison le plus utile est le **M5 Air** : 3,0 Go/token lus à ≈ 110 Go/s effectifs (plafond
annoncé ≈ 37 tok/s), 33,7 tok/s mesurés. Nous lisons ≈ 3,1–3,3 Go/token (estimation : denses 8 bits ≈ 1,3, experts
≈ 1,28, tête 8 bits 0,46) en ≈ 36 ms, soit ≈ 88 Go/s effectifs : **≈ 15–20 % de marge en AR sur le même silicium**
(estimation, non mesurée), surtout dans la « colle » entre produits (voir § 4).

## 3. Moteurs CUDA / HIP et deltas des projets déjà lus

Lecture par un sous-agent (clones superficiels, rien exécuté) ; points touchant notre code revérifiés à la main.

- **flint-5080** `xzzqqq/flint-5080` `53b9d723` (RTX 5080) : 404–431 tok/s = un flux, glouton, vérification T = 8
  fixe sur des prompts d'agent SWE-bench très recopiés (5,04 tokens/round, 36 % des rounds acceptent les 7). AR 144,5
  tok/s ; **un round de 8 lignes = 1,8 × un pas AR**, pour un plancher en octets de 2,0 × (1 417 experts distincts
  sur 48 visites contre 384). Experts EXL3 sur tensor cores en « FP16 compensé » : **avec perte** (KL 1e-3). Round
  suivant lancé d'avance, sauté si EOS. **Nous : T = 8 ≈ 3 × un pas** (37 + 7 × 10,1 ms) → l'écart est l'efficacité
  des lignes, pas la bande passante.
- **FlashRT** `flashrt-project/FlashRT` `33be2af6` (M4 Pro et RTX) : AR 35,3 tok/s en une dispatch résidente
  (barrières device, ≥ 20 cœurs exigés) ; vérification « exacte » 8 lignes 83–88 ms (notre situation), « fast » en
  demi-précision avec perte ; DFlash2 97 tok/s, **108 avec recopie** (fenêtres de 12–16 lignes, drafter sauté sur un
  long match) ; drafter 6,0 ms dont tête 2,2. Côté RTX : lignes de vérification identiques au bit aux pas AR, un seul
  noyau w13 + w2 sur les experts distincts (w2 déclenché par compteurs).
- **Strata** `Niko1221/Strata` `03bb4f48` : DFlash2 glouton seulement ; **criblage exact de la tête cible** (index
  INT8 + bornes de Cauchy-Schwarz → top-128 exact, repli si la garde échoue ; 460 au lieu de 883 Mo) ; chaîne
  prolongée par la recherche dans le prompt au-delà de 7 ; « tail-skip » des experts 6–8 avec perte (KL 1e-2).
- **gufo** `gufo-org/gufo` `f81a286a` / `Anothers/inkling2-gufo-strix-halo` `4ea16d87` (Strix Halo ≈ 256 Go/s) : AR
  52,3 ; DFlash2 93,7 glouton / 87,7 tiré (×1,7–1,8, chat court) ; **une ligne vérifiée ≈ 26 % d'un pas (nous 28 %)**.
  Tirage couplé (Gumbel) : acceptation 0,772 contre max-couplage 0,778 → la règle min(1, p/q) n'apporte rien de plus.
  **Tête du drafter par présélection** (copie 2/4 bits → top-64, recalcul exact du top-16 en 8 bits : 2,6 → 1,1 ms),
  sans effet sur la sortie. Arbres jugés non rentables sur MoE (≈ 70 % d'experts nouveaux par ligne sœur) ; drafter
  Q4 dégradé (cosinus 0,577) — cohérent avec notre S2.
- **TheInfamousJrod/inkling2-dflash2-vllm** `95aed03f` : le « +23–54 % » est contre DSpark ; quatre bugs vLLM
  donnaient 0 % d'acceptation (taps, `embed_norm`, softcap du sélecteur, vocabulaire des candidats). **Notre
  implémentation les traite déjà** (en-tête de `native/src/inkling2_dflash2.rs` : features DSpark, `embed_norm(embed)`,
  vrai vocabulaire, softcap après la correction ; oracle P0 contre SGLang).
- **TensorFold** (recette `23771656`, patches) : **Block Verification** (Sun et al. 2024) exacte, +5–6 % en C1
  échantillonné ; tête du drafter sur 64 K tokens chauds +1–2 % ; tête cible BF16 recodée exactement sur 12 bits.
- **Deltas** : Splash `2afc7337 → 150a5c52` (1.7.4 : matrices M5 pour les denses ≥ 3 lignes, tuiles de 16 experts,
  888 dispatches au lieu de 1 053 — ordre des sommes changé, avec perte ; exact : tenseurs F32 dont toutes les valeurs
  sont BF16 chargés en BF16, −3,2 % de GPU par pas) ; Maya `1016876a → 4c85ea5b` (rien sur DFlash2) ; MTPLX : tête de
  draft quantifiée optionnelle (déjà chez nous). ninfer, quench6k, tqLLM CUDA : rien de transférable.
- Correction d'une affirmation du sous-agent : le préréglage Desktop d'Inkling est **T = 1, top-k 0**
  (`SamplingPresets.swift`), pas top-k 80 (valeur d'un test MCP) ; la règle du rapport sur GPU s'applique donc bien
  dans l'app.

## 4. Leviers pour nous, classés (aucun lancé ; chacun à préenregistrer ; gains estimés, non mesurés)

Sans perte d'abord. « Ne pas refaire » : budgets de command buffers (P9-C0), arbres (RESEARCH-…-SPLASH-DFLASH2),
drafter 4 bits (S2), règle du rapport (S3, active).

| # | Levier | Sources | Exactitude | Estimation chez nous |
|---|---|---|---|---|
| V1 | **Coût d'une ligne vérifiée** : un noyau d'experts sur la liste des experts distincts avec file de travail (gate/up puis down enchaînés par compteurs, sans frontière de noyau), K/V global lu une fois pour toutes les lignes (mlx-serve `relsplit` : cache lu en place, clés du bloc en 2ᵉ source) | flint, FlashRT, mlx-serve, gufo | identique au bit (même ordre par sortie, à prouver comme L3-3) | 10,1 → 6–7 ms/ligne visé (plancher ≈ 3–5) ; table de coûts ≈ [1 ; 1,4 ; … ; 2,6] au lieu de 3,48 à 8 lignes → **+15 à +25 % sur le code**, peu sur la prose. Plus gros levier DFlash2. |
| V2 | **Chaîne prolongée par la recherche dans le prompt au-delà de 7** (12–16 lignes) et drafter sauté sur un long match | FlashRT (+11 %), Strata | exact (politique) | notre `inkling2_lookup` plafonne à 7 (`MAX_WIDTH`) ; gain surtout en mode Agent / réécritures ; à faire après V1 (une ligne coûte encore 0,28 pas) |
| V3 | **Tête du drafter par présélection** (copie 4 bits → top-64 → top-16 exact en 8 bits) ou vocabulaire de draft en préfixe d'ids (Tessera `draft_vocab.rs` : largeur = p90 des ids du prompt, élargie sur dépassement) | gufo, Tessera, TensorFold, tqLLM | n'affecte que les propositions | −1 à −1,5 ms par bloc (≈ +1–3 %) ; couverture du FR à vérifier |
| V4 | **Contexte du drafter en anneau écrit en place** | mlx-serve | identique au bit | confirmé dans notre code : `add_context` concatène puis retranche la fenêtre de 2 048 sur 5 couches à chaque round (≈ 42 Mo recopiés) ; −0,3 à −0,6 ms par round |
| V5 | **Largeur selon la confiance du drafter** (acceptation par position × classe de log-prob, `SpecLen::cond`) | Tessera, gufo, FlashRT, Maya | exact si seule la confiance du drafter décide | +1 à +5 % ; = notre R5, jamais lancé |
| V6 | **Block Verification** à T > 0 | TensorFold | exact (loi préservée) | +5–6 % chez eux ; demande la loi des 16 candidats du sélecteur |
| V7 | **AR : écart au même silicium** — llama.cpp patché sur M5 Air lit 3,0 Go/token à ≈ 110 Go/s effectifs (33,7 tok/s) ; nous ≈ 3,1–3,3 Go en ≈ 36 ms (≈ 88 Go/s). Pistes citées : contrôleurs de boucle fusionnés (96 applications → 2 noyaux), convolution courte qui avance son état en place, émission groupée des noyaux indépendants (+5 % M3 Ultra) | vasanthsreeram, mlx-serve (gate de sortie dans `oproj`) | identique au bit | jusqu'à ≈ −5 ms/token (≈ +15 %) si notre colle est au niveau de la leur ; **d'abord une anatomie à jour** (P7 date d'un pas à 52 ms) pour voir ce que P14/P17 ont déjà pris |
| V8 | Tenseurs F32 exactement BF16 (routeurs, portes) chargés en BF16 | Splash | identique au bit | −1 à −3 % de GPU par pas ; vérification du pack d'abord |

Avec perte (décision utilisateur requise, non recommandés par défaut) : denses 4 bits (tqLLM, +7 % à M5 Pro), tête Q4
(Tessera), experts FP16 compensés sur unités matricielles (flint), vérification en demi-précision (FlashRT « fast »),
tail-skip des experts (Strata), activations int8 au prefill sur M5 (llama.cpp patché, +11 à +36 % de prefill).

Constats qui bornent les attentes : sur puce de base, la spéculation **perd sur la prose** chez mlx-vlm et llama.cpp
sans arrêt automatique ; aucun projet n'obtient plus de ×1,5 sur M5 de base avec un AR déjà rapide.

## 5. Révision 2026-12-03 — estimation de V1 corrigée

L'estimation de V1 (« 10,1 → 6–7 ms par ligne, +15 à +25 % ») est **trop optimiste** sous la contrainte « identique au
bit » : nos mesures (C0, P4-1, L3-1) montrent que le coût d'une route vient surtout de son propre calcul (FMA
scalaires, chargements, réductions) et non de la lecture des poids. Modèle L3-1 : coût ≈ 0,60 × experts distincts +
0,40 × routes → plancher exact ≈ 6 ms par ligne contre ≈ 7–8,5 : **reste ≈ 1–2 ms par ligne plus le coût des
lancements (≈ +3 à +8 % sur le code, estimation)**. Les gains de flint / FlashRT / tqLLM viennent de produits
d'experts sur unités matricielles, utilisés **aussi en AR** pour que la vérification reste identique au pas AR :
changement numérique de l'AR actuel, à décider et à mesurer (KL). Détail dans `opti.md`
(RESEARCH-2026-12-03-INK2M-GITHUB-ALL, révision).
