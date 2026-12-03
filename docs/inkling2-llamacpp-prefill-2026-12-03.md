# Inkling 2 Mini — comment llama.cpp a accéléré le prefill (recherche, 2026-12-03)

Entrée opti.md : RESEARCH-2026-12-03-INK2M-LLAMACPP-PREFILL. Lecture seule : aucune compilation, aucune
mesure, aucun processus GPU lancé.

## Sources lues

- Fork `vasanthsreeram/inkling-apple-silicon` @ `c9c386b8` (patch du backend Metal de llama.cpp `0a9105de`) :
  `README.md`, `results/2026-11-23-int8-prefill.md`, `env.sh`, `results/summary.json` et le patch
  `patches/inkling-apple-silicon.patch` (182 Ko). Lu en détail : kernels `MOE64` (tuiles de 64 tokens),
  dispatch hôte `ggml_metal_inkling_moe64_kt`, `kernel_inkling_route_map` ; `CONV_FUSE` seulement par sa
  condition d'activation et le compte rendu de leurs résultats.
  Copie locale : `/private/tmp/claude-501/s/731123730100/scratchpad/inkling-as/` (scratchpad, non durable).
- llama.cpp amont : PR Metal fusionnées récentes (#33272 détection des Neural Accelerators, #32542 CONV_2D
  en tensor API M5, #32947 commit du graphe par morceaux, #32677 src1 BF16/F32 pour MUL_MAT_ID, #33430,
  #33034, #30924, #32825, #30982) et PR Inkling ouvertes (#32695, #33198, #32808, #33500, #32268).
  Aucune ne porte le prefill MoE d'Inkling de bout en bout : tout ce qui suit vient du fork.
- Notre côté : `opti.md` RESEARCH-2026-11-25-INK2M-PREFILL, SPEED-2026-11-25-INK2M-PREFILL-G (anatomie E2),
  série Q27P-01..12 (kernel TensorOps du prefill dense), `native/src/moe.rs` et
  `native/shaders/_expert_qmm_shared_tensor_kernel.metal`.

## Leurs chiffres (M5 Air 32 Go, sans ventilateur, `llama-bench`, poids tout en 4 bits)

| Version | Prefill 1 024 | Prefill 2 048 | Décodage |
|---|---:|---:|---:|
| LM Studio Q4_K_M (référence) | ~105 | — | ~21,6 |
| Patch, version précédente | 334 | 296 | 27,4 |
| Patch, kernels de prefill | 460 (meilleur ~500) | 433 | 28,6 |
| + int8, échelles 64, encodage scindé (secteur) | — | 667 | 32,7 |

- Le +36 % de la dernière ligne est mesuré en alternance sur secteur (`-p 2048 -ub 1024`, 3 tours) :
  492 → 667 tok/s. Sa qualité : 97,3 % d'accord top-1, +1,4 % de perplexité (coût attribué au fichier `tie64`).
- Leur Air chute à 240–320 tok/s de prefill en charge prolongée (throttling).
- Où va leur prefill maintenant (`INKLING_OP_PROFILE=2`) : produits d'experts ~46 %, denses ~20 %, attention ~7 %.

Les nôtres (M5 10 cœurs GPU, 24 Gio, EXL3 3,33 bpw, sur batterie) : **316 tok/s à 1 024 tokens au harnais**
(G8, E2), ≈ 270–290 tok/s à 1 135 tokens via `mlxl3-rs run`. Leur « version précédente » (334) est donc au
niveau de la nôtre ; tout l'écart vient de leurs deux dernières étapes. **Ce n'est pas une comparaison à
iso-conditions** : format (Q4 contre trellis 3,33 bpw), outil (`llama-bench` contre harnais/CLI),
alimentation et machine diffèrent.

## Ce qu'ils ont fait, par ordre d'effet

1. **Tuiles d'experts de 64 tokens sur l'unité matricielle M5** (`INKLING_MOE64=32`) :
   `mpp::tensor_ops::matmul2d(64, 64, KT)` en `execution_simdgroups<4>`, tuiles A/B en mémoire de groupe
   à double tampon. Les descripteurs de tuiles (expert, première ligne, nombre de lignes) sont construits
   sur GPU par `kernel_inkling_route_map` à partir des routes, en entrées compactes.
2. **Spécialisation des simdgroups** (`INKLING_MOE64_WS=1`) : 8 simdgroups par groupe ; 4 décodent les poids
   Q4 de la tuile suivante pendant que 4 font le matmul de la tuile courante (producteur / consommateur).
   Le décodage est donc recouvert par le calcul au lieu de s'y ajouter.
3. **Taille de tuile adaptative** (`ADAPT`) : les experts à ≤ 32 tokens prennent le kernel de 32 tokens (+3,5 %).
4. **Ubatch de 1 024 pour tout le modèle** (`-ub 1024`) : les projections denses et l'attention travaillent
   aussi sur 1 024 lignes, pas seulement les experts. `-ub 2048` n'apporte rien de plus.
5. **Activations int8** (`W4A8`, `W4A8_G64`, `W4A8_T64`) : produits int8 × int4 sur les Neural Accelerators,
   échelles tous les 64 poids (fichier réécrit par `tie64.py`). +11 % (échelle par 32) à +26 % (tuiles de 64).
   **Avec perte.**
6. **Convolution courte fusionnée** (`CONV_FUSE`) : le kernel lit l'historique directement et écrit l'état ;
   supprime un CONCAT qui valait ~4 % du prefill. Identique au bit chez eux.
7. Rejetés chez eux : `W4A8_PIPE` (poids à double tampon : −17 %, moins d'occupation) et `-ub 2048`.

## Comparaison avec notre prefill

Anatomie mesurée (E2, 1 024 tokens, G8, 3,24 s) : **experts ≈ 1,8 s (56 %)**, attention ≈ 0,4 s,
**tout le reste ≈ 0,95 s** (denses affines 8 bits, convolutions, attention en profondeur, portes, attentes
de la vague), routeur ≈ 0. Poste dense non isolé (l'ablation `dense` ne touchait que les projections FP16).

Rapporté à leur 460 tok/s (2,23 s pour 1 024 tokens, avec leurs parts 46/20/7 %, estimation grossière) :
experts ≈ 1,0 s contre 1,8 s chez nous ; denses ≈ 0,45 s contre une partie de nos 0,95 s ; attention
≈ 0,16 s contre 0,4 s.

| | llama.cpp (fork) | MLXL3 |
|---|---|---|
| Lignes par appel d'experts | 1 024 (ubatch) | 1 024 (G8 × 128) — **même chose** |
| Tuile d'experts | 64 tokens × 64 colonnes, 8 simdgroups, A/B en mémoire de groupe | 64 lignes (2 × 32, poids décodés une fois) × **32 colonnes**, **1 simdgroup**, pas de mémoire de groupe |
| Décodage des poids | Q4 (une multiplication-addition), **recouvert** par le matmul (WS) | trellis MCG 3,33 bpw (bien plus cher), **en série** avec le matmul dans le même simdgroup |
| Petits experts | kernel de 32 tokens | second sous-bloc de 32 sauté si ≤ 32 lignes — **déjà équivalent** |
| Denses / attention | 1 024 lignes | **morceaux de 128** (seuls les experts sont regroupés) |
| Attentes GPU | graphe commité par morceaux, 2 encodeurs | vague : G + 1 attentes par visite, 48 visites |
| Convolution du prefill | fusionnée (`CONV_FUSE`) | `concatenate(state, x)` puis convolution |
| Activations | FP16 ou int8 (`W4A8`) | FP16 |

Point important : nos poids sont plus petits (3,33 contre ~4,5 bpw) mais **bien plus chers à décoder**.
Q27P-12 chiffre le décodage intercalé à 12–16 % du kernel dense à 256 lignes ; dans le kernel d'experts,
un poids décodé ne sert qu'à 64 lignes (4 × moins de calcul par décodage), donc sa part y est
probablement bien plus grande — **non mesuré**.

Autre point : avec 32 colonnes par groupe et un seul simdgroup, la tuile d'activations (64 × 2 304 FP16,
≈ 295 Ko) est relue pour chaque bloc de 32 colonnes de sortie (72 fois pour gate+up par expert et par
visite). Modèle à la main : ~20 Go de poids lus par prefill de 1 024 tokens, contre ~100+ Go de relectures
d'activations, servies en grande partie par les caches. Leur tuile de 64 colonnes partagée par 8 simdgroups
divise ce trafic. **Hypothèse, non mesurée.**

## Leviers pour nous, classés

| # | Levier | Exact ? | Ce qu'on sait déjà | Gain attendu |
|---|---|---|---|---|
| L1 | **Banc diagnostic du kernel d'experts** aux formes réelles de G8 (routes capturées) : TFLOPS, ablation du décodage (comme Q27P-12), ablation du trafic d'activations | sans objet (diagnostic) | aucun banc aux formes d'experts du prefill | décide L2/L3 |
| L2 | **Kernel d'experts producteur / consommateur** : 4+ simdgroups décodent le trellis dans une tuile en mémoire de groupe pendant que d'autres font `matmul2d`, 64 × 64 (ou 64 × 128) | visé au bit (même ordre en K par sortie ; Q27P-03/07 : profondeur et opérande en mémoire de groupe identiques au bit) | Q27P-07/07b (dense) : tuile en mémoire de groupe **sans gain** ; mais là le décodage n'était que 12–16 %. Q27P-10 : portée multi-simdgroups refusée avec un opérande coopératif → tuile en mémoire de groupe obligatoire | jusqu'à ~−0,5/−0,8 s sur 1,8 s si le décodage domine (à confirmer par L1) |
| L3 | **Tuile de 64 colonnes partagée** (activations lues une fois pour 64 ou 128 colonnes) | visé au bit | Q27P-04 (dense, BN 64) sans gain — autres formes | inconnu, L1 le chiffre |
| L4 | **Denses regroupés sur la vague** : projections denses (ligne par ligne indépendantes) faites une fois sur les 1 024 lignes, attention et convolutions restant par morceau | à vérifier : `quantized_matmul` affine 8 bits à 128 contre 1 024 lignes ; Q36-MOE-GROUP E1 a montré que le **routeur** (matmul FP16 MLX) change d'arrondi dès 1 024 lignes | poste dense non chiffré (ablation E2 non informative) | une part des 0,95 s ; à chiffrer d'abord |
| L5 | **Moins d'attentes GPU** (piste S de 11-25 : `async_eval` dans la vague) | oui | ≈ 2–3 % à G8 (E2) | petit |
| L6 | **Queue jointe au dernier groupe** (piste T de 11-25) | oui | au CLI, la queue < 128 coûte un morceau entier (≈ 0,6–0,7 s) | grand sur les prompts réels (TTFT), nul au harnais |
| L7 | **Convolution du prefill fusionnée** (lecture directe de l'historique) | oui | 4 % chez eux | petit |
| L8 | Groupe de 16 morceaux (2 048 lignes par appel) | oui pour les experts | chez eux `-ub 2048` n'apporte rien | faible |
| ✗ | Activations int8 (`W4A8`) | **non** | nos poids décodés sont des valeurs FP16 de codebook, pas des entiers ; il faudrait quantifier activations *et* poids décodés → perte s'ajoutant aux 3,33 bpw | écarté sans décision contraire |
| ✗ | Ubatch 1 024 pour l'attention / tout le modèle | non (change les bits de l'attention et la frontière du cache de prompt) | déjà écarté le 11-25 | — |

## Recommandation

1. **L1 d'abord** (banc seul, aucune modification du chemin de production) : sans lui, on referait la série
   Q27P à l'aveugle. S'il montre que le décodage du trellis pèse ≥ 30 % du kernel d'experts → **L2**.
2. En parallèle, peu risqué et exact : **L6** (queue) pour le TTFT réel, puis **L5**.
3. **L4** seulement après un contrôle bit à bit de `quantized_matmul` à 128 contre 1 024 lignes.

## Limites

- Aucune mesure ici. Les parts des postes chez eux viennent de leur profil, notre anatomie vient de E2
  (2026-11-25, batterie, binaire de l'époque).
- Le patch a été lu par sections (MOE64, route map, dispatch) ; `CONV_FUSE` d'après leur compte rendu ; les kernels `W4A8` n'ont été
  parcourus que pour leur principe.
- Leurs résultats sont sur M5 Air (sans ventilateur, 32 Go), les nôtres sur M5 24 Gio : même puce de base,
  conditions thermiques différentes.

## Suite : L1 exécuté (2026-12-03, SPEED-2026-12-03-INK2M-L1)

Banc `inkling2::tests::prefill_expert_kernel_lab`, 48 appels d'experts de 1 024 lignes aux routes réelles,
secteur, preuves `build/inkling2-l1-20261203/lab-2.{json,log}`. Oracles passés (banc = `forward` au bit,
poids pré-décodés = production au bit).

| Poste (somme des 48 appels) | ms | part |
|---|---:|---:|
| Kernels gate + up + down | 1 147 | 72 % |
| Réduction (`finish_and_reduce`) | 268 | 17 % |
| Colle (concat, `glu_down_input`, zéros) | 120 | 7,5 % |
| Entrées routées + plan | 66 | 4 % |
| **Total** (≈ `forward` 1 599) | 1 601 | |

| Variante des kernels | ms | lecture |
|---|---:|---|
| production | 1 147 | 5,5 TFLOPS utiles |
| poids FP16 pré-décodés | 1 414 | 16 bits par poids coûtent plus que le décodage |
| sans décodage | 798 | décodage ≈ 30 % |
| activations toujours en cache | 1 021 | relectures ≈ 11 % → L3 écarté |
| décodage seul | 583 | |

Conclusion : L2 (recouvrement du décodage) plafonne à ≈ −350 ms ; une réduction fusionnée exacte vise une
part du même ordre (268 + 120 ms hors kernels). Remplissage des blocs : +26 % de lignes émises.
