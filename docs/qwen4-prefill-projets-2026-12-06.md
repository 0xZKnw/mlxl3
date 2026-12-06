# Prefill de Qwen4-35B-A3B : ce que font les autres moteurs (2026-12-06)

Entrée du journal : `RESEARCH-2026-12-06-QWEN4-PREFILL-PROJECTS` (`opti.md`).
Lecture seule : aucun code, aucune compilation, aucun GPU, aucun poids téléchargé.
Tous les chiffres amont sont ceux des auteurs, **non reproduits**, sur d'autres
machines et d'autres formats de poids. Aucun gain MLXL3 n'est mesuré ici.

## Point de départ (nos mesures, STATUS-2026-12-06-QWEN4-MIA)

Mia 2.0bpw `mcg`, M5 10 cœurs GPU, 24 Go, code local `claude/qwen4-diag` :
prefill 606–621 tok/s à 2,2 k, 598–602 à 8,3 k, 555–562 à 16,5 k.
Par chunk de 512 : MoE ≈ 44 %, HC ≈ 20 %, GDN ≈ 19 %, QSA 8 % (27 % à 16 k).
Plafond FLOP estimé ≈ 1 450 tok/s.

## Sources lues (épinglées)

| Projet | Révision | Matériel / format | Prefill annoncé |
|---|---|---|---|
| `incoai/splash` | `26e237fd` (+ recettes `Anionex/qwen4-mac-recipes` `c6feddf4`, base Splash `150a5c52`) | Metal, M5 Pro 16 cœurs, NVFP4 / GGUF Q4 | Qwen4 2 200–2 500 tok/s à 4–16 k ; 3.6 : 3 662 tok/s sur un chunk de 2 048 (20 cœurs) |
| `Luke458/qwen4-35b-exl3-rdna4` | `f6736389` | vLLM + **EXL3** `mul1`, RX 9070 XT | 1 330–1 530 tok/s |
| `harsha-gouru/qwen4-vk` | `5300c0d8` | Vulkan, R9700, NVFP4 | 203 → 1 441 tok/s |
| `Megla123/Scream-P100` | `20e8f0b3` | CUDA, 2 × P100, GGUF Q4–Q6 | ≈ 1 680 tok/s à 36 k |
| `fxsjy/AirMind` | `34a0c9d6` | Zig + Metal, 16 Go, IQ2 | 230–324 tok/s |
| `doteyeso-ops/qwen4-p100` | `3b26dd6d` | llama.cpp, 1 × P100 | 493 tok/s à 2 k, 62 à 24 k |
| `alfredr/cherenkov`, `gpillon/ignis` | `6a267192`, `4cae9d13` | README seulement | — |

Repère par cœur GPU (ordre de grandeur, formats différents) : Splash ≈ 140–155
tok/s par cœur sur Qwen4, nous ≈ 60. Le plafond de ≈ 1 450 tok/s estimé pour le
M5 de base est donc cohérent avec ce qu'un moteur Metal atteint réellement ; la
part due au format (4 bits à décodage quasi gratuit contre trellis) n'est pas
séparable par lecture.

## Mécanismes relevés

### A. Noyau d'experts du prefill (notre poste nº 1, 44 %)

- **Splash** (`mixed-prefill/MoE.cpp`, `KernelSelection.cpp`) : routes triées par
  expert sur GPU, lignes rassemblées en tuiles ; chaque tuile lance un produit
  de **8, 16, 32 ou 64 lignes selon ses lignes vivantes** (« a row's bits are the
  same on every tile ») ; grille indirecte : seules les tuiles vivantes sont
  lancées ; tuiles de 64 lignes dès 2 048 lignes pour 8 experts sur 256 ; gate et
  up dans une même passe ; plusieurs simdgroups par groupe de threads.
- **Fork llama.cpp d'Inkling** (déjà lu, RESEARCH-2026-12-03-INK2M-LLAMACPP-PREFILL) :
  4 simdgroups décodent pendant que 4 multiplient.
- **ExLlamaV3 / plugin vLLM** : au-delà de ≈ 192 lignes, experts groupés,
  **reconstruits en FP16 puis GEMM par lots**.
- **Scream** : tuiles de 64/128 lignes au prompt, tuiles de 8 et 4 au décodage,
  mêmes bits.

Chez nous (`_expert_qmm_shared_tensor_kernel.metal`) : un simdgroup, segment de
64 lignes × 32 colonnes, deux accumulateurs BM32 toujours pleins, décodage en
série avec le produit. Le banc SPEED-2026-12-03-INK2M-L1 (Inkling, mêmes noyaux)
avait mesuré : décodage ≈ 30 % du temps des noyaux, + 26 % de lignes de
remplissage, plafond matriciel 9,3 TFLOPS contre 5,5 utiles.

Lecture :
- Reconstruction FP16 en mémoire : **à écarter sur M5** — L1 a mesuré le format
  pré-décodé 16 bits **+ 23 % plus lent** que le trellis (bande passante), et
  256 experts × 3,1 M poids = 1,6 Go écrits puis relus par couche.
- **P1 — produits dimensionnés aux lignes vivantes** (8/16/32 au lieu de 32
  rembourré) : jamais essayé chez nous. Borne : ≈ 20–26 % des produits émis.
- **P2 — producteur/consommateur** (= L2 du 3 décembre, proposé, jamais lancé) :
  plafond L1 ≈ − 22 % des experts.

### B. Largeur des opérations ligne par ligne (HC ≈ 20 %, projections GDN/QSA)

Splash préremplit par chunks de 2 048 pour tout le modèle, le fork llama.cpp et
vLLM par 1 024, ignis par 2 048. Chez nous seuls le MoE (groupe 4) et l'expert
partagé voient 2 048 lignes ; les 160 projections HC, les projections GDN et QSA
restent à 512. Les HC sont dominées par leurs coûts fixes (≈ 2,4–2,7 TFLOPS pour
un produit de 2,15 GFLOP).
- **P3 — projections ligne par ligne sur le groupe** (HC d'abord) : = L4 du
  3 décembre appliqué à Qwen4, jamais lancé. Indice d'invariance : l'expert
  partagé passe déjà sur 2 048 lignes au bit près.

### C. Attention QSA en profondeur (27 % à 16 k)

Tous les moteurs lus font une attention **creuse par rassemblement** au prefill
(Splash `sparse_attention.metal`, qwen4-vk, cherenkov, NInfer). Le moteur qui ne
le fait pas s'effondre avec la profondeur (llama.cpp P100 : 423 → 62 tok/s entre
5,7 k et 24 k). Chez nous : SDPA masquée sur toutes les clés.
- **P4 — SDPA sur les blocs sélectionnés** : mathématiquement le même calcul,
  mais **pas identique au bit** au chemin masqué (ordre des sommes). Hors règle
  « sans perte » : décision utilisateur. Déjà noté le 4 décembre ; l'apport de
  cette lecture est que c'est la forme standard partout ailleurs.

### D. Ne pas refaire le prefill (TTFT réel)

- **qwen4-vk** : anneau de 12 points de reprise en RAM (≈ 63 Mio chacun),
  tour 2 à 3,7 k tokens 2,92 s → 0,33 s.
- **AirMind** : cache de préfixe **sur disque** (KV + états GDN) : 1 300 tokens
  de système + outils restaurés en 15–55 ms au lancement.
- **Splash** : cache SSD des pages KV et des états ; TTFT en cache 123 ms à 32 k.
- **ignis** : préchauffage `generate: false`.

Chez nous (`native/src/main.rs`, `origin/main` `8651392c3`) : un seul
`Option<PromptCache>` portant un identifiant de conversation, rien sur disque.
Changer de conversation dans l'app, ou relancer le moteur, refait tout le
prefill (≈ 14 s pour 8 k tokens à 600 tok/s).
- **P5 — plusieurs points de reprise** (anneau par conversation en RAM).
- **P6 — préfixe système + outils persistant sur disque**, clé = modèle +
  version moteur + empreinte des tokens. Identique au bit par construction
  (mêmes octets restaurés), à prouver par oracle contre prefill à froid.

### E. Avec perte, non recommandés

Activations int8 au prefill (Splash : 15–21 % sur le MoE à 2 048 lignes ; fork
llama.cpp : + 36 %, 97,3 % top-1), part du FFN dense sur le Neural Engine en int8
(Splash, modèles denses seulement), sommes f16 (Scream). Hors contrat.

## Classement proposé (aucun essai lancé)

| # | Piste | Contrat | Enjeu estimé (non mesuré) | Premier essai discriminant |
|---|---|---|---|---|
| P6 + P5 | Cache disque du préfixe système/outils, anneau par conversation | identique au bit | TTFT du 1er message et des retours de conversation : secondes → ≈ 0,1–0,5 s | oracle reprise disque = prefill à froid (états, logits, 4 pas) |
| P4 | QSA creuse au prefill | **non identique au bit** | ≈ + 20–30 % à ≥ 16 k, croît avec la profondeur | KL / top-1 contre le chemin masqué, puis vitesse à 16 k et 32 k |
| P1 | Produits aux lignes vivantes | identique au bit visé | ≈ + 4–6 % | composant : BM 8/16 = BM 32 octet pour octet sur routes réelles |
| P2 | Producteur/consommateur | identique au bit visé | ≈ + 8–10 %, travail lourd | banc L1 rejoué sur Qwen4 `mcg` K2 (part du décodage ≥ 30 % ?) |
| P3 | HC et projections sur le groupe | identique au bit visé | quelques % | `forward` HC 4 × 512 = 1 × 2 048 octet pour octet, puis temps |

Limites : Splash, qwen4-vk et Scream lus par leurs commentaires et leur code
hôte, pas exécutés ; aucun de leurs chiffres n'est transposable tel quel à un M5
de base avec des poids trellis ; les enjeux ci-dessus sont des bornes tirées de
nos anciens profils (dont L1, fait sur Inkling), pas des mesures sur Qwen4.
