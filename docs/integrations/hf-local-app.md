# Bouton Hugging Face « Use this model → Trellis »

État : **patch préparé, aucune PR ouverte.** Le patch [`hf-local-app.patch`](hf-local-app.patch)
s'applique à [huggingface/huggingface.js](https://github.com/huggingface/huggingface.js) au commit
`30df546341d8d050506f932402d19d3d26319b05` (2 décembre 2026). Ne pas ouvrir la PR amont sans
l'accord du mainteneur de Trellis.

## Ce que le patch ajoute

Deux entrées dans `packages/tasks/src/local-apps.ts`, sur le modèle de `llama-app` (deeplink) et
`llama.cpp` (snippet) : le type `LocalApp` n'accepte qu'un deeplink **ou** un snippet par entrée.

| Clé | Libellé | Type | Affichage |
| --- | --- | --- | --- |
| `trellis` | Trellis | deeplink `trellis://models/download?repo=<owner>/<name>` | modèles EXL3 |
| `mlxl3-cli` | MLXL3 CLI | snippet `brew install` + `mlxl3 hub details` + `mlxl3 hub download`, macOS seulement | modèles EXL3 |

Un modèle est EXL3 (`isExl3Model`) s'il porte le tag `exl3`, ou `library_name: exllamav3`, ou
`config.quantization_config.quant_method == "exl3"`. `docsUrl` : https://github.com/0xZKnw/trellis.

Tests ajoutés dans `local-apps.spec.ts` : affichage pour chacun des trois signaux, absence pour
GGUF, MLX, GPTQ et EXL2, URL exacte du deeplink, contenu du snippet.

## Ce que le Hub expose (vérifié le 3 décembre 2026)

Échantillon : les 200 modèles les plus téléchargés du filtre `exl3`
(`/api/models?filter=exl3&expand[]=tags,library_name,config,pipeline_tag`).

- tag `exl3` : 200/200 (c'est le filtre) ;
- `quantization_config.quant_method` : `exl3` 122, absent 68, autres valeurs 10 ;
- `library_name` : absent 63, `exllamav3` 62, `transformers` 26, `trellis` 18, `gguf` 8 ;
- `pipeline_tag` : `text-generation` 92, `image-text-to-text` 65, absent 43.

Le dépôt de référence `turboderp/Qwen3.8-27B-exl3` (variantes sur branches `*bpw`) n'a ni
`library_name` ni `quant_method` sur `main` : seul le tag `exl3` le repère. Le filtre `library=exl3`
ne fonctionne pas. Le bouton n'est donc pas limité par `pipeline_tag`.

Le bouton peut apparaître sur un dépôt tagué `exl3` sans checkpoint EXL3 complet (8 dépôts GGUF
de l'échantillon) ou sur une architecture que Trellis ne prend pas en charge : l'app refuse alors
proprement le lien (« n'est pas un modèle EXL3 » / « architecture pas encore prise en charge »)
sans rien télécharger.

## Contrat du lien côté Trellis

`trellis://models/download?repo=<owner>/<name>[&revision=<sha|branche>]`

- Mac : `HubDeepLink.swift` (Info.plist `CFBundleURLTypes`) ; Windows : `core/src/deeplink.rs`
  et `tauri-plugin-deep-link` (le schéma est enregistré par l'installateur NSIS).
- Validation stricte : action unique `models/download`, pas d'utilisateur, port, fragment ni
  chemin en plus, seuls `repo` et `revision` (une fois chacun) ; `repo` suit les règles de
  `huggingface_hub.validate_repo_id` (deux parties de 1 à 96 caractères `A–Z a–z 0–9 - _ .`, sans
  `--` ni `..`, sans `-`/`.` au début ou à la fin) ; `revision` est un commit de 40 hexadécimaux ou
  un nom de branche sans `/`.
- Le lien ouvre la page du dépôt dans Modèles et affiche un avertissement ; **rien n'est
  téléchargé avant le clic sur Télécharger**.
- Le Hub n'envoie pas de révision ; sur Mac, l'app choisit `main`, puis une branche `*bpw` si `main` n'a
  aucune variante (comportement existant de `mlxl3 hub details`).

## Vérification locale du patch

Dans un clone de huggingface.js au commit ci-dessus :

```sh
git apply /chemin/vers/trellis/docs/integrations/hf-local-app.patch
pnpm install --frozen-lockfile --ignore-scripts
cd packages/tasks
pnpm exec vitest run src/local-apps.spec.ts
pnpm exec tsc --noEmit -p .
pnpm exec oxfmt --check src/local-apps.ts src/local-apps.spec.ts
pnpm exec eslint --quiet src/local-apps.ts src/local-apps.spec.ts
```

Résultat le 3 décembre 2026 : `local-apps.spec.ts` 27/27 (dont 4 tests MLXL3), suite
`packages/tasks` complète 76/76, `tsc`, `oxfmt` et `eslint` sans erreur. Une mutation (afficher
aussi les EXL2) est détectée par les tests.

## Avant d'ouvrir la PR amont

1. Publier une version Desktop Mac contenant le gestionnaire `trellis://` (et Windows si l'entrée
   doit fonctionner sous Windows) : le Hub ne doit pas proposer un lien que l'app installée ignore.
2. Rebaser le patch sur la branche principale de huggingface.js et relancer les contrôles.
3. Texte de PR proposé (en anglais) :

   > **Add Trellis as a local app for EXL3 models.** Trellis runs EXL3 (ExLlamaV3) checkpoints on
   > Apple silicon with MLX and Metal, and on Windows through ExLlamaV3. The `trellis` entry opens
   > the repository in Trellis Desktop (`trellis://models/download?repo=…`), where the user picks a
   > variant and confirms the download; `mlxl3-cli` shows the `mlxl3 hub` commands. Both are shown
   > for models tagged `exl3`, with `library_name: exllamav3`, or with
   > `quantization_config.quant_method: "exl3"`.
