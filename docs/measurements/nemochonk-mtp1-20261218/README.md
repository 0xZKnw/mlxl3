# NemoChonk MTP1 : essai 46 sur M5

Cette archive conserve le prototype de l’[essai 46](../../performance/general/nemochonk-mcg-20261217.md#essai-46--sélection-cpu-rotations-fusionnées-et-échelles-résidentes). Le moteur de référence précède la fusion de la PR #323. Les débits de cet essai ne qualifient pas le moteur après fusion.

Pour retrouver les sources, depuis la racine du dépôt, utiliser une copie de travail séparée :

```sh
archive="$PWD/docs/measurements/nemochonk-mtp1-20261218"
git worktree add --detach ../nano-46 8de53c74bb1c9d3af916b689f9d8e950ccc538f0
cd ../nano-46
git apply "$archive/composition.patch"
shasum -a 256 -c "$archive/engine.sha256"
```

Le patch inclut le plafond de 128 Mio par couche et les compteurs d’essai. Sur la base des [commandes MTP1](../../modeles/nemochonk.md#tête-mtp-de-shelf-expérimental-moteur-local), les deux configurations fixent `MLXL3_NEMO_MTP_TILES=1` et `NEMO41_TILES='[4,4,4]'`. Pour `arm=0`, les variables `NEMO39_SELECT`, `NEMO43_MID` et `NEMO44_KEEP` valent toutes `0`. Pour `arm=1`, elles valent toutes `1`. Les poids et la tête Shelf sont externes.

`unit-01.jsonl` décrit les contrôles numériques, `paths-01.jsonl` les parcours CLI et bridge, `bench-01.jsonl` les 42 passages sur secteur. Pour chaque tâche et configuration, prendre la médiane de `stats.decode_tok_s` des six lignes `status=sample` et `warmup=false`. Les résultats incluent les passages lents. Le numéro local de batterie a été retiré des traces et les lignes de contexte vides du patch ont été normalisées. Les empreintes du journal `opti.md` désignent les originaux locaux.
