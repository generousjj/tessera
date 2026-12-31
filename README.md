# Tessera

**Egyptian and other carved blocks:** see [stone/](stone/README.md) for the general matcher, which takes 3D scans or photos.

The rest of this page covers the original Pompeii work.

Search for possible joins between Pompeii fresco fragments in the [RePAIR dataset](https://zenodo.org/records/15800029). This experimental 2D tool uses outlines and color. It cannot verify a physical join or process 3D meshes.

## Review candidates

The gallery at https://generousjj.github.io/tessera/ loads the photos directly from Zenodo and keeps them in the browser. To review results from a new Actions run instead:

1. Download 2D_OPEN_DISCOVERY.zip from Zenodo and keep it zipped. Follow the dataset terms.
2. Open [Actions](https://github.com/generousjj/tessera/actions), choose a successful run, download its 2D_OPEN_DISCOVERY artifact and extract the artifact.
3. Open Tessera.html in Safari or Chrome (iPhone needs iOS 16.4 or later) and select the original Zenodo ZIP. Drag fragment B to adjust a proposed join. Export your decisions before closing.

The first local search used 62 PNGs. The first three pairs for inspection were RPf_00933 with RPf_00834, RPf_00763 with RPf_00909, and RPf_00939 with RPf_00933. These are unverified hypotheses. Look for continuing painted details across the seam and check for overlap and competing placements.

## Learned matcher

`learned/` trains on the 121 solved reconstructions instead of scoring edge contact. In those reconstructions half of the true neighbors sit about 12 px or more apart, and 61% never have the 70 px of close contact that `refine.py` requires.

The model compares a strip of paint and the outline on each side of a seam, with gaps up to 45 px. Conservators' pencil ticks are erased first, because they mark joins that were already solved. Edges that match everything, such as blank plaster, are discounted. A second model ranks placements.

Results use whole reconstructions held out of training, with about 190 fragments mixed together. The final row was tuned on three of the five folds. The other two gave similar results.

| Method | True neighbor in top 1 | in top 10 | Average precision within a group |
| --- | --- | --- | --- |
| Random | 1% | 11% | 0.57 |
| match.py / refine.py | not measured | not measured | 0.59 / 0.59 |
| Learned, shape only | 13% | 36% | 0.66 |
| Learned, paint only | 12% | 51% | 0.62 |
| Learned, both | 20% | 59% | 0.68 |
| Both, generic edges discounted, plus overall paint | 29% | 74% | 0.69 |

Among the 20 most confident placements per fold (80 in total, four folds), 85% were true neighbors and 82% were also placed correctly. For any given true pair, the first placement is right only 33% of the time. Many reconstructions share a workshop style, so expect lower accuracy on other sites.

Assemblies of three or more pieces are experimental. In a test on two folds, 2 of 29 were fully right and 6 had at least three pieces placed correctly.

To reproduce, extract both Zenodo archives into an empty folder as `solved/` and `open/`, then run this from that folder. Training takes about 20 minutes on four CPU cores.

```sh
pip install numpy scipy opencv-python-headless scikit-learn torch
L=path/to/tessera/learned
mkdir -p prep out
python $L/prep.py solved/SOLVED prep/solved.pkl
python $L/prep.py open/OPEN_DISCOVERY prep/open.pkl
python $L/seam.py both 0,1,2,3,4 600
for k in 0 1 2 3 4; do python $L/place.py $k; done
for k in 0 1 2 3; do python $L/multi.py $k 260; done
python $L/evaluate.py
python $L/discover.py   # updates site/index.html
```

## Whole paintings, straight lines and 3D breaks

Newer scripts in `learned/` fit a loose piece against a whole partial painting (`asm.py`), keep painted lines straight across a seam (`lines.py`), and test the broken surfaces in 3D (`fit3.py`, using the RePAIR scans).

- Putting one piece back into its unseen painting: right first time for 53% of 956 pieces, up from 48% before the line rule.
- 3D test: 61 of 80 known joins passed and 0 of 80 wrong joins that looked plausible in 2D.
- 13 of the 62 unsolved pieces were placed, and paintings 107 and 109 joined into one. Conservators' pencil strokes cross or flank most of these seams, so they were probably known before. Do not treat them as discoveries.

These scripts are kept as they were run, in a working folder with `solved/`, `open/`, `prep/` and `out/`.

## Reproduce the original edge search

Use Python 3.11 and run these commands from this folder with the original archives.

```sh
python -m pip install numpy scipy opencv-python-headless
python match.py 2D_OPEN_DISCOVERY.zip
python refine.py
python benchmark.py 2D_SOLVED.zip
```

Keep review.html private because it embeds the images. Tessera.html loads images locally instead. Actions retains the numerical results and image-free viewer for seven days.

The baseline searches reversed contour windows at three lengths, estimates rigid poses, and penalizes overlap. It prunes candidates, so coverage of the input does not imply exhaustive pose search. The second pass rewards long, curved contact and penalizes color and distance errors. Scores are heuristic. Lower is better in pairs.json and higher in refined.json.

Each row contains score, A, B, rotation in radians, x and y translation in cropped pixels, edge RMS, nominal window length and mean color difference. Refined rows append contact samples and bend.

metrics.json measures known adjacent pairs among the first ten and average precision per solved group. Missing neighbors contribute zero. It evaluates pair retrieval only. Group membership is known during validation, so results may overestimate performance on mixed fragments.
