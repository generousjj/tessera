# Matching carved stone blocks

Point this at a folder of loose blocks, as 3D scans or photos, and it proposes which ones belong together. It was trained on 48 open scans of Egyptian reliefs that were broken up digitally, so the right answers were known.

**It suggests, it does not prove.** Results on digitally broken walls are good. A first test on real fragment photos did not work (see below).

## Use it

```sh
pip install numpy scipy opencv-python-headless scikit-learn torch threadpoolctl trimesh DracoPy pillow
python -m stone my_blocks --up --out results
```

Open `results/report.html`. `results/results.json` holds every position and confidence.

- One file per block. Scans: GLB, OBJ, PLY or STL. Photos: PNG with a transparent background works best. Photograph the carved face straight on, without the broken sides showing.
- `--up` means every block is already the right way up, for example because the inscription can be read. It helps a lot, and photos need it.
- `--gap small|medium|large` is how much stone is missing between neighbours: about 4%, 12% or 24% of a block's width. Medium and large need scans.
- `--scale scale.csv` gives `file,mm_per_px` when photos are at different scales.
- `--sure 0.8` is the confidence needed before blocks are clustered. Lower it for more, less certain, suggestions.

The model files are pickles, so only load ones you trust.

## How it works

1. Each block becomes strips of carving along its edge (a close view and a wide one), its outline, and its straight lines. Scans use carving depth, which does not change with the light.
2. A network finds edge stretches that could continue each other.
3. Every likely pair is fitted together, leaving room for lost stone.
4. Blocks vouch for each other: if A fits B and B fits C, A and C have to agree.
5. Clusters are built from joins that agree and do not overlap.

## Results

All on monuments the network never saw. Each pile mixes blocks from four monuments, with 12% of blocks removed.

Placing one block next to a small known cluster, first guess right, up known:

| Missing stone | Outline only | Scan | Photo |
| --- | --- | --- | --- |
| Small (10 px) | 49% | 74% | 54% |
| Medium (30 px) | 29% | 57% | 38% |
| Large (60 px) | 22% | 35% | not tested |

Rebuilding from a mixed pile with nothing known, at 0.8 confidence unless stated:

| Input | Blocks put in clusters | Of those, right |
| --- | --- | --- |
| Scan, small gap, up known | 48% | 89% |
| Scan, small gap, up unknown | 35% | 90% |
| Scan, medium gap, up known, 0.5 confidence | 38% | 60% |
| Photo, small gap, up known | 11% | 89% |

Large gaps cannot be rebuilt from nothing yet. Use them as a shortlist next to a known cluster.

These walls were broken digitally: the cuts are simulated, the two sides of a break wear differently only at random, and photos are rendered from scans. Real blocks will be harder.

**Real fragments.** 214 fragments from the tomb of Nespekashuty (TT 312, Metropolitan Museum of Art, public domain photos) were matched from photos. Of the 40 best pairs with a recorded wall, 38% came from the same wall, against 26% by chance (p = 0.07). None of the top 20 looked like a real join. Many of these photos show broken sides and shadows, so the outline is not the edge of the carved face. The tool gave no pair more than 0.46 confidence. A network trained to cut out just the carved face scored 95% on simulated photos but failed on the real ones, so it is not included. Straight-on photos, 3D scans or hand-drawn outlines are the way forward.

## Train on other reliefs

```sh
python -m stone.train my_whole_reliefs --kind scan --out my_weights
STONE_WEIGHTS=my_weights python -m stone my_blocks
```

It needs intact reliefs as 3D scans, breaks them up, trains, and prints accuracy on reliefs held out of training. Name files `tomb__wall1.glb`, `tomb__wall2.glb` to keep one monument together. Plan for several hours on four CPU cores.

Scan sources and licences are in [CREDITS.md](CREDITS.md).
