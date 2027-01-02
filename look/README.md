# look: judge a join by the picture

The matcher in `stone/` compares thin strips along the edges. This one looks at two blocks placed together and asks whether the carving continues across the seam, including across a gap or a worn edge. It looks twice: close, to read signs, and wide, to follow figures. While it learns, it also has to name 1,071 hieroglyphs that have been broken in two, so it knows what a jackal or an owl looks like.

**Work in progress.** Tested on 224 drawings of real Luxor blocks from two volumes (152 with a known neighbour, 168 known joins), none used for training. Share of blocks with a true neighbour in the top 10 (chance is about 10%):

| | Top 1 | Top 10 | True pairs among the 10 most confident |
| --- | --- | --- | --- |
| Edge matcher (`stone/`) | 11% | 38% | 1 |
| Small picture model, alone | 13% | 38% | 3 |
| **Picture model in `weights/`, alone** | 16% | 47% | 3 |
| Small model + edges + lines | 22% | 47% | 7 |
| Picture model + edges + lines, even gaps only | 22% | 53% | 9 |
| **The same, trying uneven gaps too** (the shortlist tool) | **22%** | **60%** | **8** |

The larger model beats the small one alone by 1 to 17 points (95% interval). For the full mix the gain is less certain (-1 to 11 points). The mix was chosen on most of these blocks, so expect somewhat less elsewhere. Trying uneven gaps added 0 to 14 points. The right position comes first for 33% of true pairs (24% before), and is among the positions kept for 71% (42% before). Artists' damage shading, wide gaps and short contact still defeat it.

**Line check (`lines.py`, no training).** It extends straight carved lines across the gap and scores whether they meet a line on the other block. It helps most in scenes with long diagonals such as rigging. On 15 blocks from a second scene, mostly upright text columns, it did not help the small model. Erasing the damage shading before matching gave no clear gain.

## Make a shortlist for an expert

    python -m look.shortlist my_blocks --mm-per-px 0.85 --out shortlist

Open `shortlist/index.html`. It shows the 10 most likely neighbours of every block, drawn in place, with buttons to mark each as plausible or not and save the verdicts. `shortlist.csv` has the same list with positions in millimetres. Most suggestions are wrong: this narrows the search, it does not confirm joins. A pair can be right while the position shown is not.

- One drawing per block, the right way up, dark lines on white, PNG with a transparent background. Photos have not worked well so far.
- Give the size of a pixel on the real stone with `--mm-per-px`, or `--scale scale.csv` (`file,mm_per_px`) if it differs.
- The edge matcher it uses comes from `stone/`, whose model files are for non-commercial research. `--no-edges` leaves it out.

It learns only from material anyone may use:
- C. R. Lepsius, *Denkmäler aus Aegypten und Aethiopien* (1849-59, public domain), scans by ULB Halle
- made-up inscriptions set in Noto Sans Egyptian Hieroglyphs (SIL Open Font License)

## Train

    python -m look.walls      # downloads the plates and breaks them into blocks
    python -m look.train      # picks up where it left off if interrupted

On Stanford's FarmShare, from this repository's folder: `sbatch look/farmshare.sh`

On Kaggle (free GPU): import `look/kaggle.ipynb`, choose GPU T4 x2 and Internet On, then Save & Run All.
