# look: judge a join by the picture

The matcher in `stone/` compares thin strips along the edges. This one looks at two blocks placed together and asks whether the carving continues across the seam, including across a gap or a worn edge. It looks twice: close, to read signs, and wide, to follow figures. While it learns, it also has to name 1,071 hieroglyphs that have been broken in two, so it knows what a jackal or an owl looks like.

**Work in progress.** On 209 drawings of real Luxor blocks (146 known joins, never used for training), a true neighbour is in the top 10 for 37% of blocks with this model, 33% with the edge matcher and 37-42% with both together, depending on the model and how the scores are combined; chance is 10%. With only 137 blocks that have a known neighbour, these differences are mostly within noise. Scores on simulated walls rose from 30% to 40% between versions without a clear gain on real blocks, so do not judge a model by them.

**Line check (`lines.py`, no training).** It extends straight carved lines across the gap and scores whether they meet a line on the other block. Adding it with equal weight to this model and the edge matcher raised top-10 from 37% to 48% on the same Luxor blocks, and 8 of the 10 most confident pairs were true neighbours (5 before). The idea came from looking at joins missed in this same test, so it was then checked, unchanged, on 15 blocks from another Luxor scene (22 known joins, hidden among the first 209). **It did not hold up there:** 11 of 15 had a true neighbour in the top 10 with the line check and 13 without it. In that scene the lines often point to the right place, but the picture model had not offered that place as a candidate. Treat the 48% as optimistic. Erasing the artists' damage shading before matching gave no clear gain.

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
