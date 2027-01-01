# look: judge a join by the picture

The matcher in `stone/` compares thin strips along the edges. This one looks at two blocks placed together and asks whether the carving continues across the seam, including across a gap or a worn edge. It looks twice: close, to read signs, and wide, to follow figures. While it learns, it also has to name 1,071 hieroglyphs that have been broken in two, so it knows what a jackal or an owl looks like.

**Work in progress.** It has not yet beaten the edge matcher on real blocks.

It learns only from material anyone may use:
- C. R. Lepsius, *Denkmäler aus Aegypten und Aethiopien* (1849-59, public domain), scans by ULB Halle
- made-up inscriptions set in Noto Sans Egyptian Hieroglyphs (SIL Open Font License)

## Train

    python -m look.walls      # downloads the plates and breaks them into blocks
    python -m look.train      # picks up where it left off if interrupted

On Stanford's FarmShare, from this repository's folder: `sbatch look/farmshare.sh`

On Kaggle (free GPU): import `look/kaggle.ipynb`, choose GPU T4 x2 and Internet On, then Save & Run All.
