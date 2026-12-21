"""Load a panel with its features, once, for whichever script needs them.

Category norms are fitted on training rows and cached to disk. Scripts that
score the training period refit them; anything scoring a later period loads
the frozen file and must not refit, or the norms would have seen the rows they
are used to judge.
"""

import features
import panel as panel_mod


def training(refit_norms=True):
    """The training panel, its category norms and its point-in-time features."""
    p = panel_mod.load("train")
    if refit_norms:
        norms = features.fit_category_norms(p)
        features.save_category_norms(norms)
    else:
        norms = features.load_category_norms()
    feats = features.compute(p, norms)
    return p, norms, feats
