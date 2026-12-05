import numpy as np

from metalscope import experts as X
from tests.helpers import E, K, make_trace, random_ids


def test_corpus_dedupes_contexts_and_skips_padding():
    rng = np.random.default_rng(0)
    texts = ["a", " b", " c", " d", " e", " f"]
    ids = random_ids(rng, 2, 6)
    t1 = make_trace(texts, ids)
    t2 = make_trace(texts, ids)                                   # exact repeat: no new evidence
    ids3 = ids.copy()
    ids3[:, 4:] = random_ids(rng, 2, 2)
    t3 = make_trace(texts[:4] + [" x", " y"], ids3)               # shares a 4-token prefix
    ids_pad = ids.copy()
    ids_pad[:, :2] = -1                                           # right-aligned padding
    t4 = make_trace(["p", " q"] + texts[2:], ids_pad)
    c = X.build_corpus([t1, t2, t3, t4])
    assert c.n == 6 + 2 + 4
    assert c.total_positions == 6 + 6 + 6 + 4
    assert (c.ids >= 0).all()
    assert X.build_corpus([t1, t2], dedupe=False).n == 12


def test_a_newer_turns_prompt_row_does_not_hide_the_older_turns_routed_reply_row():
    """Traces pool newest first (layout.newest_within): turn 2's prompt rows (llama.cpp: the last layer -1) come
    before turn 1's routed reply rows on the same prefixes; the kept rows take the last layer from turn 1."""
    rng = np.random.default_rng(3)
    L, T1, T2 = 3, 10, 16
    texts = [f" w{i}" for i in range(T2)]
    ids2 = random_ids(rng, L, T2)
    ids1 = ids2[:, :T1].copy()
    ids1[L - 1, :3] = -1                                          # turn 1: the last layer from its head's row on
    ids2[L - 1, :11] = -1                                         # turn 2: its prompt holds turn 1's 10 tokens
    t1 = make_trace(texts[:T1], ids1, prompt_len=4)
    t2 = make_trace(texts, ids2, prompt_len=12)
    last = ids2[L - 1].copy()
    last[3:T1] = ids1[L - 1, 3:]                                  # row 10 (turn 2's own prompt) routed by neither
    for order in ([t1, t2], [t2, t1]):
        c = X.build_corpus(order)
        assert c.n == c.ids.shape[1] == T2 and (c.ids[:L - 1] >= 0).all()
        np.testing.assert_array_equal(c.ids[L - 1], last)



def test_a_row_routed_at_some_layers_counts_at_those_only():
    """llama.cpp routes the last layer on the head's rows only (-1 / NaN on the other prompt rows): such a row is kept,
    -1 at that layer, and the layer's map reads its routed rows only. A trace routed at every layer pools as before."""
    rng = np.random.default_rng(1)
    L, T = 3, 40
    texts = [f" t{i}" for i in range(T)]
    ids = random_ids(rng, L, T)
    whole = X.build_corpus([make_trace(texts, ids)])
    cut = ids.copy()
    cut[2, :30] = -1                                              # the last layer: rows 30 on only
    probs = np.full(ids.shape, 0.1, np.float32)
    probs[1, 5] = np.nan                                          # a weight not read: that layer's row only
    c = X.build_corpus([make_trace(texts, cut, probs=probs)])
    assert c.n == whole.n == c.total_positions == T
    np.testing.assert_array_equal(c.ids[0], whole.ids[0])
    assert (c.ids[1, 5] == -1).all() and (c.ids[1, :5] == whole.ids[1, :5]).all()
    assert (c.ids[2, :30] == -1).all() and (c.ids[2, 30:] == whole.ids[2, 30:]).all()
    for li, rows in ((2, slice(30, None)), (1, np.r_[0:5, 6:T])):
        xy, ev = X.coactivation_embedding(c.ids[li], E, min_uses=1, method="mds")
        xy0, ev0 = X.coactivation_embedding(whole.ids[li][rows], E, min_uses=1, method="mds")
        np.testing.assert_array_equal(xy, xy0)
        assert ev == ev0
    xy, ev = X.coactivation_embedding(np.full((4, K), -1), E)    # a layer with no row routed: no map
    assert np.isnan(xy).all() and ev == 0.0

def test_coactivation_embedding_separates_groups():
    rng = np.random.default_rng(2)
    N = 300
    # Experts 0-7 fire together on half the tokens, 8-15 on the other half; 31 almost never.
    ids = np.array([rng.choice(8, K, replace=False) + (0 if t % 2 else 8) for t in range(N)])
    ids[0, 0] = 31
    for method in ("mds", "tsne"):
        xy, ev = X.coactivation_embedding(ids, E, min_uses=3, method=method)
        assert np.isnan(xy[31]).all() and np.isnan(xy[20]).all()
        if method == "mds":
            g1, g2 = xy[:8].mean(0), xy[8:16].mean(0)
            spread = max(xy[:8].std(0).max(), xy[8:16].std(0).max())
            assert np.linalg.norm(g1 - g2) > 2 * spread, method
        else:
            # t-SNE's layout differs across machines (float differences grow over its iterations: GitHub's runner
            # spreads the clusters wide where a local Mac packs them), so check the grouping, not the shape: most
            # experts have their nearest neighbour in their own group.
            pts = xy[:16]
            d = np.linalg.norm(pts[:, None] - pts[None], axis=-1) + np.eye(16) * 1e9
            own = sum((d[i].argmin() < 8) == (i < 8) for i in range(16))
            assert own >= 14, (method, own)
