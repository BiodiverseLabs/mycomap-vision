"""Chances up the tree of names, and the rule for how far down an answer goes. Pure arrays:
no files, so tests/test_ecology_names.py can hold it to its promises."""
from dataclasses import dataclass, field
import numpy as np, torch

RANKS = ("species", "genus", "family", "order", "class", "phylum", "kingdom")
BROAD = RANKS[3:]


class Tree:
    """Names gathered into leaves (names of one species are one leaf, scored by the best of
    them) and leaves gathered into every rank above. A name iNaturalist lacks is a leaf of its
    own: it can never be the answer, but its chance counts for its genus and family."""

    def __init__(self, leaf, use=None, device="cpu"):
        leaf = np.asarray(leaf, np.int64)
        use = np.ones(len(leaf), bool) if use is None else np.asarray(use, bool)
        self.rows = torch.as_tensor(np.flatnonzero(use & (leaf[:, -1] > 0)), device=device)
        leaf = leaf[self.rows.cpu().numpy()]
        key = np.where(leaf[:, 0] > 0, leaf[:, 0], -1 - np.arange(len(leaf)))
        ids, first, inv = np.unique(key, return_index=True, return_inverse=True)
        self.leaf_of = torch.as_tensor(inv, device=device)
        self.species = np.where(ids > 0, ids, 0)            # 0: a name that can't be given
        lines = leaf[first]
        self.ids, self.group = [torch.as_tensor(self.species, device=device)], [None]
        for r in range(1, 7):
            u, g = np.unique(lines[:, r], return_inverse=True)
            self.ids.append(torch.as_tensor(u, device=device))
            self.group.append(torch.as_tensor(g, device=device))
        self.lines, self.device = lines, device

    def leaves(self, scores):
        """(photos, names) -> (photos, leaves): the best of each leaf's names."""
        out = torch.full((len(scores), len(self.species)), -torch.inf, device=self.device)
        return out.scatter_reduce_(1, self.leaf_of.expand(len(scores), -1), scores[:, self.rows],
                                   "amax")

    def chances(self, z):
        """Softmax over leaves, then for each rank (photos, taxa): the sum of what is inside."""
        p = torch.softmax(z, 1)
        out = [p]
        for r in range(1, 7):
            s = torch.zeros((len(p), len(self.ids[r])), device=self.device)
            out.append(s.index_add_(1, self.group[r], p))
        return out

    def best(self, chances):
        """For each photo and rank: the likeliest taxon that has an id, and its chance."""
        ids, top = [], []
        for r in range(7):
            p = chances[r].masked_fill(self.ids[r] == 0, -1.0)
            v, i = p.max(1)
            ids.append(self.ids[r][i]); top.append(v.clamp_min(0))
        return torch.stack(ids, 1).cpu().numpy(), torch.stack(top, 1).cpu().numpy()


@dataclass
class Rule:
    """The least chance an answer needs at each rank, for each kind of life it would name.
    A rank above 1 is switched off. `kind` None is the rule for kinds not listed."""
    at: dict = field(default_factory=dict)

    def least(self, kind):
        return self.at[kind] if kind in self.at else self.at[None]


def decide(ids, top, kinds, rule):
    """The finest rank each photo's chances support: (rank index, taxon id), or (-1, 0).
    `kinds[i][r]` is the kind of life photo i's best taxon of rank r belongs to."""
    out = np.zeros((len(ids), 2), np.int64)
    out[:, 0] = -1
    for i in range(len(ids)):
        for r in range(7):
            if ids[i, r] and top[i, r] >= rule.least(kinds[i][r])[r]:
                out[i] = r, ids[i, r]
                break
    return out


def place_penalty(seen, peer, weight, floor):
    """What a state takes off each leaf's score: nothing for the most recorded of its peers
    (one class, or all of life), less for the others by the log of their records, at most
    `floor`. Names with no records there get the floor."""
    known = np.log1p(np.asarray(seen, float))
    most = np.zeros(int(peer.max()) + 1)
    np.maximum.at(most, peer, known)
    return np.maximum(weight * (known - most[peer]), -floor)
