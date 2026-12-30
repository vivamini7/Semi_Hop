"""Canonical relation vocabulary (runbook §1.8, relation_vocab.json).

Built from TRAIN gold pairs only: labels -> MiniLM embedding -> agglomerative
clusters (cosine distance threshold); canonical label = most frequent member.
"""
import json
from collections import Counter

import numpy as np

from c1.candidates.relation_cands import norm_rel


class RelationVocab:
    def __init__(self, path, emb, theta=0.85):
        d = json.loads(open(path, encoding="utf8").read())
        self.label2cluster = d["label2cluster"]
        self.canon = d["canonical"]
        self.labels = list(self.label2cluster)
        self.emb, self.theta = emb, theta
        self.M = np.stack([emb.enc(lab) for lab in self.labels]) if self.labels else None

    def nearest(self, r):
        r = norm_rel(r)
        if r in self.label2cluster:
            return r, 1.0
        s = self.M @ self.emb.enc(r)
        i = int(s.argmax())
        return self.labels[i], float(s[i])

    def cluster(self, r):
        lab, s = self.nearest(r)
        return self.label2cluster[lab] if s >= self.theta else None

    def canonical(self, r):
        c = self.cluster(r)
        return self.canon[str(c)] if c is not None else None


def build_vocab(labels, emb, distance=0.25, min_count=2):
    from sklearn.cluster import AgglomerativeClustering
    cnt = Counter(norm_rel(x) for x in labels if x)
    keep = [k for k, v in cnt.items() if v >= min_count]
    X = np.stack([emb.enc(k) for k in keep])
    cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                 distance_threshold=distance).fit(X)
    label2cluster = {k: int(c) for k, c in zip(keep, cl.labels_)}
    canon = {}
    for c in set(cl.labels_):
        members = [k for k in keep if label2cluster[k] == c]
        canon[str(int(c))] = max(members, key=lambda k: cnt[k])
    return dict(label2cluster=label2cluster, canonical=canon,
                counts={k: cnt[k] for k in keep}, n_clusters=len(canon))
