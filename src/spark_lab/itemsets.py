"""Frequent itemset mining on Spark: Apriori, FP-Growth, ECLAT and Dynamic Itemset Counting.

Same algorithms as sections 3.1-3.5 of algorithm_comparison.ipynb. Every miner returns the
itemsets as {sorted tuple of movieIds: support count}, so results can be compared exactly.
"""
import itertools
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from operator import add

import pandas as pd
from pyspark.ml.fpm import FPGrowth

from src.spark_lab.session import NUM_PARTITIONS

ALGORITHMS = ["Apriori", "FP-Growth", "ECLAT", "DIC"]


@dataclass
class MiningResult:
    algorithm: str
    min_support: float
    itemsets: dict              # {tuple(sorted items): support count}
    seconds: float
    db_scans: float             # full passes over the transactions
    candidates: int             # itemsets whose support had to be counted
    extra: dict = field(default_factory=dict)

    @property
    def max_len(self):
        return max(map(len, self.itemsets), default=0)


def min_count_for(min_support, n):
    return math.ceil(min_support * n)


# --- shared counting helpers -------------------------------------------------------------------

def make_counter(bc_candidates):
    """mapPartitions function counting broadcast candidates inside one partition.

    bc_candidates.value = {k: (set_of_k_tuples, list_of_k_tuples, items_used_by_candidates)}
    """
    def count_partition(rows):
        cands_by_size = bc_candidates.value
        local = defaultdict(int)
        for t in rows:
            for k, (cset, clist, universe) in cands_by_size.items():
                tf = sorted(t & universe)
                if len(tf) < k:
                    continue
                if math.comb(len(tf), k) <= len(clist):       # few subsets: enumerate + hash lookup
                    for c in itertools.combinations(tf, k):
                        if c in cset:
                            local[c] += 1
                else:                                         # many subsets: test each candidate
                    ts = set(tf)
                    for c in clist:
                        if ts.issuperset(c):
                            local[c] += 1
        yield dict(local)
    return count_partition


def merge_partials(partials, combine=add):
    """Driver-side reduce of per-partition dicts (avoids a second Python stage per pass)."""
    total = {}
    for part in partials:
        for key, val in part.items():
            total[key] = combine(total[key], val) if key in total else val
    return total


def count_items(rows):
    c = Counter()
    for t in rows:
        c.update(t)
    yield dict(c)


def candidate_payload(cands_by_size):
    return {k: (frozenset(cs), list(cs), frozenset(i for c in cs for i in c))
            for k, cs in cands_by_size.items() if cs}


# --- Apriori -----------------------------------------------------------------------------------

def apriori_gen(prev_level, k):
    """Join + prune: frequent (k-1)-tuples -> candidate k-tuples."""
    by_prefix = defaultdict(list)
    for it in sorted(prev_level):
        by_prefix[it[:-1]].append(it[-1])
    candidates = []
    for prefix, lasts in by_prefix.items():
        for a, b in itertools.combinations(lasts, 2):
            c = prefix + (a, b)
            if all(c[:i] + c[i + 1:] in prev_level for i in range(k - 2)):
                candidates.append(c)
    return candidates


def apriori_spark(transactions, min_support, n=None):
    sc = transactions.context
    n = n or transactions.count()
    mc = min_count_for(min_support, n)
    t0 = time.perf_counter()

    item_counts = merge_partials(transactions.mapPartitions(count_items).collect())
    frequent = {(i,): c for i, c in item_counts.items() if c >= mc}
    level, k, scans = set(frequent), 2, 1
    n_candidates = len(item_counts)
    per_level = [dict(k=1, candidates=len(item_counts), frequent=len(level))]

    while level:
        cands = apriori_gen(level, k)
        if not cands:
            break
        bc = sc.broadcast(candidate_payload({k: cands}))
        partial = merge_partials(transactions.mapPartitions(make_counter(bc)).collect())
        bc.unpersist()
        counts = [(c, n_c) for c, n_c in partial.items() if n_c >= mc]
        scans += 1
        n_candidates += len(cands)
        level = {c for c, _ in counts}
        frequent.update(counts)
        per_level.append(dict(k=k, candidates=len(cands), frequent=len(level)))
        k += 1

    return MiningResult("Apriori", min_support, frequent, time.perf_counter() - t0, scans,
                        n_candidates, {"per_level": per_level})


# --- FP-Growth (Spark MLlib) -------------------------------------------------------------------

def fpgrowth_spark(baskets_df, min_support, n=None):
    t0 = time.perf_counter()
    model = FPGrowth(itemsCol="items", minSupport=min_support, minConfidence=0.5,
                     numPartitions=NUM_PARTITIONS).fit(baskets_df)
    rows = model.freqItemsets.collect()
    secs = time.perf_counter() - t0
    itemsets = {tuple(sorted(r["items"])): int(r["freq"]) for r in rows}
    return MiningResult("FP-Growth", min_support, itemsets, secs, 2, 0)


# --- ECLAT -------------------------------------------------------------------------------------

def _eclat_extend(prefix, cands, mc, out):
    """Depth-first ECLAT inside one equivalence class; cands = [(item, bitmap)], all frequent."""
    for idx, (item, bits) in enumerate(cands):
        new_prefix = prefix + (item,)
        out.append((tuple(sorted(new_prefix)), bits.bit_count()))
        nxt = []
        for item2, bits2 in cands[idx + 1:]:
            nb = bits & bits2
            if nb.bit_count() >= mc:
                nxt.append((item2, nb))
        if nxt:
            _eclat_extend(new_prefix, nxt, mc, out)


def eclat_spark(transactions, min_support, n=None):
    sc = transactions.context
    n = n or transactions.count()
    mc = min_count_for(min_support, n)
    t0 = time.perf_counter()

    def local_tidsets(rows):
        tids = defaultdict(list)
        for t, tid in rows:
            for i in t:
                tids[i].append(tid)
        out = {}
        for i, lst in tids.items():
            buf = bytearray((max(lst) >> 3) + 1)
            for tid in lst:
                buf[tid >> 3] |= 1 << (tid & 7)
            out[i] = int.from_bytes(buf, "little")
        yield out

    tidsets = merge_partials(transactions.zipWithIndex().mapPartitions(local_tidsets).collect(),
                             combine=lambda a, b: a | b)
    vertical = sorted(((i, b) for i, b in tidsets.items() if b.bit_count() >= mc),
                      key=lambda kv: (kv[1].bit_count(), kv[0]))
    items = [i for i, _ in vertical]
    bitmaps = [b for _, b in vertical]
    frequent = {(i,): b.bit_count() for i, b in vertical}
    bc = sc.broadcast((items, bitmaps))

    def mine_class(p):
        its, bms = bc.value
        cands = []
        for q in range(p + 1, len(its)):
            b = bms[p] & bms[q]
            if b.bit_count() >= mc:
                cands.append((its[q], b))
        out = []
        _eclat_extend((its[p],), cands, mc, out)
        return out

    order = [p for s in range(NUM_PARTITIONS) for p in range(s, len(items), NUM_PARTITIONS)]
    if order:
        frequent.update(sc.parallelize(order, NUM_PARTITIONS).flatMap(mine_class).collect())
    bc.unpersist()
    return MiningResult("ECLAT", min_support, frequent, time.perf_counter() - t0, 1, len(frequent))


# --- Dynamic Itemset Counting ------------------------------------------------------------------

def dic_spark(transactions, min_support, n=None, n_blocks=4):
    sc = transactions.context
    n = n or transactions.count()
    mc = min_count_for(min_support, n)
    t0 = time.perf_counter()

    indexed = transactions.zipWithIndex().cache()
    blocks = [indexed.filter(lambda x, b=b: x[1] % n_blocks == b).keys().cache() for b in range(n_blocks)]

    DC, DS, SC, SS = "dashed_circle", "dashed_square", "solid_circle", "solid_square"
    universe = sorted(set().union(*transactions.mapPartitions(lambda rows: [set().union(*rows)]).collect()))
    state = {(i,): DC for i in universe}
    count = {s: 0 for s in state}
    seen = {s: 0 for s in state}

    step, n_candidates = 0, len(state)
    while True:
        active = [s for s, st in state.items() if st in (DC, DS)]
        if not active:
            break
        by_size = defaultdict(list)
        for s in active:
            by_size[len(s)].append(s)
        bc = sc.broadcast(candidate_payload(by_size))
        block_counts = merge_partials(blocks[step % n_blocks].mapPartitions(make_counter(bc)).collect())
        bc.unpersist()

        newly_square = []
        for s in active:
            count[s] += block_counts.get(s, 0)
            seen[s] += 1
            if state[s] == DC and count[s] >= mc:
                state[s] = DS
                newly_square.append(s)
            if seen[s] == n_blocks:
                state[s] = SS if state[s] == DS else SC

        squares = {s for s, st in state.items() if st in (DS, SS)}
        square_items = sorted(s[0] for s in squares if len(s) == 1)
        for s in newly_square:
            members = set(s)
            for i in square_items:
                if i in members:
                    continue
                c = tuple(sorted(s + (i,)))
                if c in state:
                    continue
                if all(c[:j] + c[j + 1:] in squares for j in range(len(c))):
                    state[c], count[c], seen[c] = DC, 0, 0
                    n_candidates += 1
        step += 1

    for b in blocks:
        b.unpersist()
    indexed.unpersist()
    frequent = {s: count[s] for s, st in state.items() if st == SS}
    return MiningResult("DIC", min_support, frequent, time.perf_counter() - t0, step / n_blocks,
                        n_candidates, {"block_steps": step, "n_blocks": n_blocks})


# --- single-machine oracle and rules ------------------------------------------------------------

def onehot_matrix(tx_list):
    from mlxtend.preprocessing import TransactionEncoder
    te = TransactionEncoder()
    return pd.DataFrame(te.fit_transform(tx_list), columns=te.columns_)


def mlxtend_reference(onehot, min_support):
    from mlxtend.frequent_patterns import fpgrowth
    t0 = time.perf_counter()
    fi = fpgrowth(onehot, min_support=min_support, use_colnames=True)
    secs = time.perf_counter() - t0
    itemsets = {tuple(sorted(s)): int(round(sup * len(onehot))) for s, sup in zip(fi["itemsets"], fi["support"])}
    return MiningResult("mlxtend (single node)", min_support, itemsets, secs, 2, 0)


def run_miner(name, data, min_support, dic_blocks=4):
    """Dispatch by algorithm name; `data` is a session.MovieLens."""
    if name == "Apriori":
        return apriori_spark(data.transactions, min_support, data.n_tx)
    if name == "FP-Growth":
        return fpgrowth_spark(data.baskets_df, min_support, data.n_tx)
    if name == "ECLAT":
        return eclat_spark(data.transactions, min_support, data.n_tx)
    if name == "DIC":
        return dic_spark(data.transactions, min_support, data.n_tx, n_blocks=dic_blocks)
    raise ValueError(name)


def rules_from_itemsets(itemsets, n, min_confidence):
    """All rules A -> C with confidence >= min_confidence, from a downward-closed itemset dict."""
    rows = []
    for X, cX in itemsets.items():
        if len(X) < 2:
            continue
        for r in range(1, len(X)):
            for A in itertools.combinations(X, r):
                C = tuple(i for i in X if i not in A)
                conf = cX / itemsets[A]
                if conf >= min_confidence:
                    rows.append((A, C, cX / n, conf, conf / (itemsets[C] / n)))
    return pd.DataFrame(rows, columns=["antecedent", "consequent", "support", "confidence", "lift"])
