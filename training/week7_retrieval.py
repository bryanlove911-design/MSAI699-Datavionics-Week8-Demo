"""MSAI 699 Week 7 | Datavionics: similar-case retrieval evaluation (promised in the Week 1 proposal).

For each 2025 Boeing 747 report (query), the service's frozen TF-IDF representation retrieves the most similar
development reports (2023-2024). A retrieved case is "relevant" when it carries the same reported ATA chapter.
Retrieval is evidence for a technician, not a diagnosis: it shows how similar past write-ups were coded.

Metrics (all on 2025 queries, development index only, no 2025 report is ever in the index):
  hit@1, hit@5 (at least one same-chapter case in the top k), precision@5, mean reciprocal rank (MRR),
  kNN-vote accuracy (top-5 majority chapter), a random-retrieval baseline, results for reports the classifier
  suggested vs. referred, a near-duplicate check (similarity >= 0.9), and same-aircraft / same-operator shares
  of retrieved cases (the hyper-personalization signal: does history from this tail or operator come back?).

Usage: python training/week7_retrieval.py --data-dir data --fleet-dir fleet_data --model-dir model --out results/week7
"""
from __future__ import annotations
import argparse, collections, csv, json, pickle, random, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import week6_evaluation as w6          # noqa: E402
from app.engine import Engine          # noqa: E402

SEED, K = 42, 5


def metrics(sim, idx_labels, q_labels, k=K):
    order = np.argsort(-sim, axis=1)[:, :k]
    rel = idx_labels[order] == q_labels[:, None]
    first = np.array([np.argmax(r) + 1 if r.any() else 0 for r in rel])
    vote = np.array([collections.Counter(row).most_common(1)[0][0] for row in idx_labels[order]])
    return order, rel, {"hit@1": float(rel[:, 0].mean()), f"hit@{k}": float(rel.any(1).mean()),
                        f"precision@{k}": float(rel.mean()),
                        "mrr@5": float(np.mean([1 / f if f else 0 for f in first])),
                        "knn_vote_accuracy": float((vote == q_labels).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data")); ap.add_argument("--fleet-dir", type=Path, default=Path("fleet_data"))
    ap.add_argument("--model-dir", type=Path, default=Path("model")); ap.add_argument("--out", type=Path, default=Path("results/week7"))
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    train, test, labels, abbr, extra, _ = w6.load(a.data_dir, a.fleet_dir)
    model = pickle.load(open(a.model_dir / "selected_model.pkl", "rb")); vec = model.named_steps["t"]
    eng = Engine.load(a.model_dir)

    Xd = vec.transform([r["x"] for r in train]); yd = np.array([r["target"] for r in train])
    Xq = vec.transform([r["x"] for r in test]); yq = np.array([r["target"] for r in test])
    sim = (Xq @ Xd.T).toarray()                        # rows are l2-normalized, so this is cosine similarity
    order, rel, main_m = metrics(sim, yd, yq)

    # random-retrieval baseline (same index, same k), seed 42
    rng = np.random.default_rng(SEED)
    rand = rng.random(sim.shape)
    _, _, rand_m = metrics(rand, yd, yq)

    # cross-fleet index: development 747 + 767/A320 reports (as the selected classifier was trained)
    Xe = vec.transform([x for yr in (2023, 2024) for x, _ in extra[yr]]); ye = np.array([l for yr in (2023, 2024) for _, l in extra[yr]])
    from scipy.sparse import vstack
    sim_x = (Xq @ vstack([Xd, Xe]).T).toarray()
    _, _, cross_m = metrics(sim_x, np.r_[yd, ye], yq)

    # near-duplicates: neighbours with similarity >= 0.9 (often repeat reports of one job); rerun without them
    top1_sim = sim[np.arange(len(sim)), order[:, 0]]
    sim_nd = np.where(sim >= 0.9, -1.0, sim)
    _, _, nodup_m = metrics(sim_nd, yd, yq)

    # classifier decisions (Week 6 rule) for each query: does retrieval help where the classifier is unsure?
    dec = np.array([eng.predict(r["raw_text"], explain=False)["decision"] for r in test])
    by_dec = {}
    for d in ("SUGGEST", "REFER_TO_TECHNICIAN"):
        m = dec == d
        by_dec[d] = {"n": int(m.sum()), "hit@5": float(rel[m].any(1).mean()), "precision@5": float(rel[m].mean())}

    # hyper-personalization signal: retrieved cases from the same aircraft (tail) or the same operator
    tails_d = np.array([r["tail"] for r in train]); ops_d = np.array([r["operator"] for r in train])
    tails_q = np.array([r["tail"] for r in test]); ops_q = np.array([r["operator"] for r in test])
    same_tail = tails_d[order] == tails_q[:, None]; same_op = ops_d[order] == ops_q[:, None]
    tail_seen = np.isin(tails_q, tails_d)
    pers = {"queries_whose_aircraft_appears_in_index": float(tail_seen.mean()),
            "top5_share_same_aircraft": float(same_tail.mean()),
            "top5_share_same_operator": float(same_op.mean()),
            "queries_with_same_aircraft_same_chapter_case_in_top5": float((same_tail & rel).any(1).mean())}

    # worked example: the nose-cargo-door crack report from the Week 6 case file
    ex_i = next((i for i, r in enumerate(test) if re.search(r"NOSE CARGO DOOR", r["raw_text"], re.I) and r["target"] == "52"), None)
    example = None
    if ex_i is not None:
        example = {"query": re.sub(r"\s+", " ", test[ex_i]["raw_text"])[:160], "recorded": yq[ex_i],
                   "classifier": eng.predict(test[ex_i]["raw_text"], explain=False)["suggested_ata_chapter"],
                   "neighbours": [{"similarity": round(float(sim[ex_i, j]), 3), "chapter": yd[j], "year": train[j]["year"],
                                   "text": re.sub(r"\s+", " ", train[j]["raw_text"])[:120]} for j in order[ex_i]]}

    rep = {"index": "Boeing 747 development reports 2023-2024", "index_size": int(Xd.shape[0]), "queries": int(Xq.shape[0]),
           "representation": "service TF-IDF (unigrams, sublinear tf, l2), cosine similarity", "k": K,
           "retrieval": main_m, "random_baseline": rand_m, "cross_fleet_index": {"size": int(Xd.shape[0] + Xe.shape[0]), **cross_m},
           "near_duplicates": {"queries_with_top1_similarity_ge_0.9": float((top1_sim >= 0.9).mean()),
                               "metrics_without_neighbours_ge_0.9": nodup_m},
           "by_classifier_decision": by_dec, "personalization": pers, "example": example}
    (a.out / "retrieval_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in ("retrieval", "random_baseline", "cross_fleet_index", "near_duplicates", "by_classifier_decision", "personalization")}, indent=1))
    if example:
        print(json.dumps(example, indent=1))


if __name__ == "__main__":
    main()
