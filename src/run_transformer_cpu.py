"""Fine-tune a Persian pre-trained transformer on CPU (ALBERT-fa).

This is the "language model" branch of the comparison.  ParsBERT (654 MB) and
mBERT are also supported through --model, but the default is the small
ALBERT-fa checkpoint (70 MB) which is feasible on a laptop without a GPU.

For every domain:
  * exact duplicates removed, group-aware train/test split (80/20)
  * optional stratified cap on the training size (--max-train)
  * 10% of the training data is held out for early stopping
  * class-weighted cross entropy (the neutral class is rare)
  * macro-F1 / accuracy / MCC on the untouched test split

Outputs (appended):
    results/transformer_results.csv
    results/transformer_predictions.csv.gz

Example:
    python run_transformer_cpu.py --domains deepsentipers snappfood digikala \
        --model m3hrdadfi/albert-fa-base-v2 --max-train 20000 --epochs 2
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data_processed"
RESULTS = ROOT / "results"

LABELS = {0: "negative", 1: "neutral", 2: "positive"}
SEED = 42


class TextDS(Dataset):
    def __init__(self, texts, labels, tok, max_len=64):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        return {k: v.squeeze(0) for k, v in enc.items()}, self.labels[i]


def predict(model, loader):
    model.eval()
    preds, ys = [], []
    with torch.no_grad():
        for batch, y in loader:
            out = model(**batch)
            preds.append(out.logits.argmax(-1).numpy())
            ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(preds)


def macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0)


def run_domain(domain: str, args, tok):
    df = pd.read_csv(PROC / "unified.csv")
    df = df[df.domain == domain].drop_duplicates(subset=["text"]).reset_index(drop=True)
    y = df["label"].to_numpy()
    texts = df["text"].astype(str).to_numpy()

    # group-aware split: no user/group appears on both sides
    groups = df["split_group"].astype(str).to_numpy()
    uniq = np.unique(groups)
    rng = np.random.default_rng(SEED)
    rng.shuffle(uniq)
    n_test_groups = max(1, int(round(0.2 * len(uniq))))
    test_groups = set(uniq[:n_test_groups])
    is_test = np.array([g in test_groups for g in groups])
    tr_idx = np.where(~is_test)[0]
    te_idx = np.where(is_test)[0]

    if args.max_train and len(tr_idx) > args.max_train:
        tr_idx, _ = train_test_split(tr_idx, train_size=args.max_train,
                                     stratify=y[tr_idx], random_state=SEED)
    if args.max_test and len(te_idx) > args.max_test:
        te_idx, _ = train_test_split(te_idx, train_size=args.max_test,
                                     stratify=y[te_idx], random_state=SEED)

    fit_idx, val_idx = train_test_split(tr_idx, test_size=0.1,
                                        stratify=y[tr_idx], random_state=SEED)
    print(f"[{domain}] train={len(fit_idx)} val={len(val_idx)} test={len(te_idx)}",
          flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3)
    dl_fit = DataLoader(TextDS(texts[fit_idx], y[fit_idx], tok, args.max_len),
                        batch_size=args.batch, shuffle=True)
    dl_val = DataLoader(TextDS(texts[val_idx], y[val_idx], tok, args.max_len),
                        batch_size=args.batch)
    dl_te = DataLoader(TextDS(texts[te_idx], y[te_idx], tok, args.max_len),
                       batch_size=args.batch)

    # class weights from the training fold only
    counts = np.bincount(y[fit_idx], minlength=3).astype(float)
    weights = torch.tensor((counts.sum() / (3 * np.maximum(counts, 1))),
                           dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = max(1, len(dl_fit) * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    # epoch-level checkpoint so a machine restart costs at most one epoch
    ck_path = RESULTS / f"tf_ckpt_{domain}.pt"
    start_ep, best_f1, best_state = 0, -1.0, None
    if ck_path.exists():
        try:
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            best_state, best_f1 = ck["state"], ck["f1"]
            start_ep = ck["epoch"] + 1
            print(f"[{domain}] resuming from checkpoint: epoch {start_ep} "
                  f"(best val F1 {best_f1:.4f})", flush=True)
        except Exception as exc:
            print(f"[{domain}] checkpoint unreadable ({exc}); starting over",
                  flush=True)
            start_ep, best_f1, best_state = 0, -1.0, None

    t0 = time.time()
    bad = 0
    for ep in range(start_ep, args.epochs):
        model.train()
        running = 0.0
        for step, (batch, yy) in enumerate(dl_fit, 1):
            opt.zero_grad()
            out = model(**batch)
            loss = loss_fn(out.logits, yy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            if step % 50 == 0:
                print(f"  [{domain}] ep{ep+1} step {step}/{len(dl_fit)} "
                      f"loss={running/50:.4f} ({time.time()-t0:.0f}s)", flush=True)
                running = 0.0
        yv, pv = predict(model, dl_val)
        vf1 = macro_f1(yv, pv)
        print(f"  [{domain}] ep{ep+1} val macro-F1={vf1:.4f}", flush=True)
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        torch.save({"state": best_state, "f1": best_f1, "epoch": ep}, ck_path)
        if bad >= 1:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    yt, pt = predict(model, dl_te)
    row = {
        "domain": domain, "model": args.model.split("/")[-1],
        "n_train": len(fit_idx), "n_val": len(val_idx), "n_test": len(te_idx),
        "max_len": args.max_len, "epochs": args.epochs,
        "accuracy": round(accuracy_score(yt, pt), 4),
        "macro_f1": round(macro_f1(yt, pt), 4),
        "mcc": round(matthews_corrcoef(yt, pt), 4),
        "fit_s": round(time.time() - t0, 1),
        "seed": SEED,
    }
    print(f"[{domain}] DONE acc={row['accuracy']} f1={row['macro_f1']} "
          f"mcc={row['mcc']} ({row['fit_s']}s)", flush=True)

    pd.DataFrame([row]).to_csv(RESULTS / "transformer_results.csv", mode="a",
                               header=not (RESULTS / "transformer_results.csv").exists(),
                               index=False)
    pred = pd.DataFrame({"domain": domain, "idx": te_idx, "y": yt, "pred": pt})
    pred.to_csv(RESULTS / "transformer_predictions.csv.gz", mode="a",
                header=not (RESULTS / "transformer_predictions.csv.gz").exists(),
                index=False, compression="gzip")
    try:
        ck_path.unlink()
    except OSError:
        pass
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*",
                    default=["deepsentipers", "snappfood", "digikala"])
    ap.add_argument("--model", default="m3hrdadfi/albert-fa-base-v2")
    ap.add_argument("--max-train", type=int, default=20000)
    ap.add_argument("--max-test", type=int, default=5000)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model)

    done = set()
    res_path = RESULTS / "transformer_results.csv"
    if res_path.exists():
        done = set(pd.read_csv(res_path).domain)
        print(f"resume: domains already complete: {sorted(done)}", flush=True)

    for domain in args.domains:
        if domain in done:
            print(f"[{domain}] skipped (already complete)", flush=True)
            continue
        try:
            run_domain(domain, args, tok)
        except Exception as exc:                     # keep going on one failure
            print(f"[{domain}] FAILED: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
