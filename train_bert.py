import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from models.backbone_BERT4Rec import (
    AlphaFuse, Bert4Rec, CF_Guard, DIFSR, LLMEmb, LLMInit, MoRec, RLMRec,
    TedRec, UniSRec, read_stats,
)

MODELS = {
    "BERT4Rec": Bert4Rec, "MoRec": MoRec, "UniSRec": UniSRec, "LLMInit": LLMInit,
    "RLMRec": RLMRec, "AlphaFuse": AlphaFuse, "LLMEmb": LLMEmb,
    "DIF-SR": DIFSR, "TedRec": TedRec, "CF-Guard": CF_Guard,
}


def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ("1", "true", "yes", "on"):
        return True
    if value.lower() in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("Expected True or False")


def normalize_cfr(value):
    names = {s.lower(): s for s in ("BERT4Rec", "GRU4Rec", "SASRec")}
    if value.lower() not in names:
        raise argparse.ArgumentTypeError("CF_model_type must be BERT4Rec, GRU4Rec or SASRec")
    return names[value.lower()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="BERT4Rec, CF-Guard and included baselines")
    p.add_argument("--data", default="games")
    p.add_argument("--split_mode", default="time")
    p.add_argument("--data_root", default="data")
    p.add_argument("--result_root", default="results")
    p.add_argument("--cuda", type=int, default=0, help="Visible GPU index, -1 for CPU")
    p.add_argument("--model_type", default="BERT4Rec", choices=MODELS,
                   type=lambda v: "BERT4Rec" if v.lower() == "bert4rec" else v)
    p.add_argument("--CF_model_type", type=normalize_cfr, default="BERT4Rec")
    p.add_argument("--checkpoint", help="Explicit checkpoint file for --only_eval")
    p.add_argument("--backbone_cache", help="Explicit BERT4Rec ID embedding file for LLMEmb")
    p.add_argument("--random_seed", type=int, default=22)
    p.add_argument("--epoch", type=int, default=500)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--l2_decay", type=float, default=1e-6)
    p.add_argument("--num_heads", type=int, default=1)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--num_layers2", type=int, default=1)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--learn_dim", type=int, default=32)
    p.add_argument("--dropout_rate", type=float, default=0.1)
    p.add_argument("--dropout_rate2", type=float, default=0.5)
    p.add_argument("--neg_ratio", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--temp", type=float, default=1.0, help="CPT softmax temperature")
    p.add_argument("--alpha", type=float, default=5.0)
    p.add_argument("--lambda_cold", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--loss_type", choices=["CE", "infoNCE"], default="infoNCE")
    p.add_argument("--language_model_type", default="qwen3")
    p.add_argument("--ID_embs_init_type", default="normal", choices=["normal", "language_embeddings"])
    p.add_argument("--SR_aligement_type", "--SR_alignment_type", dest="SR_aligement_type",
                   default="gen", choices=["con", "gen"])
    p.add_argument("--null_thres", type=float)
    p.add_argument("--null_dim", type=int, default=64)
    for option in ("whitening", "cover", "only_eval", "strict_item_ids", "item_frequency_flag"):
        p.add_argument("--" + option, type=str2bool, nargs="?", const=True, default=False)
    # Accepted for compatibility with the original scripts.
    p.add_argument("--language_embs_scale", type=float, default=1.0)
    p.add_argument("--num_blocks", type=int, default=2)
    p.add_argument("--lr_delay_rate", type=float, default=0.99)
    p.add_argument("--lr_delay_epoch", type=int, default=100)
    p.add_argument("--kept_dim", type=int)
    p.add_argument("--ID_space", default="singular")
    p.add_argument("--inject_space", default="singular")
    args = p.parse_args(argv)
    for prop in ("batch_size", "num_heads", "num_layers", "num_layers2", "hidden_dim",
                 "learn_dim", "neg_ratio", "temp", "temperature", "lr", "patience"):
        if not math.isfinite(getattr(args, prop)) or getattr(args, prop) <= 0:
            p.error(f"--{prop} must be positive")
    if args.epoch < 1 and not args.only_eval:
        p.error("Use --epoch >= 1 or --only_eval")
    if not 0 <= args.lambda_cold <= 1:
        p.error("--lambda_cold must be in [0, 1]")
    if args.model_type == "CF-Guard" and args.loss_type != "infoNCE":
        p.error("The released CF-Guard objective uses --loss_type infoNCE")
    if args.checkpoint and not args.only_eval:
        p.error("--checkpoint is for loading an existing run. Add --only_eval.")
    if args.backbone_cache and args.model_type != "LLMEmb":
        p.error("--backbone_cache is only used by LLMEmb")
    if args.cover and args.model_type != "AlphaFuse":
        p.error("--cover is an AlphaFuse option")
    return args


class SeqDataset(Dataset):
    def __init__(self, data, exp_type="main_exp", neg_data=None, *, seq_len=10, item_num=None):
        self.exp_type = exp_type
        if exp_type not in ("main_exp", "analysis"):
            raise ValueError(f"Unknown exp_type {exp_type!r}")
        self.max_len = seq_len
        rows, targets, lengths = [], [], []
        truncated = empty_histories = 0
        with open(data, encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                ids = list(map(int, line.split()))
                if ids[-1] < 1 or min(ids) < 0:
                    raise ValueError(f"{data}:{line_no}: invalid negative ID or nonpositive target")
                if item_num is not None and max(ids) > item_num:
                    raise ValueError(f"{data}:{line_no}: item ID exceeds {item_num}")
                hist = ids[:-1]
                if not any(hist):
                    empty_histories += 1
                if len(hist) > seq_len:
                    truncated += 1
                    hist = hist[-seq_len:]
                rows.append([0] * (seq_len - len(hist)) + hist)
                lengths.append(sum(x != 0 for x in hist))
                targets.append(ids[-1])
        if not targets:
            raise ValueError(f"Empty split: {data}")
        if empty_histories:
            print(f"Warning: {data} contains {empty_histories} empty histories. Retaining padded rows.")
        if truncated:
            print(f"{data}: kept the last {seq_len} positions for {truncated} histories")
        self.seq_data = torch.tensor(rows, dtype=torch.long)
        self.next_data = torch.tensor(targets, dtype=torch.long)
        self.len_seq_data = torch.tensor(lengths, dtype=torch.long)

        if self.exp_type == "analysis":
            if neg_data is None:
                raise ValueError("Analysis mode requires a file of negative item IDs.")
            with open(neg_data, encoding="utf-8") as stream:
                negatives = [list(map(int, row.split())) for row in stream if row.strip()]
            if len(negatives) != len(targets) or len({len(row) for row in negatives}) != 1:
                raise ValueError("Expected an equal-length row of negatives for each target.")
            if any(x < 0 or (item_num is not None and x > item_num) for row in negatives for x in row):
                raise ValueError("Negative sample ID outside the catalogue.")
            self.negatives = torch.tensor(negatives, dtype=torch.long)

    def __len__(self):
        return len(self.next_data)

    def __getitem__(self, i):
        row = {"seq": self.seq_data[i], "next": self.next_data[i],
               "len_seq": self.len_seq_data[i], "idx": i}
        if self.exp_type == "analysis":
            row["neg"] = self.negatives[i]
        return row


def metrics_from_order(order, target, cutoffs=(1, 5, 10, 20, 50)):
    """Per-batch sums, with candidates in descending score order."""
    if order.ndim != 2 or order.shape[0] != len(target) or not order.shape[1]:
        raise ValueError("Expected one nonempty ranked row per target")
    hit = order == target[:, None]
    rank = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, np.inf)
    totals = {}
    for k in cutoffs:
        inside = rank <= k
        totals[f"HR@{k}"] = float(inside.sum())
        totals[f"NDCG@{k}"] = float((1.0 / np.log2(1 + rank[inside])).sum())
        totals[f"MRR@{k}"] = float((1.0 / rank[inside]).sum())
    return totals


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    sums, count = {}, 0
    for batch in loader:
        scores = model.predict(batch["seq"].to(device))
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite prediction scores")
        width = scores.size(1)
        if model.real_only:
            scores[:, 0] = -torch.inf
            width -= 1
        order = scores.topk(min(100, width), dim=1, sorted=True).indices.cpu().numpy()
        total = metrics_from_order(order, batch["next"].cpu().numpy())
        for name, value in total.items():
            sums[name] = sums.get(name, 0.0) + value
        count += len(order)
    if not count:
        raise ValueError("No evaluation examples")
    result = {k: v / count for k, v in sums.items()}
    for metric in ("HR", "NDCG", "MRR"):
        keys = [f"{metric}@{k}" for k in (5, 10, 20, 50)]
        print("  ".join(keys))
        print("  ".join(f"{result[k]:.6f}" for k in keys))
    return result


def batch_loss(model, seq, target, args):
    if args.model_type == "CF-Guard":
        return model.calculate_total_loss(seq, target, args.neg_ratio, args.temperature)
    if args.loss_type == "CE":
        loss = model.calculate_ce_loss(seq, target)
    else:
        loss = model.calculate_infonce_loss(seq, target, args.neg_ratio, args.temperature)
    if args.model_type == "RLMRec":
        fn = model.reconstruct_con_loss if args.SR_aligement_type == "con" else model.reconstruct_gen_loss
        loss = loss + args.beta * fn()
    if args.model_type == "LLMEmb":
        loss = loss + 1e-2 * model.pointwise_loss()
    return loss


def run_paths(args):
    base = Path(args.result_root) / args.split_mode / args.data
    # Separate seeds and training configurations, including CPT parameters.
    runtime = {"cuda", "data_root", "result_root", "checkpoint", "only_eval", "epoch", "patience"}
    config = {k: v for k, v in vars(args).items() if k not in runtime}
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    prefix = f"BERT4Rec_{args.model_type}_rs{args.random_seed}_{digest}"
    run = base / prefix
    cache_keys = ("random_seed", "hidden_dim", "num_layers", "num_heads", "dropout_rate",
                  "lr", "l2_decay", "strict_item_ids", "ID_embs_init_type", "language_model_type",
                  "loss_type", "temperature", "neg_ratio", "batch_size")
    cache_id = hashlib.sha256(json.dumps([config[k] for k in cache_keys]).encode()).hexdigest()[:12]
    cache = base / "backbone_cache" / f"BERT4Rec_rs{args.random_seed}_{cache_id}.pkl"
    return run, cache


def main(argv=None):
    args = parse_args(argv)
    if args.cuda >= 0 and torch.cuda.is_available():
        if args.cuda >= torch.cuda.device_count():
            raise ValueError(f"GPU {args.cuda} is not visible. Choose a visible index or --cuda -1")
        device = torch.device(f"cuda:{args.cuda}")
    else:
        device = torch.device("cpu")
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.random_seed)
    torch.backends.cudnn.deterministic = True

    directory = Path(args.data_root) / args.split_mode / args.data
    run, cache = run_paths(args)
    checkpoint = Path(args.checkpoint) if args.checkpoint else run / "best.pth"
    if args.only_eval and not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Pass --checkpoint if needed.")
    if args.backbone_cache and not Path(args.backbone_cache).is_file():
        raise FileNotFoundError(args.backbone_cache)
    cfg = dict(vars(args), language_embs_path=str(directory),
               backbone_cache=args.backbone_cache or str(cache))
    print(cfg)
    print("Device:", device, "Run:", run)
    seq_len, item_num = read_stats(directory)

    def loader(split):
        ds = SeqDataset(directory / f"data_{split}.txt", seq_len=seq_len, item_num=item_num)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=(split == "train"))

    test = loader("test")
    if not args.only_eval:
        train, valid = loader("train"), loader("valid")
    model = MODELS[args.model_type](device, **cfg).to(device)
    run.mkdir(parents=True, exist_ok=True)
    best, best_epoch = -math.inf, None
    if not args.only_eval:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-8,
                                     weight_decay=args.l2_decay)
        for epoch in range(args.epoch):
            model.train()
            total_loss, n = 0.0, 0
            for step, batch in enumerate(train, 1):
                seq, target = batch["seq"].to(device), batch["next"].to(device)
                optimizer.zero_grad()
                loss = batch_loss(model, seq, target, args)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(seq)
                n += len(seq)
            print(f"loss in epoch {epoch} iteration {step}: {total_loss / n:.9g}")
            if (epoch + 1) % 50 == 0:
                # Retain the original train-split pass and its RNG use.
                with torch.no_grad():
                    for batch in train:
                        model.predict(batch["seq"].to(device))
            print("-------------------------- EVALUATE PHRASE --------------------------")
            score = evaluate(model, valid, device)["NDCG@10"]
            if score > best:
                best, best_epoch = score, epoch
                tmp = run / f"best.{os.getpid()}.tmp"
                try:
                    torch.save(model.state_dict(), tmp)
                    os.replace(tmp, checkpoint)
                finally:
                    tmp.unlink(missing_ok=True)
                print("best NDCG@10 is updated to", best, "at epoch", epoch)
            elif epoch - best_epoch >= args.patience:
                break

    # Only load local files from trusted training runs.
    import inspect
    flags = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    state = torch.load(checkpoint, map_location="cpu", **flags)
    model.load_state_dict(state, strict=True)
    del state
    model.eval()
    print("-------------------------- TEST RESULTS --------------------------")
    metrics = evaluate(model, test, device)
    export = (cache if args.model_type == "BERT4Rec" and not args.only_eval
              else run / ("eval_embeddings.pkl" if args.only_eval else "embeddings.pkl"))
    with torch.no_grad():
        model.save_item_embeddings(export)
    meta = {"config": cfg, "checkpoint": str(checkpoint), "export": str(export),
            "best_epoch_zero_based": best_epoch, "metrics": metrics}
    out = run / ("eval_metrics.json" if args.only_eval else "metrics.json")
    out.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Metrics:", out)
    print("Done.")
    return metrics


if __name__ == "__main__":
    main()
