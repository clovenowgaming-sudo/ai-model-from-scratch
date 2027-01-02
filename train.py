"""Train the from-scratch GPT on English + code bytes. Runs in GitHub
Actions (see .github/workflows/train.yml); can also run anywhere with
PyTorch installed.

Corpus files are memory-mapped from disk, so multi-GB corpora do not
need to fit in RAM. Each step samples random chunks proportional to
corpus size; the last 1% of every file is held out as validation.

Examples:
  # Fresh pretraining (defaults match the Actions workflow)
  python train.py --steps 3000 --batch-size 16 --block-size 384

  # Continue older weights for another run (larger dataset / more steps)
  python train.py --init-from results/checkpoint.pt --steps 3000 ...
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict

import numpy as np
import torch

from model import GPT, GPTConfig

PROMPTS = [
    ("english", b"Once upon a time, there was a little"),
    ("python", b"def fibonacci(n):\n    # return the nth fibonacci number\n"),
    ("go", b'package main\n\nimport "fmt"\n\nfunc main() {\n    fmt.Println('),
    ("javascript", b"function greet(name) {\n  return `Hello, ${name}!`;\n}\n\nconsole.log("),
]


def corpus_segments(paths, block_size):
    """Split each corpus file into (train, val) memmap segments."""
    train_segs, val_segs = [], []
    for path in paths:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            print(f"WARNING: {path} missing/empty, skipping")
            continue
        arr = np.memmap(path, dtype=np.uint8, mode="r")
        if len(arr) <= block_size + 2:
            print(f"WARNING: {path} too small ({len(arr)} bytes), skipping")
            continue
        split = int(0.99 * len(arr))
        train_segs.append((arr, 0, split))
        val_segs.append((arr, split, len(arr) - split))
        print(f"{path}: {len(arr) / 1e6:.1f} MB")
    return train_segs, val_segs


def total_len(segments):
    return sum(s[2] for s in segments)


def get_batch(segments, block_size, batch_size, device, rng):
    weights = [s[2] for s in segments]
    x = np.empty((batch_size, block_size), dtype=np.int64)
    y = np.empty((batch_size, block_size), dtype=np.int64)
    for i in range(batch_size):
        arr, start, length = rng.choices(segments, weights=weights)[0]
        off = start + rng.randrange(0, length - block_size - 1)
        x[i] = arr[off:off + block_size]
        y[i] = arr[off + 1:off + 1 + block_size]
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def evaluate(model, segments, block_size, batch_size, device, batches=10):
    if total_len(segments) <= block_size + 1:
        return None
    model.eval()
    losses = []
    rng = random.Random(1234)
    for _ in range(batches):
        x, y = get_batch(segments, block_size, batch_size, device, rng)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def lr_at(step, warmup, steps, peak_lr):
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/checkpoint.pt")
    ap.add_argument("--metrics-out", default="results/metrics.json")
    ap.add_argument("--samples-out", default="results/samples.txt")
    ap.add_argument("--init-from", default="", help="checkpoint to initialise weights from")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=384)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-embd", type=int, default=384)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-interval", type=int, default=25)
    ap.add_argument("--eval-interval", type=int, default=500)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count() or 1)
    print(f"device={device} threads={torch.get_num_threads()}")

    paths = [os.path.join(args.data_dir, "english.txt"),
             os.path.join(args.data_dir, "code.txt")]
    sizes = {p: (os.path.getsize(p) if os.path.exists(p) else 0) for p in paths}
    train_segs, val_segs = corpus_segments(paths, args.block_size)
    if not train_segs:
        raise SystemExit("no usable training data - run download_data.py first")
    print(f"train bytes: {total_len(train_segs)}  val bytes: {total_len(val_segs)}")

    config = GPTConfig(block_size=args.block_size, n_layer=args.n_layer,
                       n_head=args.n_head, n_embd=args.n_embd)
    model = GPT(config).to(device)
    print(f"parameters: {model.num_parameters() / 1e6:.2f}M  config={asdict(config)}")

    if args.init_from:
        try:
            ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        except Exception:
            ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        old_cfg = ckpt.get("config") or {}
        if old_cfg.get("n_embd") not in (None, config.n_embd):
            raise SystemExit(
                f"checkpoint n_embd={old_cfg.get('n_embd')} != target "
                f"n_embd={config.n_embd}; width expansion is not supported")
        sd = ckpt["model"]
        old_n_layer = int(old_cfg.get("n_layer", 0) or 0)
        if old_n_layer <= 0:
            idxs = [int(k.split(".")[2]) for k in sd if k.startswith("transformer.h.")]
            old_n_layer = (max(idxs) + 1) if idxs else config.n_layer
        old_pos = sd["transformer.pos_emb.weight"]
        if config.n_layer > old_n_layer or config.block_size > old_pos.shape[0]:
            # Expansion: new blocks copy the last trained block but with
            # zeroed residual projections, so each new block is an exact
            # identity at init and the loaded function is preserved.
            # Positional rows beyond the old block size start as copies
            # of the last trained row.
            expanded = dict(sd)
            last_prefix = f"transformer.h.{old_n_layer - 1}."
            for i in range(old_n_layer, config.n_layer):
                new_prefix = f"transformer.h.{i}."
                for k, v in sd.items():
                    if k.startswith(last_prefix):
                        expanded[new_prefix + k[len(last_prefix):]] = v.clone()
                expanded[f"{new_prefix}attn.c_proj.weight"].zero_()
                expanded[f"{new_prefix}mlp.c_proj.weight"].zero_()
                bias_key = f"{new_prefix}mlp.c_proj.bias"
                if bias_key in expanded:
                    expanded[bias_key].zero_()
            if config.block_size > old_pos.shape[0]:
                new_pos = old_pos.new_zeros((config.block_size, config.n_embd))
                new_pos[:old_pos.shape[0]] = old_pos
                new_pos[old_pos.shape[0]:] = old_pos[-1]
                expanded["transformer.pos_emb.weight"] = new_pos
            model.load_state_dict(expanded)
            print(f"expanded depth {old_n_layer} -> {config.n_layer}, "
                  f"block {old_pos.shape[0]} -> {config.block_size} "
                  f"from {args.init_from} (previous step {ckpt.get('step')}, "
                  f"loss {ckpt.get('loss')}); new blocks are identity-initialised")
        else:
            model.load_state_dict(sd)
            print(f"initialised weights from {args.init_from} "
                  f"(previous step {ckpt.get('step')}, loss {ckpt.get('loss')})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(0.9, 0.95), weight_decay=0.1)
    warmup = min(100, max(1, args.steps // 10))
    rng = random.Random(args.seed)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    first_loss, final_loss, best_val = None, None, None
    t0 = time.time()
    tokens_seen = 0
    for step in range(args.steps):
        lr = lr_at(step, warmup, args.steps, args.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr
        x, y = get_batch(train_segs, args.block_size, args.batch_size, device, rng)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tokens_seen += args.batch_size * args.block_size
        if first_loss is None:
            first_loss = loss.item()
        final_loss = loss.item()

        if step % args.log_interval == 0 or step == args.steps - 1:
            elapsed = time.time() - t0
            per_step = elapsed / (step + 1)
            eta = per_step * (args.steps - step - 1)
            print(f"step {step:6d}/{args.steps} loss {loss.item():.4f} "
                  f"lr {lr:.2e} elapsed {elapsed:.0f}s eta {eta:.0f}s "
                  f"tokens/s {tokens_seen / max(elapsed, 1e-9):.0f}", flush=True)
        if step > 0 and step % args.eval_interval == 0:
            val = evaluate(model, val_segs, args.block_size, args.batch_size, device)
            if val is not None:
                best_val = val if best_val is None else min(best_val, val)
                print(f"  step {step}: val loss {val:.4f}", flush=True)
            torch.save({"config": asdict(config), "model": model.state_dict(),
                        "step": step, "loss": loss.item()}, args.out)

    final_val = evaluate(model, val_segs, args.block_size, args.batch_size, device)
    if final_val is not None:
        best_val = final_val if best_val is None else min(best_val, final_val)
    elapsed = time.time() - t0
    torch.save({"config": asdict(config), "model": model.state_dict(),
                "step": args.steps, "loss": final_loss}, args.out)
    print(f"saved checkpoint -> {args.out}")

    # Sample generations for each language prompt.
    lines = []
    for label, prompt in PROMPTS:
        torch.manual_seed(1234 + len(label))
        idx = torch.tensor([list(prompt)], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=300, temperature=0.8, top_k=40)
        text = bytes(out[0].tolist()).decode("utf-8", errors="replace")
        lines.append(f"\n===== prompt ({label}) =====\n{prompt.decode('utf-8', 'replace')}\n----- generation -----\n{text}\n")
        print(f"generated sample for {label}")
    samples_text = "".join(lines)
    os.makedirs(os.path.dirname(args.samples_out) or ".", exist_ok=True)
    with open(args.samples_out, "w", encoding="utf-8") as f:
        f.write(samples_text)

    metrics = {
        "config": asdict(config),
        "parameters": model.num_parameters(),
        "steps": args.steps,
        "tokens_seen": tokens_seen,
        "lr_peak": args.lr,
        "first_loss": first_loss,
        "final_train_loss": final_loss,
        "final_val_loss": final_val,
        "best_val_loss": best_val,
        "best_val_perplexity_bytes": math.exp(best_val) if best_val else None,
        "corpus_bytes": sizes,
        "train_bytes": total_len(train_segs),
        "val_bytes": total_len(val_segs),
        "elapsed_seconds": round(elapsed, 1),
        "seconds_per_step": round(elapsed / max(1, args.steps), 3),
        "tokens_per_second": round(tokens_seen / max(elapsed, 1e-9), 1),
        "device": device,
        "init_from": args.init_from or None,
    }
    os.makedirs(os.path.dirname(args.metrics_out) or ".", exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
