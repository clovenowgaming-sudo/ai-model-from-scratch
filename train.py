"""Train the from-scratch GPT on English + code bytes. Runs in GitHub
Actions (see .github/workflows/train.yml); can also run anywhere with
PyTorch installed.

Examples:
  # Fresh training (defaults match the Actions workflow)
  python train.py --steps 1800 --batch-size 16 --block-size 192

  # Continue older weights for another run (larger dataset / more steps)
  python train.py --init-from results/checkpoint.pt --steps 5000 ...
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


def load_corpus(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        print(f"WARNING: {path} missing/empty, treating as empty corpus")
        return b""
    with open(path, "rb") as f:
        return f.read()


def split_corpus(data):
    n = int(0.99 * len(data))
    return data[:n], data[n:]


def get_batch(data, block_size, batch_size, device, rng):
    ix = [rng.randrange(0, len(data) - block_size - 1) for _ in range(batch_size)]
    x = np.stack([np.frombuffer(data[i:i + block_size], dtype=np.uint8) for i in ix])
    y = np.stack([np.frombuffer(data[i + 1:i + 1 + block_size], dtype=np.uint8) for i in ix])
    return (torch.from_numpy(x.astype(np.int64)).to(device),
            torch.from_numpy(y.astype(np.int64)).to(device))


@torch.no_grad()
def evaluate(model, data, block_size, batch_size, device, batches=10):
    model.eval()
    losses = []
    rng = random.Random(1234)
    for _ in range(batches):
        x, y = get_batch(data, block_size, batch_size, device, rng)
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
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=192)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-interval", type=int, default=25)
    ap.add_argument("--eval-interval", type=int, default=300)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count() or 1)
    print(f"device={device} threads={torch.get_num_threads()}")

    english = load_corpus(os.path.join(args.data_dir, "english.txt"))
    code = load_corpus(os.path.join(args.data_dir, "code.txt"))
    if not english and not code:
        raise SystemExit("no training data found - run download_data.py first")
    eng_tr, eng_val = split_corpus(english)
    code_tr, code_val = split_corpus(code)
    train_data = eng_tr + b"\n\n" + code_tr
    val_data = eng_val + b"\n\n" + code_val
    print(f"train bytes: english={len(eng_tr)} code={len(code_tr)} "
          f"| val bytes: english={len(eng_val)} code={len(code_val)}")

    config = GPTConfig(block_size=args.block_size, n_layer=args.n_layer,
                       n_head=args.n_head, n_embd=args.n_embd)
    model = GPT(config).to(device)
    print(f"parameters: {model.num_parameters() / 1e6:.2f}M  config={asdict(config)}")

    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device)
        model.load_state_dict(ckpt["model"])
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
        x, y = get_batch(train_data, args.block_size, args.batch_size, device, rng)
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
            print(f"step {step:6d}/{args.steps} loss {loss.item():.4f} "
                  f"lr {lr:.2e} elapsed {elapsed:.0f}s "
                  f"tokens/s {tokens_seen / max(elapsed, 1e-9):.0f}", flush=True)
        if step > 0 and step % args.eval_interval == 0:
            val = evaluate(model, val_data, args.block_size, args.batch_size, device)
            best_val = val if best_val is None else min(best_val, val)
            print(f"  step {step}: val loss {val:.4f}", flush=True)
            torch.save({"config": asdict(config), "model": model.state_dict(),
                        "step": step, "loss": loss.item()}, args.out)

    final_val = evaluate(model, val_data, args.block_size, args.batch_size, device)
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
        "english_bytes": len(english),
        "code_bytes": len(code),
        "elapsed_seconds": round(elapsed, 1),
        "device": device,
        "init_from": args.init_from or None,
    }
    os.makedirs(os.path.dirname(args.metrics_out) or ".", exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
