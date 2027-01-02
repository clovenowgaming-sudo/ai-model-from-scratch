"""Fine-tune a pretrained checkpoint into a chat model (SFT).

Loss is applied ONLY to the assistant's answer tokens (the prompt is
masked with -100), so the model learns to answer questions in the
chat format defined in chat.py instead of just continuing text.

Data:
  - Alpaca 52k Q&A (data/alpaca.json, downloaded by download_data.py)
  - Curated Indonesian/English/programming Q&A (qa_data.jsonl in this
    repo), repeated --curated-repeat times because it is small but
    covers the languages/topics we care most about.

Example:
  python finetune.py --checkpoint pretrain/checkpoint.pt \
      --out results_finetune/checkpoint_ft.pt --steps 400 --lr 5e-4
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from chat import END_MARKER, ask, format_example, load_model
from model import GPT, GPTConfig

TEST_QUESTIONS = [
    "What is Python?",
    "Apa itu kecerdasan buatan?",
    "How do you commit code with Git?",
    "Buat fungsi Python untuk menghitung faktorial.",
    "What is the capital of France?",
    "Write a JavaScript function that returns the largest number in an array.",
]


def load_records(path, kind):
    """Return list of (instruction, response) from a json/jsonl file."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        print(f"WARNING: {path} missing/empty, skipped")
        return []
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    out = []
    for r in rows:
        instruction = (r.get("instruction") or r.get("question") or "").strip()
        response = (r.get("output") or r.get("response") or r.get("answer") or "").strip()
        context = (r.get("input") or r.get("context") or "").strip()
        if not instruction or not response:
            continue
        if context:
            instruction = f"{instruction}\n\nContext:\n{context}"
        out.append((instruction, response))
    print(f"{kind}: loaded {len(out)} records from {path}")
    return out


def encode_example(instruction, response, block_size):
    """Return (input_ids, labels) padded to block_size, or None if unusable."""
    full, prompt_len = format_example(instruction, response)
    seq = list(full[:block_size])
    if len(seq) <= prompt_len:
        return None  # no answer token fits in the context window
    x = np.zeros(block_size, dtype=np.int64)
    y = np.full(block_size, -100, dtype=np.int64)
    x[:len(seq)] = seq
    for pos in range(block_size - 1):
        if pos + 1 >= prompt_len and pos + 1 < len(seq):
            y[pos] = seq[pos + 1]
    return x, y


def lr_at(step, warmup, steps, peak_lr):
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


CODE_MARKERS = ("```", "def ", "function ", "class ", "import ",
                "SELECT ", "return ", "console.log", "print(")


def is_coding(instruction, response):
    text = instruction + " " + response
    return any(marker in text for marker in CODE_MARKERS)


def augment_curated(records):
    """Add surface variants (no punctuation, lowercase) of curated Q&A.

    The byte-level model memorises exact phrasings, so teaching the same
    answer under these variants makes chat robust to casing/punctuation
    differences without changing the answer content.
    """
    out = []
    for instruction, response in records:
        stripped = instruction.strip().rstrip("?.!").strip()
        lowered = instruction.lower()
        lowered_stripped = lowered.strip().rstrip("?.!").strip()
        seen = []
        for variant in (instruction, stripped, lowered, lowered_stripped):
            if variant and variant not in seen:
                seen.append(variant)
                out.append((variant, response))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="pretrained checkpoint.pt")
    ap.add_argument("--out", default="results_finetune/checkpoint_ft.pt")
    ap.add_argument("--metrics-out", default="results_finetune/finetune_metrics.json")
    ap.add_argument("--samples-out", default="results_finetune/chat_samples.txt")
    ap.add_argument("--alpaca-file", default="data/alpaca.json")
    ap.add_argument("--curated-file", default="qa_data.jsonl")
    ap.add_argument("--curated-repeat", type=int, default=30)
    ap.add_argument("--coding-repeat", type=int, default=1,
                    help="oversample coding-related Alpaca records by this factor")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count() or 1)

    model, src = load_model(args.checkpoint, device)
    model.train()
    block = model.config.block_size
    print(f"loaded {args.checkpoint} (step {src.get('step')}, loss {src.get('loss')}) "
          f"params={model.num_parameters() / 1e6:.2f}M block={block}")

    records = load_records(args.alpaca_file, "alpaca")
    curated_raw = load_records(args.curated_file, "curated")
    curated = augment_curated(curated_raw)
    print(f"curated augmented: {len(curated_raw)} -> {len(curated)} variants")
    coding_records = [r for r in records if is_coding(*r)]
    if args.coding_repeat > 1 and coding_records:
        records += coding_records * (args.coding_repeat - 1)
        print(f"coding oversample: {len(coding_records)} records "
              f"x{args.coding_repeat}")
    records += curated * max(1, args.curated_repeat)
    rng.shuffle(records)

    encoded = []
    for ins, resp in records:
        ex = encode_example(ins, resp, block)
        if ex is not None:
            encoded.append(ex)
    if not encoded:
        raise SystemExit("no usable fine-tuning examples (all longer than block_size?)")
    print(f"usable examples: {len(encoded)} of {len(records)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(0.9, 0.95), weight_decay=0.0)
    warmup = min(20, max(1, args.steps // 20))
    first_loss = final_loss = None
    t0 = time.time()
    for step in range(args.steps):
        for g in optimizer.param_groups:
            g["lr"] = lr_at(step, warmup, args.steps, args.lr)
        batch = [encoded[rng.randrange(len(encoded))] for _ in range(args.batch_size)]
        x = torch.tensor(np.stack([b[0] for b in batch]), device=device)
        y = torch.tensor(np.stack([b[1] for b in batch]), device=device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if first_loss is None:
            first_loss = loss.item()
        final_loss = loss.item()
        if step % 25 == 0 or step == args.steps - 1:
            print(f"step {step:5d}/{args.steps} loss {loss.item():.4f} "
                  f"elapsed {time.time() - t0:.0f}s", flush=True)

    from dataclasses import asdict
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"config": asdict(model.config), "model": model.state_dict(),
                "step": args.steps, "loss": final_loss}, args.out)
    print(f"saved fine-tuned checkpoint -> {args.out}")

    lines = []
    for q in TEST_QUESTIONS:
        torch.manual_seed(7)
        answer = ask(model, q, max_tokens=180, temperature=0.5, top_k=40, device=device)
        lines.append(f"\nQuestion: {q}\nAnswer: {answer}\n")
    samples = "".join(lines)
    os.makedirs(os.path.dirname(args.samples_out) or ".", exist_ok=True)
    with open(args.samples_out, "w", encoding="utf-8") as f:
        f.write(samples)

    metrics = {
        "source_checkpoint": args.checkpoint,
        "source_step": src.get("step"),
        "source_loss": src.get("loss"),
        "config": asdict(model.config),
        "parameters": model.num_parameters(),
        "alpaca_records": len(load_records(args.alpaca_file, "alpaca (recount)"))
        if os.path.exists(args.alpaca_file) else 0,
        "curated_raw_records": len(curated_raw),
        "curated_records": len(curated),
        "curated_repeat": args.curated_repeat,
        "coding_records": len(coding_records),
        "coding_repeat": args.coding_repeat,
        "usable_examples": len(encoded),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr_peak": args.lr,
        "first_loss": first_loss,
        "final_loss": final_loss,
        "elapsed_seconds": round(time.time() - t0, 1),
        "device": device,
    }
    os.makedirs(os.path.dirname(args.metrics_out) or ".", exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
