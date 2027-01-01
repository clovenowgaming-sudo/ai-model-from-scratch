"""Run our AI model from .bin/.pt checkpoints or .gguf files, with
inference-time "thinking" modes.

Thinking mode scales the amount of inference compute (this model has
no trained chain-of-thought format, so deeper modes use sampling +
selection instead of a scratchpad):

  low   1 candidate,  greedy-leaning sampling        (fast, direct)
  med   3 candidates, pick the best-scoring answer
  high  7 candidates, pick the best-scoring answer
  max   15 candidates, pick the best-scoring answer  (slowest, most reliable)

For torch checkpoints (.bin/.pt) candidates are scored by their mean
log-probability under the model; for .gguf models (llama.cpp) the most
frequent sampled answer wins (self-consistency vote).

Examples:
  python runner.py --model checkpoint_ft.pt --thinking high --question "What is Python?"
  python runner.py --model model.gguf --thinking max --question "Apa itu Git?"
  python chat.py --checkpoint checkpoint_ft.pt --question "What is Python?"   # direct chat
"""

import argparse
import os
from collections import Counter

import torch
import torch.nn.functional as F

from chat import clean_generation, format_prompt, load_model

THINKING_MODES = {
    "low": dict(samples=1, temperature=0.5, max_tokens=120),
    "med": dict(samples=3, temperature=0.7, max_tokens=160),
    "high": dict(samples=7, temperature=0.8, max_tokens=200),
    "max": dict(samples=15, temperature=0.9, max_tokens=256),
}


@torch.no_grad()
def score_answer(model, prompt_bytes, answer_text, device):
    """Mean per-token log-probability of the answer given the prompt."""
    ans = answer_text.encode("utf-8")
    if not ans:
        return float("-inf")
    full = list(prompt_bytes + ans)
    block = model.config.block_size
    if len(full) > block:
        full = full[-block:]
    prompt_part = max(0, len(full) - len(ans))
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    logits, _ = model(x)
    logp = F.log_softmax(logits[0], dim=-1)
    targets = torch.tensor(full[1:], dtype=torch.long, device=device)
    token_logp = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
    # target at position j predicts token j+1; keep answer tokens only.
    keep = [j for j in range(len(token_logp)) if j + 1 >= prompt_part]
    if not keep:
        return float("-inf")
    return float(token_logp[keep].mean().item())


def ask_torch(model, question, samples, temperature, max_tokens, seed, device):
    from chat import ask
    prompt = format_prompt(question)
    candidates = []
    for i in range(samples):
        torch.manual_seed(seed + 1000 * i)
        text = ask(model, question, max_tokens=max_tokens,
                   temperature=temperature, top_k=40,
                   repetition_penalty=1.1, device=device)
        score = score_answer(model, prompt, text, device)
        candidates.append((score, text))
    best_score, best_text = max(candidates, key=lambda c: c[0])
    return best_text, candidates


def ask_gguf(model_path, question, samples, temperature, max_tokens):
    try:
        from llama_cpp import Llama
    except ImportError as e:
        raise SystemExit(
            "GGUF support needs the llama-cpp-python package:\n"
            "  pip install llama-cpp-python\n"
            f"(import failed: {e})"
        )
    llm = Llama(model_path=model_path,
                verbose=bool(os.environ.get("LLAMA_VERBOSE")))
    prompt = format_prompt(question).decode("utf-8")
    candidates = []
    for _ in range(samples):
        out = llm(prompt, max_tokens=max_tokens, temperature=temperature,
                  top_k=40, repeat_penalty=1.1, stop=["<|endoftext|>"])
        text = clean_generation(out["choices"][0]["text"])
        candidates.append(text)
    counts = Counter(candidates)
    best_count = max(counts.values())
    best_text = next(t for t in candidates if counts[t] == best_count)
    scored = [(float(counts[t]), t) for t in candidates]
    return best_text, scored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="checkpoint .bin/.pt/.pth or GGUF .gguf file")
    ap.add_argument("--question", required=True)
    ap.add_argument("--thinking", default="med",
                    choices=list(THINKING_MODES))
    ap.add_argument("--samples", type=int, default=None,
                    help="override candidate count of the thinking mode")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = dict(THINKING_MODES[args.thinking])
    if args.samples is not None:
        cfg["samples"] = args.samples
    if args.temperature is not None:
        cfg["temperature"] = args.temperature
    if args.max_tokens is not None:
        cfg["max_tokens"] = args.max_tokens

    ext = os.path.splitext(args.model)[1].lower()
    if ext == ".gguf":
        kind = "gguf"
        answer, candidates = ask_gguf(args.model, args.question, cfg["samples"],
                                      cfg["temperature"], cfg["max_tokens"])
        score_label = "votes"
    elif ext in (".bin", ".pt", ".pth", ".ckpt"):
        kind = "torch"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ckpt = load_model(args.model, device)
        answer, candidates = ask_torch(model, args.question, cfg["samples"],
                                       cfg["temperature"], cfg["max_tokens"],
                                       args.seed, device)
        score_label = "avg_logprob"
    else:
        raise SystemExit(
            f"unsupported model extension '{ext}': use a torch checkpoint "
            "(.bin/.pt) or a GGUF (.gguf) file")

    lines = [f"model: {args.model} ({kind})",
             f"thinking: {args.thinking} (samples={cfg['samples']}, "
             f"temperature={cfg['temperature']}, max_tokens={cfg['max_tokens']})",
             "", f"Question: {args.question}", "",
             "candidates:"]
    for i, (score, text) in enumerate(candidates):
        preview = text.replace("\n", "\\n")[:120]
        lines.append(f"  [{i}] {score_label}={score:.3f}: {preview}")
    lines += ["", f"Answer: {answer}"]
    transcript = "\n".join(lines) + "\n"
    print(transcript)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(transcript)
        print(f"transcript written to {args.out}")


if __name__ == "__main__":
    main()
