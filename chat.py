"""Chat with a trained checkpoint.

The prompt format here MUST match finetune.py, which trains the model
on exactly this format:

    <|user|>
    {question}
    <|assistant|>
    {answer}<|endoftext|>

Usage (locally, after downloading a checkpoint artifact):
    python chat.py --checkpoint results/checkpoint.pt --question "What is Python?"
"""

import argparse
import os

import torch

from model import GPT, GPTConfig

END_MARKER = "<|endoftext|>"


def format_prompt(question):
    return f"<|user|>\n{question.strip()}\n<|assistant|>\n".encode("utf-8")


def format_example(instruction, response):
    """Full SFT example bytes plus the prompt length in bytes."""
    prompt = format_prompt(instruction)
    full = prompt + response.strip().encode("utf-8") + END_MARKER.encode("utf-8") + b"\n\n"
    return full, len(prompt)


def clean_generation(text):
    return text.split(END_MARKER)[0].strip()


def load_model(checkpoint_path, device):
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def ask(model, question, max_tokens=200, temperature=0.8, top_k=40,
        repetition_penalty=1.1, device="cpu"):
    prompt = format_prompt(question)
    idx = torch.tensor([list(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_tokens,
                         temperature=temperature, top_k=top_k,
                         repetition_penalty=repetition_penalty)
    generated = bytes(out[0, len(prompt):].tolist()).decode("utf-8", errors="replace")
    return clean_generation(generated)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--out", default="", help="also write the transcript to this file")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(args.checkpoint, device)
    answer = ask(model, args.question, args.max_tokens, args.temperature,
                 args.top_k, repetition_penalty=args.repetition_penalty,
                 device=device)
    transcript = (f"checkpoint: {args.checkpoint} "
                  f"(step {ckpt.get('step')}, loss {ckpt.get('loss')})\n"
                  f"device: {device}\n\n"
                  f"Question: {args.question}\n\n"
                  f"Answer: {answer}\n")
    print(transcript)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(transcript)
        print(f"transcript written to {args.out}")


if __name__ == "__main__":
    main()
