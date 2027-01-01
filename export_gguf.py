"""Export a torch checkpoint of our GPT to GGUF (llama.cpp "gpt2" arch).

Our model (model.py) is architecturally a GPT-2: pre-norm LayerNorm
blocks, learned token+position embeddings, fused QKV projection, GELU
MLP, tied LM head. llama.cpp supports exactly that architecture, so
the mapping below follows llama.cpp's own conversion/gpt2.py:

  * Linear weights are NOT transposed: ours are nn.Linear [out, in],
    unlike HF GPT-2's Conv1D [in, out] (which llama.cpp transposes).
    The GGUF writer reverses dimensions in the tensor header, which
    yields the [in, out] ggml dims the loader expects.
  * lm_head is tied to the token embedding, so no separate output tensor
    is written (llama.cpp duplicates token_embd for the output).
  * Our attention projections have no bias; llama.cpp's GPT-2 graph
    requires bias tensors, so zero biases are written for them.
  * Tokenizer: "gpt2" BPE with no merges and only the 256 single-byte
    tokens (in GPT-2's byte-to-unicode alphabet). Unmerged BPE falls
    back to single characters, which reproduces our byte-level encoding.

Requires the `gguf` package (pip install gguf) and torch + numpy.
"""

import argparse
import os

import gguf
import numpy as np
import torch


def bytes_to_unicode():
    """GPT-2 byte-to-unicode alphabet (bytes 0..255 -> printable chars)."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    cs = [chr(x) for x in cs]
    return dict(zip(bs, cs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="torch checkpoint (.pt)")
    ap.add_argument("--out", default="model.gguf")
    ap.add_argument("--name", default="ai-model-from-scratch")
    args = ap.parse_args()

    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    sd = ckpt["model"]
    n_layer, n_embd = cfg["n_layer"], cfg["n_embd"]
    print(f"checkpoint: step={ckpt.get('step')} loss={ckpt.get('loss')} config={cfg}")

    writer = gguf.GGUFWriter(args.out, arch="gpt2")
    writer.add_name(args.name)
    writer.add_block_count(n_layer)
    writer.add_context_length(cfg["block_size"])
    writer.add_embedding_length(n_embd)
    writer.add_feed_forward_length(4 * n_embd)
    writer.add_head_count(cfg["n_head"])
    writer.add_head_count_kv(cfg["n_head"])
    writer.add_layer_norm_eps(1e-5)
    try:
        writer.add_file_type(int(gguf.LlamaFileType.ALL_F32))
    except Exception as e:
        print(f"warning: no file_type written ({e})")

    # Tokenizer: 256 byte tokens, no merges.
    b2u = bytes_to_unicode()
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list([b2u[b] for b in range(256)])
    writer.add_token_types([gguf.TokenType.NORMAL] * 256)
    # llama.cpp requires the merges key to exist, but our tokenization is
    # purely single-byte. This dummy merge of byte 0 with itself can only
    # trigger on text containing two consecutive NUL bytes, i.e. never
    # for normal prompts, so encoding stays byte-by-byte.
    writer.add_token_merges([f"{b2u[0]} {b2u[0]}"])
    writer.add_unk_token_id(0)
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(0)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    def add(name, tensor, transpose=False):
        t = tensor.detach().to("cpu").float()
        if transpose:
            t = t.t()
        arr = np.ascontiguousarray(t.numpy())
        writer.add_tensor(name, arr)

    def bias_or_zero(key, size):
        if key in sd:
            return sd[key]
        return torch.zeros(size)

    add("token_embd.weight", sd["transformer.tok_emb.weight"])
    add("position_embd.weight", sd["transformer.pos_emb.weight"])
    add("output_norm.weight", sd["transformer.ln_f.weight"])
    add("output_norm.bias", sd["transformer.ln_f.bias"])
    # lm_head is tied to token_embd; write output.weight explicitly (same
    # tensor, untransposed like the embedding) so loaders without tied
    # GPT-2 support can still load the file.
    add("output.weight", sd.get("lm_head.weight", sd["transformer.tok_emb.weight"]))

    for i in range(n_layer):
        p = f"transformer.h.{i}"
        g = f"blk.{i}"
        add(f"{g}.attn_norm.weight", sd[f"{p}.ln_1.weight"])
        add(f"{g}.attn_norm.bias", sd[f"{p}.ln_1.bias"])
        add(f"{g}.attn_qkv.weight", sd[f"{p}.attn.c_attn.weight"])
        add(f"{g}.attn_qkv.bias", bias_or_zero(f"{p}.attn.c_attn.bias", 3 * n_embd))
        add(f"{g}.attn_output.weight", sd[f"{p}.attn.c_proj.weight"])
        add(f"{g}.attn_output.bias", bias_or_zero(f"{p}.attn.c_proj.bias", n_embd))
        add(f"{g}.ffn_norm.weight", sd[f"{p}.ln_2.weight"])
        add(f"{g}.ffn_norm.bias", sd[f"{p}.ln_2.bias"])
        add(f"{g}.ffn_up.weight", sd[f"{p}.mlp.c_fc.weight"])
        add(f"{g}.ffn_up.bias", sd[f"{p}.mlp.c_fc.bias"])
        add(f"{g}.ffn_down.weight", sd[f"{p}.mlp.c_proj.weight"])
        add(f"{g}.ffn_down.bias", sd[f"{p}.mlp.c_proj.bias"])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = os.path.getsize(args.out) / 1e6
    print(f"wrote {args.out}: {size_mb:.1f} MB (gpt2 arch, f32)")


if __name__ == "__main__":
    main()
