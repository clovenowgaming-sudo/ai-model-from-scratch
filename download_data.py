"""Download the training corpora (run inside GitHub Actions, see train.yml).

English: TinyStories train text from HuggingFace (simple, fluent English
stories written for small language models), truncated to --english-max-mb,
plus the TinyStories validation split and Shakespeare's complete works
from Project Gutenberg appended to the same file.

Code: source tarballs of major open-source projects (CPython, Go, Node,
Ruby, Rust, Linux kernel, VS Code, Django, Kubernetes, TypeScript,
Spark, OpenJDK).
Files with source-code extensions are extracted and
concatenated into one text file, capped per repository so every language
is represented. Increase the *_max_mb values for a much larger dataset;
the limits exist so a single GitHub Actions run stays inside its disk
and time budget.

Chat fine-tuning (finetune.py): the Alpaca 52k instruction dataset
(instruction/input/output JSON) from the stanford_alpaca GitHub repo.
"""

import argparse
import os
import tarfile
import urllib.request

TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/"
    "resolve/main/TinyStories-train.txt"
)

TINYSTORIES_VALID_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/"
    "resolve/main/TinyStories-valid.txt"
)

SHAKESPEARE_URL = "https://www.gutenberg.org/files/11125/11125-0.txt"

ALPACA_URL = (
    "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/"
    "main/alpaca_data.json"
)

CODE_REPOS = [
    ("python", "cpython", "main"),
    ("golang", "go", "master"),
    ("nodejs", "node", "main"),
    ("ruby", "ruby", "master"),
    ("rust-lang", "rust", "main"),
    ("torvalds", "linux", "master"),
    ("microsoft", "vscode", "main"),
    ("django", "django", "main"),
    ("kubernetes", "kubernetes", "master"),
    ("microsoft", "TypeScript", "main"),
    ("apache", "spark", "master"),
    ("openjdk", "jdk", "master"),
]

CODE_EXTENSIONS = {
    ".py", ".go", ".js", ".ts", ".tsx", ".jsx", ".mjs", ".c", ".h",
    ".cpp", ".cc", ".cxx", ".hpp", ".java", ".rb", ".php", ".rs",
    ".sh", ".pl", ".lua", ".swift", ".kt", ".scala", ".hs", ".ml",
    ".clj", ".ex", ".exs", ".erl", ".r", ".jl", ".dart", ".vue",
    ".html", ".css", ".scss", ".sql",
}

USER_AGENT = {"User-Agent": "ai-model-from-scratch-downloader/1.0"}


def download_limited(url, dest, max_bytes):
    """Stream a URL to dest, stopping after max_bytes (None = no limit)."""
    req = urllib.request.Request(url, headers=USER_AGENT)
    written = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        while True:
            if max_bytes is not None and written >= max_bytes:
                break
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            if max_bytes is not None:
                chunk = chunk[: max_bytes - written]
            f.write(chunk)
            written += len(chunk)
            if written % (64 * 1024 * 1024) < 1024 * 1024:
                print(f"  {written / 1e6:.0f} MB downloaded ...", flush=True)
    return written


def append_download(url, dest, label):
    """Download url and append it to dest behind a separator header."""
    tmp = dest + ".tmp"
    try:
        n = download_limited(url, tmp, None)
        with open(tmp, "rb") as f:
            data = f.read()
        with open(dest, "ab") as f:
            f.write(f"\n\n===== {label} =====\n".encode("utf-8"))
            f.write(data)
        print(f"appended {label}: {n / 1e6:.1f} MB")
    except Exception as e:  # extra corpora must not kill the run
        print(f"WARNING: appending {label} failed: {e}")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def extract_code(tar_path, out, repo_label, quota_bytes, already_written):
    count = 0
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            total = already_written + out.tell()
            if total >= quota_bytes:
                break
            if not member.isfile() or member.size > 1_000_000:
                continue
            ext = os.path.splitext(member.name)[1].lower()
            if ext not in CODE_EXTENSIONS:
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            text = f.read().decode("utf-8", errors="ignore")
            header = f"\n\n===== FILE: {repo_label} :: {member.name} =====\n"
            out.write((header + text).encode("utf-8", errors="ignore"))
            count += 1
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--english-max-mb", type=float, default=2100)
    ap.add_argument("--code-max-mb", type=float, default=3000)
    ap.add_argument("--skip-english", action="store_true")
    ap.add_argument("--skip-code", action="store_true")
    ap.add_argument("--skip-alpaca", action="store_true",
                    help="skip the Alpaca Q&A dataset used for fine-tuning")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if not args.skip_english:
        dest = os.path.join(args.out_dir, "english.txt")
        print(f"English corpus <- {TINYSTORIES_URL}")
        n = download_limited(dest=dest, url=TINYSTORIES_URL,
                              max_bytes=int(args.english_max_mb * 1e6))
        print(f"english.txt (TinyStories train): {n / 1e6:.1f} MB")
        append_download(TINYSTORIES_VALID_URL, dest, "TinyStories validation")
        append_download(SHAKESPEARE_URL, dest, "Shakespeare complete works")
        print(f"english.txt total: {os.path.getsize(dest) / 1e6:.1f} MB")

    if not args.skip_code:
        code_path = os.path.join(args.out_dir, "code.txt")
        cap = int(args.code_max_mb * 1e6)
        per_repo_base = cap // len(CODE_REPOS)
        tmp_dir = os.path.join(args.out_dir, "tmp_tarballs")
        os.makedirs(tmp_dir, exist_ok=True)
        with open(code_path, "wb") as out:
            for i, (owner, repo, branch) in enumerate(CODE_REPOS):
                # Cumulative quota: after repo i, code.txt may hold up to
                # (i+1) shares. Last repo absorbs the division remainder.
                quota = per_repo_base * (i + 1) if i < len(CODE_REPOS) - 1 else cap
                if out.tell() >= quota:
                    print(f"code cap reached, skipping {owner}/{repo}")
                    continue
                url = (f"https://codeload.github.com/{owner}/{repo}"
                       f"/tar.gz/refs/heads/{branch}")
                tar_path = os.path.join(tmp_dir, f"{repo}.tar.gz")
                print(f"Code corpus <- {url} (quota up to {quota / 1e6:.0f} MB cumulative)")
                try:
                    download_limited(url, tar_path, None)
                    n_files = extract_code(tar_path, out, f"{owner}/{repo}", quota, 0)
                    print(f"  extracted {n_files} source files; code.txt now {out.tell() / 1e6:.1f} MB")
                except Exception as e:  # one dead repo must not kill the run
                    print(f"  WARNING: {owner}/{repo} failed: {e}")
                finally:
                    if os.path.exists(tar_path):
                        os.remove(tar_path)
        print(f"code.txt: {os.path.getsize(code_path) / 1e6:.1f} MB")

    if not args.skip_alpaca:
        dest = os.path.join(args.out_dir, "alpaca.json")
        print(f"Alpaca Q&A dataset <- {ALPACA_URL}")
        try:
            n = download_limited(dest=dest, url=ALPACA_URL, max_bytes=None)
            print(f"alpaca.json: {n / 1e6:.1f} MB")
        except Exception as e:  # fine-tuning can still use qa_data.jsonl
            print(f"WARNING: Alpaca download failed: {e}")


if __name__ == "__main__":
    main()
