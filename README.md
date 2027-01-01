# AI Model From Scratch

Model GPT kecil yang ditulis **dari nol** pakai Python + PyTorch — semua
komponen (token embedding, positional embedding, causal multi-head
self-attention, MLP, layer norm, LM head dengan weight tying) diimplementasikan
manual di `model.py`, tanpa bobot pretrained apa pun.

Tokenisasinya **byte-level (vocab 256)**: setiap byte UTF-8 adalah satu token,
jadi satu model yang sama bisa membaca teks Inggris maupun source code semua
bahasa pemrograman.

> Repo ini dibuat dari perangkat Android (Termux). Semua pekerjaan berat —
> instalasi environment, download dataset, dan training — dijalankan di
> **GitHub Actions**, bukan di perangkat lokal.

## Dataset

`download_data.py` (dijalankan otomatis oleh workflow) mengunduh:

- **Inggris:** TinyStories train dari HuggingFace — cerita berbahasa Inggris
  sederhana yang memang dibuat untuk melatih language model kecil.
- **Code multi-bahasa:** tarball source repo publik CPython (Python/C),
  Go (Go), Node (JavaScript/C++), Ruby (Ruby/C), dan Rust (Rust) dari
  GitHub. File dengan ekstensi source-code (`.py .go .js .ts .c .cpp .java
  .rb .rs .php .swift .kt ...`) digabungkan per repo dengan cap ukuran
  per-repo, supaya semua bahasa terwakili.

Cap default per run (48 MB Inggris + 48 MB code) bisa dinaikkan lewat input
workflow `english_max_mb` / `code_max_mb` — misalnya `2000` untuk mendekati
dataset penuh TinyStories (~2,1 GB) plus code sebesar itu. Batasnya adalah
disk/timeout runner GitHub Actions, bukan kodenya.

## Training di GitHub Actions

Workflow `Train AI Model` (`.github/workflows/train.yml`) bersifat manual
(`workflow_dispatch`). Jalankan dari tab Actions, atau:

```bash
gh workflow run train.yml \
  -f steps=1800 -f batch_size=16 -f block_size=192 \
  -f n_layer=4 -f n_embd=256 -f lr=0.002 \
  -f english_max_mb=48 -f code_max_mb=48
```

Workflow akan:

1. Install Python 3.11 + PyTorch CPU + NumPy.
2. Download dataset Inggris + code.
3. Train model dari nol (`train.py`), log loss tiap 25 step dan val loss
   berkala (1% terakhir tiap corpus dijadikan data validasi).
4. Upload artifact `trained-model` berisi `checkpoint.pt`, `metrics.json`,
   `samples.txt`, dan `training.log` ke run tersebut.
5. Commit `results/metrics.json`, `results/samples.txt`, dan
   `results/training.log` kembali ke repo sebagai bukti hasil run.

Generate lokal (setelah download artifact):

```bash
pip install torch numpy
python - <<'PY'
import torch
from model import GPT, GPTConfig
ckpt = torch.load("results/checkpoint.pt", map_location="cpu")
model = GPT(GPTConfig(**ckpt["config"])); model.load_state_dict(ckpt["model"]); model.eval()
prompt = b"Once upon a time, there was a little"
idx = torch.tensor([list(prompt)])
out = model.generate(idx, max_new_tokens=200, temperature=0.8, top_k=40)
print(bytes(out[0].tolist()).decode("utf-8", "replace"))
PY
```

## Skala lebih besar / jujur soal kemampuan

Model default workflow (~3,4 juta parameter, context 192 byte) adalah model
demo yang bisa selesai ditrain di CPU runner GitHub Actions dalam waktu
puluhan menit. Hasilnya terukur dari `results/metrics.json` (loss awal →
loss akhir) dan contoh generasi di `results/samples.txt` — generasi akan
menyerupai gaya datanya (cerita Inggris sederhana / sintaks kode), tetapi
**bukan** model sekelas ChatGPT: kelancaran dan kemampuan coding yang setara
LLM besar butuh parameter miliaran, dataset ratusan juta–miliar token, dan
training GPU berhari-hari.

Untuk menaikkan level tanpa mengubah kode:

- Naikkan `steps`, `n_layer`, `n_embd`, `block_size`, dan cap dataset lewat
  input workflow (runner CPU Actions membatasi seberapa jauh ini bisa pergi
  dalam 6 jam per job).
- Lanjutkan training dari checkpoint dengan `--init-from results/checkpoint.pt`
  di run berikutnya (perlu checkpoint tersedia di filesystem runner, misalnya
  dari artifact run sebelumnya).
- Pindahkan `train.py` ke mesin GPU (self-hosted runner / cloud GPU) untuk
  training skala besar; script-nya otomatis memakai CUDA bila tersedia.
