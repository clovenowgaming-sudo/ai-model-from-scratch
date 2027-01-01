# AI Model From Scratch

Model GPT yang ditulis **dari nol** pakai Python + PyTorch — semua komponen
(token embedding, positional embedding, causal multi-head self-attention,
MLP, layer norm, LM head dengan weight tying) diimplementasikan manual di
`model.py`, tanpa bobot pretrained apa pun.

Tokenisasinya **byte-level (vocab 256)**: setiap byte UTF-8 adalah satu token,
jadi satu model yang sama bisa membaca teks Inggris maupun source code semua
bahasa pemrograman.

> Repo ini dibuat dari perangkat Android (Termux). Semua pekerjaan berat —
> instalasi environment, download dataset, dan training — dijalankan di
> **GitHub Actions**, bukan di perangkat lokal.

## Pipeline: pretrain → fine-tune → chat

Tiga workflow manual (`workflow_dispatch`) di `.github/workflows/`:

| Workflow | Fungsi | Hasil |
|---|---|---|
| `train.yml` | Pretraining dari nol di corpus Inggris + code | artifact `trained-model` (`checkpoint.pt`, `metrics.json`, `samples.txt`, `training.log`) + metrics/sample ter-commit ke `results/` |
| `finetune.yml` | SFT: fine-tune checkpoint hasil pretrain menjadi model chat (loss hanya di token jawaban) | artifact `finetuned-model` + `results_finetune/` |
| `chat.yml` | Tanya-jawab: download checkpoint dari run tertentu, generate jawaban | `results/chat_transcript.txt` + artifact `chat-output` |

Urutan menjalankan:

```bash
# 1) Pretrain besar (dataset Inggris full + code semua repo)
gh workflow run train.yml \
  -f steps=3500 -f batch_size=16 -f block_size=384 \
  -f n_layer=6 -f n_embd=384 -f lr=0.002 \
  -f english_max_mb=2100 -f code_max_mb=6000
#    Untuk melanjutkan training dari run sebelumnya (lebih hemat daripada
#    mulai dari nol), tambahkan -f init_from_run_id=<run id train sebelumnya>
#    dan turunkan lr, misalnya -f lr=0.001.
#    tunggu selesai, catat run id-nya, misalnya 12345678901

# 2) Fine-tune jadi model chat
gh workflow run finetune.yml \
  -f pretrain_run_id=12345678901 -f steps=2000 -f lr=0.0008 \
  -f curated_repeat=150

# 3) Coba chat (run id dari langkah 2)
gh workflow run chat.yml \
  -f run_id=<run id langkah 2> -f artifact_name=finetuned-model \
  -f question="What is Python?"
```

Bisa juga lewat tab Actions → pilih workflow → *Run workflow*.

## Dataset

`download_data.py` (dijalankan workflow) mengunduh:

- **Inggris:** TinyStories train dari HuggingFace (total file aslinya
  ~2,1 GB — cap di atas itu tetap hanya mengunduh file penuhnya itu),
  ditambah split validasi TinyStories dan karya lengkap Shakespeare dari
  Project Gutenberg yang digabungkan ke file yang sama.
- **Code multi-bahasa:** tarball source repo publik CPython (Python/C),
  Go (Go), Node (JavaScript/C++), Ruby (Ruby/C), Rust (Rust), Linux kernel
  (C), dan VS Code (TypeScript/C++).
  File berekstensi source-code digabungkan per repo dengan cap kumulatif
  per-repo, supaya semua bahasa terwakili. Corpus dibaca training
  sebagai memmap dari disk, jadi file multi-GB tidak perlu muat di RAM.
- **Fine-tune Q&A:** Alpaca 52k dari GitHub (`tatsu-lab/stanford_alpaca`)
  plus `qa_data.jsonl` kurasi di repo ini (Inggris/Indonesia/programming/
  sains, ~100 pasang, diulang 150× secara default saat fine-tune).

> Soal ukuran: runner GitHub-hosted punya disk ~14 GB dan batas job
> 6 jam (CPU saja). Dataset puluhan GB memang bisa diunduh sebagian,
> tetapi yang menentukan kepintaran adalah jumlah token yang benar-benar
> dilatih (`steps × batch_size × block_size`) — menaikkan cap download
> tanpa menaikkan budget training tidak menambah kemampuan model.

## Chat lokal

Setelah mengunduh artifact `finetuned-model` (atau `trained-model`):

```bash
pip install torch numpy
python chat.py --checkpoint checkpoint_ft.pt --question "Apa itu Python?"
```

Format prompt chat (`<|user|> ... <|assistant|> ...`) didefinisikan di
`chat.py` dan dipakai persis oleh `finetune.py` saat training.

## Skala & kemampuan — jujur soal batasnya

- Run pretrain besar default (~11 juta parameter, context 384 byte,
  ribuan step di CPU Actions selama maksimal 6 jam) akan terukur jauh
  lebih baik dari run demo kecil: loss validasi turun lebih jauh dan
  generasi/fine-tune mengikuti format chat. Hasil tiap run bisa dilihat
  di `results/metrics.json`, `results_finetune/finetune_metrics.json`,
  dan `results/chat_transcript.txt`.
- Generasi tetap bisa keliru atau ngawur sesekali, terutama untuk
  pertanyaan di luar data latih — tidak ada jaminan "nol ngawur" untuk
  model sekecil ini; yang membaik terukur adalah val loss, kelancaran
  teks, dan jawaban atas topik yang terlatih. Itu **bukan** model sekelas ChatGPT/GPT-4: kemampuan setara LLM besar
  butuh parameter miliaran, dataset ratusan juta–miliar token, dan
  training GPU berhari-hari. Fine-tune SFT mengajarkan *format* menjawab,
  bukan menambah pengetahuan sebesar training skala besar.
- Untuk naik kelas tanpa mengubah kode: naikkan `steps`/`n_layer`/
  `n_embd`/`block_size`/cap dataset lewat input workflow (dibatasi
  timeout 6 jam per job di Actions), lanjutkan training dari checkpoint
  dengan `--init-from` (`train.py`), atau pindahkan `train.py` ke
  mesin/self-hosted runner ber-GPU — script otomatis memakai CUDA bila
  tersedia.
