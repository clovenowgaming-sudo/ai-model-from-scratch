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
| `export-gguf.yml` | Export checkpoint ke **GGUF** (arsitektur `gpt2` llama.cpp), uji dengan runner sendiri + llama.cpp + Ollama (best-effort) | artifact `gguf-model` (`model.gguf` + transkrip) |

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
  (C), VS Code (TypeScript/C++), Django (Python), Kubernetes (Go),
  TypeScript (TypeScript), Spark (Scala/Java/Python), dan OpenJDK (Java/C++).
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

## GGUF, Ollama, dan thinking mode

Checkpoint torch bisa diexport ke GGUF (arsitektur `gpt2` yang didukung
llama.cpp/Ollama, lihat `export_gguf.py`):

```bash
gh workflow run export-gguf.yml \
  -f source_run_id=<run id fine-tune> -f artifact_name=finetuned-model \
  -f thinking=high -f question="What is Python?"
# artifact gguf-model berisi model.gguf + transkrip pengujian
```

Lokal: `pip install torch numpy gguf && python export_gguf.py --checkpoint checkpoint_ft.pt --out model.gguf` (format F32, belum dikuantisasi).

Di Ollama:

```dockerfile
FROM ./model.gguf
TEMPLATE """{{ range .Messages }}<|{{ .Role }}|>
{{ .Content }}
{{ if eq .Role "assistant" }}<|endoftext|>

{{ end }}{{ end }}{{ if not .Messages }}<|user|>
{{ .Prompt }}
{{ end }}<|assistant|>
"""
PARAMETER stop "<|endoftext|>"
PARAMETER temperature 0.5
PARAMETER repeat_penalty 1.1
```

lalu `ollama create ai-model -f Modelfile && ollama run ai-model "What is Python?"`.

Program runner sendiri (`runner.py`) menjalankan **checkpoint .bin/.pt
maupun .gguf** (GGUF butuh `pip install llama-cpp-python`) dengan mode
thinking berbasis inference-compute — model ini tidak punya format
chain-of-thought terlatih, jadi mode lebih tinggi mengambil lebih banyak
sampel jawaban lalu memilih yang terbaik (skor log-probability untuk
checkpoint torch, voting mayoritas untuk GGUF):

| Mode | Sampel | Temperature | Token maks |
|---|---|---|---|
| `low` | 1 | 0,5 | 120 |
| `med` | 3 | 0,7 | 160 |
| `high` | 7 | 0,8 | 200 |
| `max` | 15 | 0,9 | 256 |

```bash
python runner.py --model checkpoint_ft.pt --thinking high --question "Apa itu Git?"
python runner.py --model model.gguf --thinking max --question "What is Python?"
```

## GitHub Pages Chat

`docs/index.html` adalah halaman chat statis (GitHub Pages, sumber
`main` / `/docs`). Pages tidak bisa menjalankan inference — halaman
memicu workflow `Chat Q&A` di runner lalu membaca
`results/chat_transcript.txt` dan menampilkan jawabannya otomatis:

- **Dengan token:** tempel fine-grained PAT khusus repo ini (izin
  Actions read/write) — token hanya disimpan di browser
  (`localStorage`) dan dipakai untuk `workflow_dispatch` memakai
  checkpoint dari run fine-tune sukses terakhir.
- **Tanpa token:** halaman membuka workflow di GitHub untuk dijalankan
  manual, lalu memantau transkripnya sampai jawaban baru muncul.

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
- Eksperimen ekspansi ~50 juta parameter: menaikkan `--n-layer` saat
  `--init-from` menanam layer baru sebagai identitas persis (clone
  layer terakhir, proyeksi residual dinolkan) sehingga checkpoint lama
  termuat tanpa rusak, lalu dilatih lanjut. Hasilnya diukur dari
  `results/metrics.json` run tersebut — bandingkan val loss-nya dengan
  baseline 10,9 juta parameter (0,835) sebelum menyimpulkan model besar
  memang lebih pintar; di CPU Actions, model yang jauh lebih besar
  hanya kebagian sebagian kecil token latih per jamnya.
