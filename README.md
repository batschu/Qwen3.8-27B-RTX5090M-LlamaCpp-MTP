# Qwen3.8-27B on RTX 5090M 24 GB (llama.cpp + MTP Speculative Decoding + Optional Hermes LoRA)

Run **Qwen3.8-27B** (`UD-Q4_K_XL`, dense 27B) **100% in VRAM** on a single 24 GB consumer GPU — tested on an **Olares One (RTX 5090 Laptop GPU 24 GB @ 175 W)** and directly transferable to **24 GB Blackwell laptops** and **desktop 24 GB GPUs (RTX 3090 / 4090 / 5090)** — using mainline **[llama.cpp](https://github.com/ggml-org/llama.cpp) (`b12830`)**.

Adding the 1.3 GB `mtp-Qwen3.8-27B-Q4_0.gguf` drafter (`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.75`) more than **doubles decode speed** from **37.3 tok/s → 80.3 tok/s** (**93.3% draft acceptance**) at only **18.0 GiB VRAM**, leaving headroom for up to **196K context** in VRAM.

> **Lab note:** Every number below was measured on real hardware on November 28, 2026 — 3-prompt suite (German prose, Python code, structured JSON), 384 generated tokens per run, Q8_0 KV cache, Flash Attention on. Full write-up at **[batschu.com/recipes/qwen3.8-27b-rtx5090m/](https://batschu.com/recipes/qwen3.8-27b-rtx5090m/)**.

---

## Hardware & Software Stack

| Component | Spec |
|---|---|
| Tested On | **Olares One** (Intel Core Ultra 9 275HX · RTX 5090 Laptop GPU 24 GB @ 175 W · 96 GB DDR5) |
| Also Runs On | Any **24 GB Blackwell laptop** or **24 GB desktop GPU** (adjust `-DCMAKE_CUDA_ARCHITECTURES` for Ada/Ampere) |
| Engine | Mainline **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (`b12830`, commit `f16e79da8`, CUDA `sm_120a`) |
| Model (`UD-Q4_K_XL`) | `Qwen3.8-27B-UD-Q4_K_XL.gguf` (17 GB) |
| MTP Drafter | `mtp-Qwen3.8-27B-Q4_0.gguf` (1.3 GB) |
| Optional Vision | `mmproj-F16.gguf` (885 MB) |
| Optional Agent LoRA | `Qwen3.8-27B-hermes-lora-F16.gguf` (305 MB, from `harness-hub/Qwen3.8-27B-hermes-adapted`) |

---

## Measured Benchmarks (RTX 5090M 24 GB · `llama.cpp b12830`)

### 1. Decode Speed — Base vs. MTP Speculative Decoding (`Q8_0` KV Cache)

| Configuration | Greedy (`t = 0.0`) | Sampling (`t = 0.8`) | Draft Acceptance (`t=0` / `t=0.8`) | VRAM Used | Speedup |
|---|---:|---:|---:|---:|---:|
| **Baseline (`q4-base`, no draft)** | 37.3 tok/s | 37.2 tok/s | — | 16.6 GiB (`16,998 MiB`) | 1.00× |
| **`MTP n=2` (`q4-mtp2`)** | 78.2 tok/s | 76.1 tok/s | 73.4% / 71.2% | 17.9 GiB (`18,374 MiB`) | 2.10× |
| **`MTP n=2` + `GGML_CUDA_GRAPH_OPT=1`** | 78.1 tok/s | 76.0 tok/s | 73.4% / 71.2% | 17.9 GiB (`18,374 MiB`) | 2.09× |
| **`MTP n=3, p_min=0.75` (`q4-mtp3-p075`)** | **80.3 tok/s** | **79.5 tok/s** | **93.3% / 88.3%** | **18.0 GiB (`18,378 MiB`)** | **2.15×** |

### 2. Long-Context, Prefill & Concurrency (`UD-Q4_K_XL`, `Q8_0` KV, 24 GB VRAM)

| Microbatch (`-ub`) | Max KV Capacity (24 GB) | 27K Prefill Speed | 108K TTFT | Decode @ 108K | 2 Parallel Streams (Agg.) |
|---:|---:|---:|---:|---:|---:|
| **`512`** | **196,608 tokens** | 1,591.4 tok/s | 94.6 s | 24.9 tok/s | 69.3 tok/s |
| **`2048` (Recommended)** | **163,840 tokens** | **1,657.5 tok/s** | **92.2 s** | **25.0 tok/s** | 69.3 tok/s |
| **`4096`** | 147,456 tokens | 1,614.2 tok/s | — | — | 69.4 tok/s |

---

## Step-by-Step Setup

### 1. (Olares One Only) Unlock 175 W EC Perf Mode

```bash
sudo apt-get update && sudo apt-get install -y ioport cmake build-essential git curl jq libcurl4-openssl-dev libssl-dev
sudo cp configs/olares-perfmode.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service
```

### 2. Build Mainline `llama.cpp` (`b12830`, CUDA `sm_120a`)

```bash
sudo mkdir -p /opt/llama.cpp && sudo chown "$USER:$USER" /opt/llama.cpp
git clone https://github.com/ggml-org/llama.cpp /opt/llama.cpp
cd /opt/llama.cpp
git checkout b12830

# For Blackwell RTX 50-series use 120a (for RTX 4090 use 89, for RTX 3090 use 86)
cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DGGML_NATIVE=ON \
  -DLLAMA_OPENSSL=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j "$(nproc)" --target llama-server llama-bench
```

### 3. Place Model Files & Create API Key

Place the GGUF weights under `/srv/models/Qwen3.8-27B-GGUF/`:
- `/srv/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf` (17 GB)
- `/srv/models/Qwen3.8-27B-GGUF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf` (1.3 GB)
- *(Optional Vision)* `/srv/models/Qwen3.8-27B-GGUF/mmproj-F16.gguf` (885 MB)
- *(Optional Hermes Agent LoRA)* `/srv/models/Qwen3.8-27B-hermes-adapted-GGUF/Qwen3.8-27B-hermes-lora-F16.gguf` (305 MB)

```bash
sudo mkdir -p /etc/llama
if [ ! -f /etc/llama/api-key ]; then
  openssl rand -hex 24 | sudo tee /etc/llama/api-key > /dev/null
  sudo chown "$USER:$USER" /etc/llama/api-key
  sudo chmod 600 /etc/llama/api-key
fi
```

### 4. Install & Start the systemd Service

```bash
sudo cp configs/llama-qwen27b.service /etc/systemd/system/llama-qwen27b.service
sudo systemctl daemon-reload
sudo systemctl enable --now llama-qwen27b.service
bash scripts/smoke-test.sh
```

> **Tip — Hermes Agent LoRA:** If you use Qwen3.8-27B primarily inside an agentic coding harness (Hermes / OpenCode / Codex), uncomment the `--lora` line in `configs/llama-qwen27b.service` and turn thinking off. The upstream `harness-hub/Qwen3.8-27B-hermes-adapted` adapter lifts SWE-bench Pro (+13.7 pts) and Terminal-Bench 2.1 (+14.1 pts) while generating 3.5–4.4× fewer tokens per task.

---

## Copy-Paste AI-Agent Install Prompt

Paste this directly into **Claude Code**, **Codex**, or **Hermes** on your 24 GB GPU machine:

```text
Set up Qwen3.8-27B (UD-Q4_K_XL + MTP speculative decoding n=3 p_min=0.75) on this 24 GB NVIDIA GPU machine (Olares One / RTX 5090M laptop / 24 GB desktop GPU running Ubuntu) using the batschu AI Lab recipe:
https://github.com/batschu/Qwen3.8-27B-RTX5090M-LlamaCpp-MTP

Steps:
1. If running on Olares One, install ioport and enable configs/olares-perfmode.service to unlock 175 W GPU TGP.
2. Build or verify mainline llama.cpp (tag b12830 or newer) under /opt/llama.cpp with CUDA support (-DCMAKE_CUDA_ARCHITECTURES=120a for Blackwell, 89 for Ada, 86 for Ampere).
3. Verify /srv/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf and /srv/models/Qwen3.8-27B-GGUF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf are present.
4. Generate /etc/llama/api-key (chmod 600) if missing.
5. Install configs/llama-qwen27b.service to /etc/systemd/system/llama-qwen27b.service (update User= if not olares), enable and start it.
6. Run scripts/smoke-test.sh to verify ~80 tok/s decode speed with MTP drafting active.
```

---

**More recipes & benchmarks:** [batschu.com](https://batschu.com) · **X:** [@ZWc2i569131](https://x.com/ZWc2i569131)
