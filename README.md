# Unsloth Studio — Qualcomm Hexagon NPU Bridge (Windows on Snapdragon)

Brings **Qualcomm Hexagon NPU (`HTP0`)** acceleration to **Unsloth Studio** on Windows 11 ARM64 Copilot+ PCs (`Snapdragon X`, `Snapdragon X Plus`, `Snapdragon X Elite`), mirroring Unsloth Studio's AMD Ryzen AI XDNA 2 NPU architecture.

> **Upstream Pull Request:** [`unslothai/unsloth#19316`](https://github.com/unslothai/unsloth/pull/19316) · **Flagship NPU Model Release:** [`tablinum/Moon-Beam-8B-A1B-NPU`](https://huggingface.co/tablinum/Moon-Beam-8B-A1B-NPU)

![Annual AI Power User Impact — Dollars Saved & Extra Tokens per Year](assets/npu-annual-impact.png)

<details>
<summary>Annual Power-User Savings Breakdown (250 workdays/yr · 30 Wh/day battery budget · Measured Snapdragon X rails)</summary>

Assumes an AI power user spending **half a 60 Wh battery charge per workday (`30 Wh/day` × `250 workdays` = `7.50 kWh/yr`)** with a **9:1 RAG/coding/chat token mix (`2,700` input / `300` output)** on **`tablinum/Moon-Beam-8B-A1B-NPU:Q4_0`** (`4.71 GB`):

| Backend / Mode | Annual Tokens (`30 Wh/day`) | Multiplier vs CPU | Energy for Equal `589M` Tokens | Wall Power (`$0.17/kWh`) | Cloud Equivalent (`529.9M` in / `58.9M` out) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Without NPU (CPU)** | `158M` | `1.00×` | `28.03 kWh` (`467` cycles) | `$4.76 / yr` | — |
| **With NPU (`burst`)** | `410M` | `2.60×` | `10.78 kWh` (`180` cycles) | `$1.83 / yr` | — |
| **With NPU (`balanced`)** | **`589M`** (**`+431M`**) | **`3.74×`** | **`7.50 kWh`** (**`-73.2%` · `342` fewer cycles**) | **`$1.27 / yr`** | Saves **`$239/yr`** vs `$20/mo` Pro · **`$764/yr`** vs `$1/$4` API · **`$2,472/yr`** vs `$3/$15` frontier API |

</details>

---

## Benchmarks: Before vs After (Qualcomm Hexagon NPU Bridge)

### Dense Model (`unsloth/Qwen3-0.6B-GGUF:Q4_0`)

Measured on a **Snapdragon X (`X1-26-100`, 45 TOPS Qualcomm Hexagon NPU, 16 GB LPDDR5x, Windows 11 ARM64 Build 26300)** running **`unsloth/Qwen3-0.6B-GGUF:Q4_0`** (same GGUF file, `4096` context, `max_tokens=96`, `temperature=0.0`, averaged over 3 uncached runs):

![Qwen3-0.6B Q4_0 Dense Model Speedup on Hexagon NPU](assets/npu-dense-speedup.png)

![Before vs After Benchmark — Qualcomm Hexagon NPU Bridge](assets/benchmark.svg)

| Prompt Length | Before: Prefill (`llama-server` CPU) | After: Prefill (Hexagon NPU) | Before: TTFT | After: TTFT | Before: Host CPU | After: Host CPU | Before: Decode (CPU) | After: Decode (Hexagon NPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Short (`~117 tok`)** | 1,356.4 tok/s | **1,674.7 tok/s** (`1.23×`) | 92 ms | **74 ms** (`1.24×` faster) | 99.6% | **35.2%** (`-64.4 pp`) | 127.9 tok/s | 72.4 tok/s |
| **Medium (`~630 tok`)** | 1,156.1 tok/s | **2,401.8 tok/s** (`2.08×`) | 555 ms | **260 ms** (`2.13×` faster) | 99.8% | **30.7%** (`-69.1 pp`) | 83.0 tok/s | 48.6 tok/s |
| **Long (`~1,780 tok`)** | 757.0 tok/s | **1,987.1 tok/s** (`2.62×`) | 2,376 ms | **894 ms** (`2.66×` faster) | 99.9% | **32.1%** (`-67.8 pp`) | 44.8 tok/s | 31.9 tok/s |

> **Why is 0.6B decode faster on CPU while prefill/TTFT & host CPU win big on NPU?**  
> On tiny `0.6B` weights (`~382 MB`), CPU decode is L2/SLC cache-resident and avoids DSP/HTP RPC synchronization overhead per token, whereas compute-bound prompt ingestion scales strongly on the Hexagon tensor cores (`2.08×–2.62×` faster prefill and `2.66×` lower Time-To-First-Token at `~1,780` tokens) while freeing **~68 percentage points of host CPU** so your laptop stays responsive and cool.

### 8B MoE Model ([`tablinum/Moon-Beam-8B-A1B-NPU`](https://huggingface.co/tablinum/Moon-Beam-8B-A1B-NPU) · `Q4_0`, 8B Total / 1B Active)

Measured on the same **Snapdragon X (`X1-26-100`, 16 GB)** running **`Moon-Beam-8B-A1B-Q4_0.gguf`** (`4.71 GB` converted cleanly with `convert_to_hexagon.py --quant Q4_0`) across speed, host CPU offload, and live Windows `\Energy Meter(SYS)` + `CPU_CLUSTER_0/1` power rails (`60 Wh` design / `58.77 Wh` full-charge battery):

![Moon-Beam 8B A1B CPU vs Hexagon NPU Benchmark](assets/npu-vs-cpu-moonbeam.png)

![Moon-Beam 8B A1B Power Draw and Tokens per 60 Wh Charge](assets/npu-tokens-per-charge.png)

<details>
<summary>Read Moon-Beam 8B A1B power & 60 Wh tokens-per-charge measurements as text (2,711-tok prefill / 320-tok decode)</summary>

| Mode | Prefill Speed & Power | Prefill / `60 Wh` Charge | Decode Speed & Power | Decode / `60 Wh` Charge | Continuous Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Idle Baseline** | — | — | `3.71 W` (`0.45 W` CPU) | — | `16.17 hrs` |
| **Without NPU (CPU)** | `222.8 tok/s` @ `31.81 W` (`20.46 W` CPU) | `1.51M` | `56.1 tok/s` @ `24.07 W` (`12.77 W` CPU) | `503.6k` | `1.89h` prefill · `2.49h` decode |
| **With NPU (`burst`)** | **`290.2 tok/s`** @ `10.39 W` (`3.02 W` CPU) | `6.03M` (**`3.99×`**) | `27.8 tok/s` @ `9.36 W` (`1.84 W` CPU) | `641.4k` (**`+27%`**) | `5.78h` prefill · `6.41h` decode |
| **With NPU (`balanced`)** | `276.9 tok/s` @ **`5.96 W`** (`0.43 W` CPU) | **`10.02M`** (**`6.63×`**) | `25.1 tok/s` @ **`6.65 W`** (`0.42 W` CPU) | **`816.1k`** (**`+62%`**) | **`10.06h`** prefill · **`9.02h`** decode |

</details>

![Annual Battery Wear and Pegged-CPU Time for Continuous Battery Throughput](assets/npu-battery-cycles-cpu-time.png)

<details>
<summary>Read the annual battery-cycle &amp; pegged-CPU time breakdown (9:1 continuous battery throughput)</summary>

| Continuous Battery Scenario (`60 Wh` pack, 9:1 mix) | NPU (`balanced`) Output | CPU Output (Same Charges) | NPU Token Gain | Extra 60 Wh Charges CPU Needs for That Gain | Extra Pegged-CPU Time (`~99%` CPU / `18.1 W`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1/2 Charge / Workday** (`125` charges/yr) | `588.8M` tok | `157.5M` tok | `+431.2M` tok | **`+342` extra charges** (`467` total) | **`+697` hrs/yr** (`952h` total · `~87` extra `8h` days) |
| **1 Charge / Workday** (`250` charges/yr) | `1.18B` tok | `315.1M` tok | `+862.4M` tok | **`+684` extra charges** (`934` total) | **`+1,394` hrs/yr** (`1,904h` total · `~174` extra `8h` days) |
| **24/7/365 Continuous** (`8,760 hrs/yr` on NPU) | `4.36B` tok (`926` charges) | — *(equal-token CPU match)* | — | **`+2,535` extra charges** (`3,461` total · `9.5`/day) | **`7,053` hrs/yr** (`294` full `24h` days at `~99%` CPU) |

</details>

### 9B Dense In-RAM (`Ornith-1.5-9B-NPU`) vs 26B Sparse MoE Hybrid NPU + SSD Offload (`Gemma-4-26B-A4B-it-NPU`)

Testing whether a **26B Sparse MoE (`4B` active, `13.61 GB` `UD-IQ4_NL`, `hybrid_npu_ssd` via read-only NVMe `mmap`)** beats a **9B Dense model (`6.21 GB` `Q4_0`, 100% `in_ram_npu --ngl -1`)** on a **16 GB Snapdragon X (`X1-26-100`)**:

![Ornith-1.5-9B In-RAM NPU vs Gemma-4-26B-A4B Hybrid NPU + SSD Offload](assets/ornith-vs-gemma4-npu.png)

<details>
<summary>Read the full 6-dimension head-to-head numbers (live Energy Meter rails · 512-tok temp=0.0 blind quality suite)</summary>

Idle baseline before test: `8.17 W` (`1.58 W` CPU). All runs use `4096` context, `temperature=0.0`, and `think=false` (`GGML_HEXAGON_RT_REPACK=0`, `LLAMA_ARG_REPACK=0` for `Gemma-4-26B`).

| Model & Tier | Warm-Load | Short Prefill (~40 tok) | Long Prefill (~1.4K tok) | Sustained Decode (192 tok) | 60 Wh `9:1` Mixed Tokens/Charge | 6-Task Blind Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Ornith-1.5-9B-NPU:Q4_0`** (`6.21 GB`, `in_ram_npu --ngl -1`, `burst`) | `26.25 s` | **`151.5 tok/s`** (`297 ms`) @ `9.50 W` | **`404.4 tok/s`** (`3,585 ms`) @ `13.93 W` (`1.42 W` CPU) | **`8.64 tok/s`** @ `14.91 W` (`1.97 W` CPU) | `1.06M` | `3 / 6` |
| **`Ornith-1.5-9B-NPU:Q4_0`** (`6.21 GB`, `in_ram_npu --ngl -1`, `balanced`) | **`24.50 s`** | `146.2 tok/s` (`308 ms`) @ **`9.35 W`** | `395.9 tok/s` (`3,663 ms`) @ **`11.62 W`** (**`0.40 W` CPU**) | `8.57 tok/s` @ **`12.37 W`** (**`0.44 W` CPU**) | **`1.27M`** (**`8.3×`**) | — |
| **`Gemma-4-26B-A4B-it-NPU:IQ4_NL`** (`13.61 GB`, `hybrid_npu_ssd -c npu --ngl 0`, `burst`) | `246.64 s` | `2.33 tok/s` (`21,665 ms`) @ `18.37 W` | `26.32 tok/s` (`55,027 ms`) @ `26.94 W` (`14.15 W` CPU) | `5.46 tok/s` @ `26.98 W` (`14.32 W` CPU) | `0.15M` | **`5 / 6`** (`q3_logic` fail) |

*(Note: `Gemma-4-26B` `balanced` mode warm-loaded in `388.64s` and timed out during generation; pinning `--ngl 22` / `--ngl 11` on `15.61 GB` physical RAM triggers paging thrashing, so the shim automatically steps down to `-c npu --ngl 0 --power-mode burst` when live free RAM is under `10.5 GB`.)*

</details>

**Takeaway:** `Gemma-4-26B-A4B-it` wins single-shot reasoning quality (**`5/6` vs `3/6`**), so Gemma-4 does **not** win on all accounts on a **16 GB** Snapdragon X: once a `13.61 GB` MoE exceeds usable RAM (`10.15 GB`) and streams weights from NVMe SSD, **`Ornith-1.5-9B-NPU` (`6.21 GB` in-RAM) beats it across every hardware & UX metric** — **`9.4×` faster startup**, **`73×` lower short TTFT**, **`15.4×` faster long prefill**, **`1.58×` faster decode**, **`32×` lower host CPU draw (`0.44 W`)**, and **`8.3×` more tokens per `60 Wh` charge**. Meanwhile on **`32–128 GB` Snapdragon hosts**, the same `plan_model_execution()` engine runs `26B–35B` MoEs 100% in-RAM (`--ngl -1`).

### GenieX `v0.12.0` (`QAIRT 2.51`) + `GGML_HEXAGON_DMA64` / `OPFUSION` Tuning

The table compares older GenieX configurations. The settings describe requested flags. On Snapdragon X v73, the pinned backend reports DMA64 disabled even with `GGML_HEXAGON_DMA64=1`. The version comparison does not isolate which change affected throughput.

![GenieX v0.12.0 QAIRT 2.51 and HTP DMA64 OpFusion Speedup](assets/npu-v012-speculative-speedup.png)

<details>
<summary>Read the v0.11.0 vs v0.12.0 + HTP Tuning & Speculative Probe numbers (`--power-mode burst`, 4096 ctx)</summary>

| Model | Configuration | Warm-Load | Long Prefill (`~1.4K` tok) | Open Prose Decode (`192` tok) | Code + JSON Refactor Decode (`220` tok) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Moon-Beam-8B-A1B-NPU:Q4_0`** | `v0.11.0` (`QAIRT 2.50`) | — | `290.16 tok/s` | `27.80 tok/s` | — |
| **`Moon-Beam-8B-A1B-NPU:Q4_0`** | `v0.12.0` (`QAIRT 2.51`) Default | `20.64 s` | `347.68 tok/s` (`+19.8%`) | `28.14 tok/s` | `27.93 tok/s` |
| **`Moon-Beam-8B-A1B-NPU:Q4_0`** | **`v0.12.0` + `DMA64=1` & `OPFUSION=1`** | **`18.38 s`** (`-2.26 s`) | **`350.72 tok/s`** (**`+20.9%`**) | **`28.23 tok/s`** | **`28.00 tok/s`** |
| **`Ornith-1.5-9B-NPU:Q4_0`** | `v0.11.0` (`QAIRT 2.50`) | `26.25 s` | `404.42 tok/s` | `8.64 tok/s` | — |
| **`Ornith-1.5-9B-NPU:Q4_0`** | `v0.12.0` (`QAIRT 2.51`) Default | **`22.51 s`** (`-3.74 s`) | `406.01 tok/s` | **`8.68 tok/s`** | **`8.62 tok/s`** |
| **`Ornith-1.5-9B-NPU:Q4_0`** | **`v0.12.0` + `DMA64=1` & `OPFUSION=1`** | `22.61 s` | **`407.51 tok/s`** | **`8.68 tok/s`** | `8.61 tok/s` |

- **Zero-RAM Speculative Decoding (`--spec-type`):** Standard transformers (`Qwen3-0.6B/4B`) support all `ngram-*` modes (`Qwen3-0.6B` hits **`126.8 tok/s`** at `93%` acceptance with `ngram-cache`, `Qwen3-4B` hits **`17.48 tok/s`** with `ngram-mod`), whereas hybrid SSM models (`Moon-Beam`, `Ornith`) fail batch rollback under `ngram-cache` (`SDKError -200101`) unless using `--spec-type ngram-mod --draft-min 1`. Power users can set `UNSLOTH_SPEC_TYPE` / `UNSLOTH_DRAFT_MODEL` / `UNSLOTH_DRAFT_TOKENS` / `UNSLOTH_DRAFT_MIN` or pass `--spec-type` / `--draft-tokens` via `flm_args` (or `UNSLOTH_DISABLE_HEXAGON_TUNING=1` to opt out).

</details>

### Silicon Roofline & Max-Throughput Investigation (`Snapdragon X X1-26-100` · Hexagon `v73`)

Systematic 6-phase audit across all 29 `ggml-hexagon.dll` environment knobs, multi-session `HTP0,HTP1`, Adreno `X1-45` OpenCL, 8-core Oryon CPU, speculative decoding, QAIRT ahead-of-time (`W4A16`) context binaries, and `llama.cpp b12833` concurrency on this `16 GB` `LPDDR5x-8448` (`135 GB/s` peak) system (`NVMe FSB0C256G-F9Y0900` `0.48 GB/s` unbuffered sequential read):

![Snapdragon X X1-26-100 Max Throughput Roofline & Ablations](assets/npu-max-throughput-roofline.png)

<details>
<summary>Key Findings & Measured Tuning Matrix (Wired Safely Into Bridge)</summary>

1. **Silicon Role Split (NPU Owns Prefill; CPU Owns MoE Decode):**
   - On **`Ornith-1.5-9B-NPU:Q4_0` (`qwen35`)**, Hexagon NPU (`4746 MiB` `HTP0` + `1031 MiB` `HTP0-HOST`, `1435 MHz`, `0` CPU fallbacks) hits **`401.3 tok/s`** prefill (**`3.6×` faster** than Oryon CPU `112.4 tok/s`), while 8-core Oryon CPU decodes faster single-stream (`15.10 tok/s` vs `8.69 tok/s` NPU, as `M=1` `hvx-tiled` uses ~`54 GB/s` vs CPU ~`94 GB/s`).
   - On **`Moon-Beam-8B-A1B-NPU:Q4_0` (`bailingmoe3`)**, NPU dominates prefill (**`346.7 tok/s`** vs `233.3` CPU / `87.8` Adreno GPU) and runs sparse MoE experts on-chip (`50.3%` in `MUL_MAT_ID(_NX)`), while `-c cpu` (`UNSLOTH_COMPUTE=cpu` opt-in) hits **`65.41 tok/s`** prose / `57.55` code decode via full DDR/cache residency, and Adreno `X1-45` (`ADRENO_XMEM_GEMM=1` + `FUSE_MOE_COMBINE=1`) hits `26.03 / 26.49 tok/s`.
2. **Hexagon Kernel, `VMEM`, & Dual-Session Knobs:**
   - **Auto-wired `GENIEX_DECODE_POLL=1` for QAIRT AOT (`<=2B`):** Comparing `qualcomm/Qwen3-0.6B` (`QAIRT W4A16`) vs `unsloth/Qwen3-0.6B-GGUF:Q4_0` (`llama_cpp`), QAIRT AOT reached **`4,655.9 tok/s`** prefill (**`2.1×` faster** than `2,208.4` `ggml-hexagon`) and **`88.17 tok/s`** decode (`88.39` with `GENIEX_CLOCK_KEEPER_THREADS=1`, vs `75.94` `ggml-hexagon`). On `qualcomm/Qwen3-1.7B`, `GENIEX_DECODE_POLL=1` lifted both prefill (`2,673.9 -> 2,807.0 tok/s`) and decode (`42.93 -> 43.17` / `43.23`). Larger QAIRT bundles (`qualcomm/Qwen3-4B`) hit a FastRPC PD mapping limit (`0x200` / `QNN err 1002` at `1.99 GB`), so the bridge tags QAIRT models as `*-QAIRT-NPU` without colliding with `ggml-hexagon` GGUFs and omits `--nctx`/`--ngl` automatically.
   - **Auto-wired Mid-RAM `ngl=2` for Hybrid SSD Offload (`4.5–10.5 GB` live free RAM):** On `Gemma-4-26B-A4B-it-NPU:IQ4_NL` (`13.61 GB`, `2048` ctx), bumping `ngl=0 -> ngl=2` nearly doubled prose decode (**`2.63 -> 5.07 tok/s`**, **`+93%`**), lifted code decode (**`6.02 -> 8.27 tok/s`**, **`+37%`**), and raised prefill (`25.26 -> 29.22 tok/s`) in `84.5s` warm load (`ngl=4` hit `6.13` prose in `123s`, `hybrid ngl=0` hit `8.25` prose in `146s`, and `ngl=0` + cached `--spec-type draft-mtp` hit **`10.47 tok/s` code**).
   - **Opt-In Power-User Flags (NOT wired globally due to tradeoffs):**
     - `GGML_HEXAGON_MM_SELECT=1`: boosts `Moon-Beam` decode **`+13.3%`** (`28.64 -> 32.46 tok/s`) by selecting HVX kernels, but cuts prefill `346 -> 123 tok/s` and stalls dense `Ornith` prefill.
     - `GGML_HEXAGON_VMEM=4096`: boosts `Moon-Beam` decode to `28.77 tok/s`, but hangs `unsloth/Qwen3-4B-GGUF:Q4_0` at load (while `VMEM=4608`/`6144` fail load).
     - `HTP0,HTP1` dual virtual sessions: regresses `Moon-Beam` to `16.7 tok/s` (`infer`) and fails `Ornith` load (`-100201`) because `X1-26-100` has a single physical CDSP core (`phys=0`). `--power-mode burst` beats `sustained_high_performance` (`26.35`) and `high_performance` (`26.30`) even on 512-token runs.
3. **Concurrency (`geniex serve` vs Upstream `llama.cpp b12833` Adreno OpenCL):**
   - `geniex serve` (`n_seq_max=1`) holds steady aggregate throughput (`Qwen3-4B`: `16.62 / 16.81 / 16.76 tok/s`, `Moon-Beam`: `26.40 / 26.62 / 26.69 tok/s` across `c=1,2,4`), outperforming upstream `llama-server b12833` on `Adreno X1-45` OpenCL (`Qwen3-4B` `ub=512 F16`: `12.97 tok/s` decode / `124.85 tok/s` prefill; `-np 4` with `-ctk q8_0 -ctv q8_0` scales `5.04 -> 6.36 -> 7.02 tok/s`).

</details>

---

## Highlights

- **Studio integration.** A single `.pth` file activates the bridge when Studio Python starts. The six Studio source files should stay stock. Recheck status after updates, especially if Studio rebuilt its Python environment.
- **No Windows `TESTSIGNING` Mode Required:** Uses **Qualcomm GenieX CLI (`Qualcomm.GenieX.CLI`)** which bundles Microsoft/Qualcomm Authenticode-signed Hexagon HTP runtime catalogs (`libggml-htp.cat`, `libqnnhtpv73.cat`, `QnnHtp.dll`), keeping Secure Boot, BitLocker, and `TESTSIGNING` untouched. *(Note: `v0.11.0`'s CLI host `geniex.exe` / `geniex.dll` itself is not yet Authenticode-signed; if Windows Smart App Control moves from Evaluation to Enforced mode and returns `0xC0E90002`, the shim surfaces that exact block message.)*
- **Universal `8–128 GB` Auto-Scaling & Hybrid NPU + Read-Only NVMe SSD `mmap` Offload (`0 TBW`):** Automatically selects `in_ram_npu` vs `hybrid_npu_ssd` (`GGML_HEXAGON_RT_REPACK=0`, `LLAMA_ARG_REPACK=0`) so 16 GB Snapdragon laptops can stream inactive `24B–35B` MoE experts from NVMe via read-only OS page-cache `mmap` while pinning shared layers and Multi-Token Prediction (`MTP`, `--spec-type draft-mtp`) draft heads in RAM/Hexagon `HTP0`.
- **Live-RAM Context Clamping & Self-Healing Auto-Respawn:** Dynamically clamps `--nctx` (`4096 / 8192 / 16384+`) against live `avail_ram_gb` headroom (stopping any prior child before probing), caches `/v1/models` & Studio export scans (`5s`/`15s` TTL), dynamically queries `geniex.exe --version`, and automatically respawns `geniex.exe` at stepped-down context if a child exits mid-session.
- **Native Unsloth `Q4_0` GGUF & 31-Model Curated Catalog (`models.json`):** Runs `Moon-Beam-8B-A1B`, `Ornith-1.5-9B / 35B-A3B`, `Gemma-4 (E2B / E4B / 12B / 26B-A4B)`, `Qwen3 / 3.5 / 3.6`, `LFM2.5-24B-A2B`, `Granite-4.2`, `Phi-4-mini`, and `Llama-3.2` with `--hf-mtp-file` draft-head staging, tool calling, and reasoning controls.
- **Windows monitoring.** The bridge uses the detected device instance to read the adapter LUID and sample GPU Engine counters in process. An unavailable reading stays unknown. A measured idle engine can report zero.
- **Cleanly Reversible:** Remove anytime via `--revert` or by deleting `unsloth_qualcomm_npu_bridge.pth`.

---

## Architecture

![Qualcomm Hexagon NPU Bridge Architecture](assets/npu-bridge-architecture.png)

```mermaid
flowchart LR
    PTH["unsloth_qualcomm_npu_bridge.pth<br/>(Recheck after upgrades)"]
    Hook["runtime_hook.py<br/>(sys.meta_path Hook, 0 Disk Edits)"]
    UI["Unsloth Studio UI<br/>(Hub Filter, Chat Picker, OpenAI API)"]
    Backend["Unsloth Studio Stock Backend<br/>npu.py / npu_backend.py / hardware.py"]
    Shim["geniex_host.py<br/>(Authenticated Loopback<br/>Lemonade API Shim)"]
    GenieX["Qualcomm GenieX v0.11.0+<br/>(geniex.exe + ggml-hexagon.dll)"]
    HTP0["Qualcomm Hexagon NPU (HTP0)<br/>libggml-htp-v73.so (Microsoft-Signed)"]

    PTH -.->|Registers at Python startup| Hook
    Hook -.->|Augments on import| Backend
    UI <-->|/api/npu/* & /v1/chat/completions| Backend
    Backend <-->|Bearer Token Loopback| Shim
    Shim <-->|geniex list / pull / serve -c npu| GenieX
    GenieX <-->|FastRPC / HTP0| HTP0
```

---

## Quick Start (Windows 11 ARM64 / Snapdragon X)

### Prerequisites
- A Windows 11 ARM64 PC with a **Qualcomm Snapdragon X / X Plus / X Elite** processor and **Qualcomm Hexagon NPU**.
- **Unsloth Studio (Desktop)** installed (`%USERPROFILE%\.unsloth\studio`).

### Install

Run in PowerShell:

```powershell
.\install.ps1
```

Or manually:

```powershell
# 1. Install Qualcomm GenieX CLI (Microsoft-signed Hexagon HTP runtime)
winget install --id Qualcomm.GenieX.CLI --exact --accept-package-agreements --accept-source-agreements

# 2. Install the .pth runtime shim & sync files to %USERPROFILE%\.unsloth\qualcomm-npu-bridge
& "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe" .\apply_patch.py --apply

# 3. (Optional) Run the end-to-end verification test suite
& "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe" .\test_bridge.py
```

Restart **Unsloth Studio** (quit completely from the system tray and reopen).

---

### When Studio does not show the NPU

Run the check from this checkout. It starts a fresh Studio interpreter, verifies the startup hook and hardware detector, and queries GenieX without loading any weights.

```powershell
python .\apply_patch.py --status
Get-PnpDevice -PresentOnly -Class ComputeAccelerator
```

- **Stock / unmodified** is the expected state of each Studio source file. The integration runs in memory.
- **Inactive** means the startup hook did not load. Verify the printed Python path, the selected bridge directory, and `UNSLOTH_QUALCOMM_NPU_DISABLE`. A rebuilt virtual environment may need `--apply` again.
- **Present false** means detection failed before inference started. Compare the Windows list with the Studio result. If Windows lists the NPU but Studio does not, include those two outputs, the Studio version and the device name in a bug report. Redact usernames and device instance suffixes.
- **Supported false** can indicate `UNSLOTH_STUDIO_ENABLE_NPU=0`. If the runtime check fails, verify `geniex --version --skip-update` and `UNSLOTH_GENIEX_BIN`.

### Optional pinned ARM64 server

The default route uses GenieX. For experiments with local GGUFs, [build_hexagon.ps1](build_hexagon.ps1) builds `llama-server` and `llama-bench` from [Qualcomm llama.cpp revision 93cf736](https://github.com/qualcomm/llama.cpp/commit/93cf736a8d1d46aa922e27eb64aa712bcd5ebc30). The script imports the matched `ggml-hexagon.dll` and copies the unmodified HTP libraries and catalog from your own GenieX v0.12.0 installation. It checks their SHA-256 hashes and the catalog signature. No vendor binaries are in this repository. An unrecognized runtime fails the build.

Use ARM64 Windows, Git, Visual Studio C++ ARM64 tools with CMake and Ninja, and ARM64 LLVM with `clang-cl` and `llvm-dlltool`. Pass `-LlvmBin` or `-GenieX` for nonstandard locations. Choose a new `-Output` for a second build. The script updates the Hexagon CMake configuration and backports [Qwen4 pre-tokenization](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp) in its own fresh source checkout. The launcher prefers the new `93cf736-mb3` build and falls back to the original `93cf736` build if necessary. It does not compile or modify DSP firmware.

```powershell
.\build_hexagon.ps1
.\run_hexagon.ps1 -Mode Check
geniex pull unsloth/Qwen3-0.6B-GGUF:Q4_0 --skip-update
.\run_hexagon.ps1 -Mode Benchmark
.\run_hexagon.ps1
```

Run the launcher after installing the startup hook. It selects this checkout for one Studio session and restores the shell environment on exit. Use `-Cache` for an alternate GenieX data directory, `-Server` for a custom absolute executable path, or `-Mode Test` for the Studio integration test. Quit any existing Studio instance before launching. To return to GenieX, start Studio normally.

The opt-in server binds to loopback, uses a private child API key, selects HTP0, and requires a positive HTP0 model buffer in its startup log. Only cached single-file text GGUFs are supported. GenieX manages the cache, handles ordinary precision-based downloads and serves QAIRT models. Studio downloads pinned Moon-Beam files directly into the same cache. Explicit speculative decoding needs the default route. Automatic draft heads are skipped in the pinned path. A zero-layer or unverified load fails. The bridge exposes the selected transport, requested layer placement and device in its authenticated health response.

#### Snapdragon X measurements

On an X1-26-100 with 16 GB RAM, driver 30.0.224.10000 and Hexagon v73, Qwen3-0.6B Q4_0 offloaded all 29 layers. With 622 input tokens and a 32-token cap, two direct-server trials measured 23.4 tokens/s with Q8_0 KV and 48.9 tokens/s with FP16 KV. The 4096-token cache grew from 238 to 448 MiB. The direct route uses FP16 automatically for this checkpoint at up to 4096 context when at least 1.25 GiB is available. The table below covers additional profiles. Unlisted models inherit the normal cache settings. Set `UNSLOTH_HEXAGON_KV` to `inherit`, `q8_0`, or `f16` to override the automatic choice for this server.

[benchmark_hexagon.py](benchmark_hexagon.py) compares the two transports through the same bridge. After one warm-up, five streaming requests per transport used a 4096 context, burst mode, temperature zero and a 64-token cap. Median wall times on this machine were as follows.

| Runtime | First visible text | Complete response |
| --- | ---: | ---: |
| GenieX v0.12.0 | 301 ms | 1,589 ms |
| Pinned llama-server with FP16 KV | 336 ms | 1,625 ms |

#### Qwen3.5 and Gemma 4 text chat

For a fast local chat, start with [Qwen3.5 2B](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF). The same launcher accepts [Qwen3.5 4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) or [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf). Choose the Q4_0 checkpoint and set the Studio context to 4096 to reproduce the settings below.

```powershell
$model = "unsloth/Qwen3.5-2B-GGUF:Q4_0"
geniex pull $model --skip-update
.\run_hexagon.ps1 -Mode Benchmark -Checkpoint $model -Runs 3
.\run_hexagon.ps1 -Mode Benchmark -Checkpoint $model -Runs 3 -DirectOnly -KVSweep
```

GenieX may download an image projector alongside the text weights. The pinned server skips the projector. Use the same GenieX data directory for downloading and benchmarking. The other checkpoint names are `unsloth/Qwen3.5-4B-GGUF:Q4_0` and `google/gemma-4-E2B-it-qat-q4_0-gguf:Q4_0`.

The following direct measurements isolate the KV change at a fixed 512-token physical batch. Values are median decode tokens/s over three warm requests at 4096 context, temperature zero, 618–621 input tokens and a 32-token cap. All six configurations returned 31 for 12 + 19. Layer counts are from llama.cpp. Host buffers and CPU work still exist even with full placement.

| Q4_0 checkpoint | Layers offloaded | Q8_0 KV | FP16 KV | Free GiB for auto at 4K | Tuned batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 2B | 25/25 | 28.14 | 30.21 | 2.5 | 1024 |
| Qwen3.5 4B | 33/33 | 13.18 | 14.09 | 4.0 | 1024 |
| Gemma 4 E2B QAT | 36/36 | 20.65 | 25.11 | 4.5 | 512 |

The pinned server applies these profiles only to the exact checkpoints above with full placement and sufficient free RAM. With FP16 KV, increasing the physical batch from 512 to 1024 raised prompt processing from 1020 to 1145 tokens/s on 2B and from 457 to 496 on 4B. Conversation checkpoints remain enabled. The launcher leaves machine-wide settings unchanged.

Warm chat via the bridge gave the following medians for three streaming requests per configuration with a 64-token cap. These times include prompt processing and streaming. They exclude model loading. GenieX remains the default. The two Qwen3.5 pinned configurations use a batch of 512 for the original Q8_0 baseline and 1024 for the tuned FP16 run.

| Model | GenieX | Pinned baseline | Pinned tuned | Tuned first visible text |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5 2B | 2.62 s | 2.93 s | 2.67 s | 589 ms |
| Qwen3.5 4B | 5.64 s | 6.24 s | 5.74 s | 1305 ms |
| Gemma 4 E2B QAT | 2.80 s | — | 2.82 s | 311 ms |

#### Longer text prompts

For a longer input, `-Inventory` asks the model to retrieve a project code from 430 entries. The benchmark reports hits and timings and exits with an error if any reply, including warm-up, misses the code. This checks one retrieval task and does not measure general model quality.

```powershell
.\run_hexagon.ps1 -Mode Benchmark -Checkpoint $model -ContextSize 8192 -Inventory -DirectOnly -KVSweep -Runs 2
```

These direct-server measurements use the same inventory. Values are medians of three warm requests with a 64-token cap for 2B and two with a 32-token cap for 4B and Gemma. Compare the cache settings within each row. The launcher uses a 64-token cap for the end-to-end chat test.

| Model | Input tokens | Q8_0 decode, tokens/s | FP16 decode, tokens/s | Free GiB for auto at 8K |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5 2B | 5556 | 18.86 | 28.49 | 2.75 |
| Qwen3.5 4B | 5556 | 8.20 | 12.98 | 4.25 |
| Gemma 4 E2B QAT | 5552 | 15.05 | 24.33 | 4.75 |

At 8K, the physical batch is 1024 on Qwen3.5 4B and 512 on 2B and Gemma. Qwen3.5 2B sometimes missed the code at a batch of 1024. Reducing it to 512 gave eight hits in eight direct trials across the two cache settings. A separate bridge run also retrieved the code in all eight replies, including warm-ups. Median end-to-end time for the three timed replies per setting fell from 8.81 s with Q8_0 to 6.99 s with FP16. This is a small sample.

The memory thresholds control automatic tuning after the bridge chooses a context. Its placement planner can limit context further when free memory is low. For contexts above 8192 tokens, partial placement or other quantizations, the default is to inherit cache settings and use a 512-token batch. After unloading a model, the bridge allows up to five seconds for Windows to release buffers if memory is tight.

`-Mode Benchmark` compares GenieX with the automatic profile. `-DirectOnly` skips GenieX serving. `-KVSweep` explicitly tests Q8_0 and FP16 instead of automatic KV selection. Check that the reported batch and layer placement match before comparing runs. `-ContextSize` sets the benchmark context. The benchmark rejects incomplete streams and changed placement or context, and only reports a decode rate when the server supplies native timing data.

---

## Where to Find NPU in Unsloth Studio's UI

Unsloth Studio surfaces NPU controls inside existing views (rather than a separate sidebar tab):

1. **Model Hub (`Hub`) → Format Filter Dropdown → `NPU`:** Next to `Recommended`, `GGUF`, `Safetensors`, `MLX`, and `Fine-tune ready`, select **`NPU`** to enable the runtime and download curated Hexagon NPU models (`unsloth/Qwen3-0.6B-NPU`, `Llama-3.2`, `gemma-3`, etc.).
2. **Chat → Model Picker → `NPU` Filter Pill / Section:** Click the model selector in the Chat composer, choose the **`NPU`** format pill (`All | GGUF | MLX | Safetensors | NPU`) or scroll to the **`NPU`** section, and pick your downloaded model.
3. **Chat Settings & Hardware Monitor:** When an NPU model is active, Chat Settings exposes **Power Mode** (`Power saver` / `Balanced` / `Performance` / `Turbo`), and the Hardware Monitor shows live **Qualcomm Hexagon NPU** utilization.

---

## Customizing the NPU Model Catalog & Local GGUF Converter

### Moon-Beam 1, 2 and 3

Open the NPU catalog in Studio and choose one of these text models. The bridge requests a specific file at a pinned Hugging Face revision. It checks free space on the cache volume first and verifies that GenieX lists the download before reporting success. Sizes below cover text weights only. Leave room for Windows paging and temporary files.

| Model | Studio repository | Quant | GB | Snapdragon X1-26-100, 16 GB |
| --- | --- | --- | ---: | --- |
| 1 · 8B A1B | [Moon-Beam-8B-A1B-NPU](https://huggingface.co/tablinum/Moon-Beam-8B-A1B-NPU) | `Q4_0` | 4.71 | Studio chat and direct Hexagon tested |
| 1 · 8B A1B | [Moon-Beam-8B-A1B-GGUF](https://huggingface.co/tablinum/Moon-Beam-8B-A1B-GGUF) | `Q4_K_M` | 4.94 | Main weights, separate MTP file excluded |
| 1 · 16B A3B | [Moon-Beam-16B-A3B-GGUF](https://huggingface.co/tablinum/Moon-Beam-16B-A3B-GGUF) | `IQ4_XS` | 9.67 | Metadata checked, 8K context ceiling |
| 2 · 8B A1B | [Moon-Beam-2-8B-A1B-GGUF](https://huggingface.co/tablinum/Moon-Beam-2-8B-A1B-GGUF) | `IQ4_XS` | 4.29 | Single-pass release, Studio chat and direct Hexagon tested |
| 2 · 8B A1B preview | [Moon-Beam-2-8B-A1B-NPU-Research-Preview](https://huggingface.co/tablinum/Moon-Beam-2-8B-A1B-NPU-Research-Preview) | `Q4_0` | 4.48 | Separate research weights, direct Hexagon tested |
| 3 · 35B A3B | [Moon-Beam-3-35B-A3B-GGUF](https://huggingface.co/tablinum/Moon-Beam-3-35B-A3B-GGUF) | `IQ1_S` | 21.27 | Experimental, metadata and placement tested only |

**Moon-Beam 2** can repeat under greedy decoding. For the single-pass release, start with temperature 1, top-p 0.95 and top-k 20. The benchmark applies these values automatically. Studio keeps your settings. Files marked `-LOOP` require [a separate runtime](https://github.com/chadstthomas-svg/llama.cpp/releases/tag/mbloop-b2). The importer checks Moon-Beam filenames and uses the Python `gguf` package to reject loop tensors and incomplete exports.

**Moon-Beam 3** needs Qwen4 tokenizer support. GenieX 0.12.0 with llama.cpp hash `93cf736` rejects that tokenizer. On this version, use [the opt-in ARM64 build](build_hexagon.ps1) and launch Studio with `.\run_hexagon.ps1` before selecting the model. The revised build accepted the vocabulary and tensor layout in metadata-only mode. Full generation and vision remain untested. On a 16 GB system, the planner caps context at 4,096 and relies on SSD-backed memory mapping. Mixed IQ weights can use CPU kernels and may be slow.

**Short direct-server measurements** used one warmup and one timed 64-token reply at 4,096 context. Moon-Beam 1 `Q4_0` reached 25.6 tokens/s with 4,237 MiB allocated on HTP0. Moon-Beam 2 `IQ4_XS` reached 13.5 tokens/s with 224 MiB on HTP0. The separate Moon-Beam 2 preview `Q4_0` reached 26.8 tokens/s with 4,134 MiB on HTP0. Buffer sizes show where the runtime stored weights. They do not measure the fraction of operations on the NPU.

After downloading the release in Studio, close Studio before benchmarking. Use the same cache for both steps. To reclaim the space, delete that model in Studio or use the last command below.

```powershell
$checkpoint = "tablinum/Moon-Beam-2-8B-A1B-GGUF:IQ4_XS"
.\run_hexagon.ps1 -Mode Benchmark -Checkpoint $checkpoint -Runs 1 -DirectOnly
geniex remove $checkpoint --skip-update
```

### Add Any Hugging Face / Local Model (`convert_to_hexagon.py`)

Qualcomm GenieX's `ggml-hexagon` backend accelerates standard `Q4_0`, `Q8_0`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `IQ4_NL`, and `MXFP4` GGUFs directly on Hexagon `HTP0` without AMD's `.q4nx` shape allowlist. Use [convert_to_hexagon.py](convert_to_hexagon.py) to convert any local or Hugging Face GGUF to Hexagon-native `Q4_0` (with `Q8_0` output/embedding tensors) and register it in GenieX + Unsloth Studio:

```powershell
# Convert a Hugging Face model (resumable download + Q4_0 conversion + GenieX registration)
& "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe" .\convert_to_hexagon.py `
  --hf-repo tablinum/Moon-Beam-8B-A1B-GGUF `
  --hf-file Moon-Beam-8B-A1B-Q4_K_M.gguf `
  --quant Q4_0 --also-register-source

# Register an SSD-offloaded MoE model alongside its MTP speculative draft head
& "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe" .\convert_to_hexagon.py `
  --hf-repo unsloth/gemma-4-26B-A4B-it-GGUF `
  --hf-file gemma-4-26B-A4B-it-UD-IQ4_NL.gguf `
  --hf-mtp-file MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf `
  --name unsloth/gemma-4-26B-A4B-it-NPU --no-convert

# Convert any local GGUF file (F16 / BF16 / Q4_K_M / IQ3_XXS / Studio export)
& "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe" .\convert_to_hexagon.py C:\path\to\model.gguf --quant Q4_0

# Auto-discover & register all GGUF exports in %USERPROFILE%\.unsloth\studio\exports\
& "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe" .\convert_to_hexagon.py --scan-exports --auto-quantize
```

All Hexagon-ready GGUFs exported under `%USERPROFILE%\.unsloth\studio\exports\` are also **auto-discovered** via zero-copy NTFS hardlinks whenever Unsloth Studio refreshes the NPU catalog.

Verified `tablinum/Moon-Beam-8B-A1B-GGUF` (`8B total / 1B active` `bailingmoe3` MoE, 4K context) throughput on Snapdragon X (`X1-26-100` Hexagon `HTP0`):

| Precision | Size on Disk | Prefill Speed | Decode Speed | Reasoning & Tool Calling |
| :--- | :---: | :---: | :---: | :--- |
| **`Q4_0` (Converted via `convert_to_hexagon.py`)** | `4.71 GB` | **111.2 – 131.4 tok/s** | **27.3 – 27.9 tok/s** | `think=on/off` verified |
| **`Q4_K_M`** | `4.94 GB` | **103.3 – 123.1 tok/s** | **26.0 – 26.3 tok/s** | `think=on/off` verified |

### Curated Catalog (`models.json` — 31 Presets)

Edit `%USERPROFILE%\.unsloth\qualcomm-npu-bridge\models.json` to add any Hugging Face `<org>/<repo>:Q4_0` GGUF repository:

```json
{
  "checkpoint": "unsloth/Qwen3-4B-GGUF:Q4_0",
  "hf_repo": "unsloth/Qwen3-4B-NPU",
  "size_gb": 2.38,
  "max_context_window": 32768,
  "labels": ["chat", "reasoning", "tool-calling"]
}
```

Any model you pull directly via `geniex pull <repo>:Q4_0` in the terminal is also automatically discovered and listed in Unsloth Studio's NPU catalog.

---

## Maintenance & Reverting

- **Check shim status & verify Studio files are clean stock:**
  ```powershell
  & "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe" "$env:USERPROFILE\.unsloth\qualcomm-npu-bridge\apply_patch.py" --status
  ```
- **Temporarily disable for a single session without removing:** Set `UNSLOTH_QUALCOMM_NPU_DISABLE=1` in the environment.
- **Reinstall if you recreate the Unsloth Studio virtualenv from scratch:**
  ```powershell
  & "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe" "$env:USERPROFILE\.unsloth\qualcomm-npu-bridge\apply_patch.py" --apply
  ```
- **Remove the shim cleanly (or delete `Lib\site-packages\unsloth_qualcomm_npu_bridge.pth`):**
  ```powershell
  & "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe" "$env:USERPROFILE\.unsloth\qualcomm-npu-bridge\apply_patch.py" --revert
  ```

## License

AGPL-3.0-only (matching Unsloth Studio).
