# Next Steps — Ainos

**Goal:** Ainos boots in QEMU on the Mac, and I can chat with a local LLM that writes code.

**Setup:** Mac only · ARM64 · runs in QEMU · Rust · no HAL
**Boot chain:** UEFI → `loader` (UEFI program, splash screen) → `kernel.aex` (our own format, UEFI gone)
**Model target:** Qwen2.5-Coder-1.5B-Instruct, Q8 (~1.8 GB RAM; VM gets 3 GB)

**Test model (in `models/`, not in git):**
- `stories15M.bin` (58 MB): https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
- `tokenizer.bin` (424 KB): https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin

**Run it:** `./run.sh` (window shows the screen; type in the terminal) or `./run.sh --serial`

## Project layout
| Folder | What |
|---|---|
| `loader/` | UEFI loader: splash, preloads files, ExitBootServices, jumps to kernel |
| `kernel/` | the kernel (built into `kernel.aex`); `kernel/aex/` holds its manifest, intent, history, docs |
| `lib/aex` | the AEX format (spec: `docs/aex-format.md`) |
| `lib/bootinfo` | loader → kernel hand-over |
| `lib/gfx` | pixel drawing + the Ainos font |
| `lib/llm` | LLM engine (Rust port of llama2.c) |
| `tools/aex-pack` | Mac tool: compiled kernel → `.aex` |
| `disk/` | files that appear on Ainos's disk |

## Phase 1 — Boots and talks (done in UEFI)
- [x] 1. Install QEMU and Rust
- [x] 2. Hello world in QEMU
- [x] 3. Keyboard: type a line, echo it back
- [x] 4a. LLM engine on the Mac (`lib/llm`, ~110 tokens/s with stories15M)
- [x] 4. Load files from disk (byte-exact)
- [x] 5. Tiny LLM inside Ainos (`ai <text>`)

## Phase 2 — Own kernel and AEX (in progress)
- [x] AEX format v0.1 + `aex-pack` + spec (`docs/aex-format.md`)
- [x] Loader with "AInOS" splash and real progress bar; preloads all files; exits UEFI
- [x] Kernel without UEFI: serial + screen console (own font), bump heap, exception handler
- [x] Kernel shell: `ai`, `ls`, `cat`, `inspect`, `mem`, `clear`, `crash`, `echo`
- [ ] Keyboard in the QEMU window (virtio keyboard driver) — today input is serial only
- [ ] Kernel loads and runs `program` .aex files (AEX 0.2)
- [ ] Libraries + interfaces (AEX 0.3)
- [ ] Interrupts + timer, page tables (MMU), isolation, multi-core

## Phase 3 — Real coding model
- [ ] 6. Chat with Qwen2.5-Coder-0.5B, then 1.5B (GGUF, Q8, Qwen tokenizer, chat template)
- [ ] 7. Make it fast (NEON SIMD; the bare-metal kernel runs at ~77 tokens/s vs ~100 under UEFI — investigate)
- [ ] HOOKS with the brain (AEX 0.5)
