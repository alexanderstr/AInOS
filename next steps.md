# Next Steps — Ainos MVP

**Goal:** Ainos boots in QEMU on the Mac, and I can chat with a local LLM that writes code.

**Setup:** Mac only · ARM64 · runs in QEMU · Rust · starts as a UEFI app · no HAL
**Model:** Qwen2.5-Coder-1.5B-Instruct, Q8 (~1.8 GB RAM; VM gets 3 GB)

**Test model (in `models/`, not in git):**
- `stories15M.bin` (58 MB): https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
- `tokenizer.bin` (424 KB): https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin

## Tools (bare minimum)
1. **Homebrew** — already installed
2. **QEMU** — `brew install qemu` (includes the ARM UEFI firmware)
3. **Rust** — rustup + `aarch64-unknown-uefi` target

## Steps
- [x] 1. Install QEMU and Rust
- [x] 2. Hello world: Ainos prints text in QEMU (`os/run.sh`)
- [x] 3. Keyboard: type a line, Ainos echoes it back
- [x] 4a. LLM engine: Rust port of llama2.c (`llm/`), runs on the Mac (`cargo run --release --example run`) — ~110 tokens/s with stories15M
- [x] 4. Load a file from disk — shell with `ls`, `cat`, `load`; model loads byte-exact (checksums match the Mac)
- [x] 5. Tiny LLM (~15M) generates text — `ai <text>` in the Ainos shell, ~100 tokens/s in QEMU
- [ ] 6. Chat with Qwen2.5-Coder-0.5B, then 1.5B
- [ ] 7. Make it fast (NEON SIMD)

**MVP done.** Later: become a real kernel (own interrupts, memory, drivers, multi-core) → Principles.md vision.
