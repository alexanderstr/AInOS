# Next Steps — SeedOS

**Goal:** SeedOS boots in QEMU on the Mac, and I can chat with a local LLM that writes code.

**Setup:** Mac only · ARM64 · runs in QEMU · Rust · no HAL
**Boot chain:** UEFI → `loader` (UEFI program, splash screen) → `kernel.aex` (our own format, UEFI gone)
**Model target:** Qwen2.5-Coder-1.5B-Instruct, Q8 (~1.8 GB RAM; VM gets 3 GB)

**Model files (in `models/`, not in git):**
- `qwen2.5-coder-0.5b-instruct-q8_0.gguf` (676 MB, the coding assistant): https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q8_0.gguf
- `stories15M.bin` (58 MB, fallback): https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
- `tokenizer.bin` (424 KB, for the fallback): https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin

**Run it:** `./run.sh` (graphic shell in the QEMU window: type and click there; the terminal works too) or `./run.sh --serial`

## Project layout
| Folder | What |
|---|---|
| `loader/` | UEFI loader: splash, preloads files, ExitBootServices, jumps to kernel |
| `kernel/` | the kernel (built into `kernel.aex`); `kernel/aex/` holds its manifest, intent, history, docs |
| `lib/aex` | the AEX format (spec: `docs/aex-format.md`) |
| `lib/bootinfo` | loader → kernel hand-over |
| `lib/gfx` | pixel drawing + the SeedOS font |
| `lib/llm` | LLM engine (Rust port of llama2.c) |
| `tools/aex-pack` | Mac tool: compiled kernel → `.aex` |
| `tools/mkdisk` | Mac tool: folder → FAT32 disk image |
| `lib/script` | SeedOS Python interpreter |
| `lib/fat32` | FAT32 read/write |
| `lib/brain` | builder, router, program packaging |
| `data/` | template for the data disk (`build/data.img`, kept between runs) |
| `disk/` | files that appear on SeedOS's disk |

## Phase 1 — Boots and talks (done in UEFI)
- [x] 1. Install QEMU and Rust
- [x] 2. Hello world in QEMU
- [x] 3. Keyboard: type a line, echo it back
- [x] 4a. LLM engine on the Mac (`lib/llm`, ~110 tokens/s with stories15M)
- [x] 4. Load files from disk (byte-exact)
- [x] 5. Tiny LLM inside SeedOS (`ai <text>`)

## Phase 2 — Own kernel and AEX (in progress)
- [x] AEX format v0.1 + `aex-pack` + spec (`docs/aex-format.md`)
- [x] Loader with "SeedOS" splash and real progress bar; preloads all files; exits UEFI
- [x] Kernel without UEFI: serial + screen console (own font), bump heap, exception handler
- [x] Kernel shell: `ai`, `ls`, `cat`, `inspect`, `mem`, `clear`, `crash`, `echo`
- [x] Keyboard in the QEMU window (virtio keyboard driver) — see Phase 5
- [ ] Kernel loads and runs `program` .aex files (AEX 0.2)
- [ ] Libraries + interfaces (AEX 0.3)
- [ ] Interrupts + timer, page tables (MMU), isolation, multi-core

## Phase 3 — Real coding model
- [x] 6a. Qwen2.5-Coder-0.5B in SeedOS: GGUF reader, Q8_0 math, Qwen2 network, byte-level BPE tokenizer, chat format; system prompt read during boot splash. ~3.7 tokens/s in SeedOS, ~5 on the Mac
- [x] 6b. Own FAT32 disk-image builder (`tools/mkdisk`) — models no longer fit QEMU's folder disk
- [ ] 6c. Qwen2.5-Coder-1.5B (~1.65 GB; needs more VM memory headroom and speed first)
- [x] 7. Make it fast: NEON + SDOT (`lib/llm/src/simd.rs`), worker pool (`lib/llm/src/parallel.rs`), extra cores woken via PSCI (`kernel/src/smp.rs`). SeedOS: 3.7 → ~60 tokens/s (4 cores); Mac: 5.6 → ~80
## Phase 4 — SeedOS builds itself (see `docs/self-building.md`)
- [x] Milestone 1: "make me a calculator" → written, checked, approved, saved in /apps, runs after reboot
  - `lib/script` (SeedOS Python interpreter), `lib/fat32`, `kernel/src/virtio.rs` (data disk), `lib/brain` (builder + router), `kernel/src/{shell,ai,apps}.rs`
- [ ] Milestone 2: two-panel file manager — Qwen2.5-Coder 1.5B + 8K context; screen/keys/files API checked against `requires`
- [x] Milestone 3: change programs — "add powers to calc" → rewritten, diff shown, approved, saved as 1.1.0; old versions in /apps/.versions; `history`, `undo`, `restore`
- [x] Programs can use files: `os`, `os.path`, `open()`, `with` (needs "files" in `requires`, asked when saving)
- [x] Qwen2.5-Coder 3B (Q4_0 + Q6_K) runs; 4K context
- [ ] Milestone 4: autostart — /system/settings, boot into a program
- [ ] Multi-turn chat (remember earlier questions)
- [ ] HOOKS with the brain (AEX 0.5)

## Phase 5 — Graphic shell (chat on top, app below)
Layout: chat history + input box (always visible) · tabs · current app. The chat
controls the OS (the existing router); apps run in the panel below.
- [x] 1. Input in the QEMU window: virtio keyboard + virtio tablet (`kernel/src/input.rs`); loader picks the biggest screen mode up to 1280x800 (QEMU ramfb: 1024x768)
- [x] 2. Drawing engine: back buffer, dirty-rectangle flush, clipping, mouse pointer (`kernel/src/canvas.rs`)
- [x] 3. Rust graphic shell (`kernel/src/desktop.rs`): chat + input box, tabs (click / F1 / F2), app panel, focus (Tab / click), scrolling (wheel / PgUp / PgDn); one app at a time. Plain text console kept as fallback
- [x] 4. Several apps at once (`kernel/src/tasks.rs`): one 2 MB stack per app; input(), sleep() and a 20 ms time slice switch back to the shell; chat usable while apps run; tab per app with x to close, F1..F9; `running`, `close <app>`, `switch to <app>`
- [x] 5. Graphic apps (`kernel/src/appscreen.rs`): `screen` module — width, height, clear, rect, line, text, key(seconds), click(seconds); `requires = ["screen"]` (added by the builder); picture shown whenever the app pauses. Qwen 3B wrote a working arrow-key game on the first try
- [ ] 6. The shell's layout and behavior as an AEX program (`/system/shell.aex`), Rust shell as safe mode, automatic rollback, recovery key

## Phase 6 — Faster programs, programs that work together
- [x] Bytecode (`lib/script/src/bytecode.rs` + `vm.rs`): compiled once, saved in the AEX CODE section with a source fingerprint, recompiled when SOURCE changes; tree interpreter as fallback; all tests run both ways. ~20–30% faster so far (whole-number fast paths, 24-byte values)
- [x] Programs start programs: `apps.start(name, arg)`, `apps.arg()` (needs "apps" in requires)
- [x] Home tab runs `/apps/files.aex` (file manager); `edit` opens files in its own tab
- [ ] Faster still: cache program-level variables in slots, fewer stack copies, superinstructions
- [ ] Milestone 4: choose the Home program and other start-up settings in /system/settings
