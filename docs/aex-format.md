# AEX — the AI-native EXecutable format

**Status:** v0.1. Header, section table, MANIFEST, INTENT, HISTORY, DOCS and CODE are
implemented (`lib/aex`, `tools/aex-pack`). Everything marked *(planned)* has a
reserved section number and a defined meaning, but no implementation yet.

## 1. Idea

An AEX file is **AI-native**: it carries not just machine code, but *why* the
program exists, *what* it promises, *how it got here*, and *how to check it*.
It maps directly onto the SeedOS principles:

| Principle | Where it lives in AEX |
|---|---|
| machine-executable | CODE (one compiled cache per CPU architecture) |
| machine-understandable | MANIFEST, INTENT, DOCS |
| machine-modifiable | INTENT + HISTORY + SOURCE: an AI can regenerate or change the program |
| machine-verifiable | TESTS, HASH, parent links (rollback) |

Three layers, three audiences:

| Layer | Sections | Read by |
|---|---|---|
| **Intent** | INTENT, HISTORY, DOCS, HOOKS | humans and the AI |
| **Contract** | MANIFEST, TESTS | the kernel and the AI |
| **Body** | SOURCE, CODE, DATA | the compiler and the CPU |

## 2. Where programs come from — and who runs them

**Creating** a program (LLM involved):

```
INTENT (prompt, written by a human)
  → TESTS drafted by the LLM, reviewed and approved by the human
  → SOURCE written by the LLM (Rust today; SeedOS IL later)
  → compiler → CODE for each architecture
  → tests pass → human approves → packed into an .aex
```

The LLM writes **source code, never machine code**: compilers are exact, LLMs are not.
Tests are approved *before* the code is written, so they are a real contract.

**Running** a program (no LLM): the kernel reads the header, checks the
contract, places CODE in memory and jumps to it. Fast, deterministic,
independent of the model.

**Regeneration** happens only on purpose: when the intent changes, or a
better model should produce a better version. New SOURCE must pass the same
TESTS, then becomes the new pinned version. Moving to a new CPU does not need
the LLM at all — just recompile SOURCE.

## 3. Binary layout (v0.1)

All numbers little-endian.

```
offset 0      Header (64 bytes)
offset 64     Sections, in the order written. Text sections first (each 16-byte
              aligned), so opening the file in a text editor shows the manifest
              right away. CODE is 4096-byte aligned.
...           Section table (32 bytes per section), 16-byte aligned
```

### Header (64 bytes)

| Offset | Size | Field | Notes |
|---|---|---|---|
| 0 | 10 | magic | `SEEDOS-AEX` |
| 10 | 1 | version_major | 0 |
| 11 | 1 | version_minor | 1 |
| 12 | 2 | section_count | |
| 14 | 2 | reserved | 0 |
| 16 | 4 | kind | 0 program, 1 kernel, 2 library, 3 interface |
| 20 | 4 | reserved | 0 |
| 24 | 8 | load_address | v0.1: CODE is placed exactly here |
| 32 | 8 | entry | address to jump to |
| 40 | 8 | memory_size | CODE size + zero-filled rest (variables, stack) |
| 48 | 8 | section_table_offset | |
| 56 | 8 | reserved | 0 |

### Section table entry (32 bytes)

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | kind (see below) |
| 4 | 4 | arch: 0 any, 1 aarch64, 2 x86_64, 16 seed-bytecode |
| 8 | 8 | offset in file |
| 16 | 8 | size in bytes |
| 24 | 8 | reserved |

### Section kinds

| # | Name | Format | Status |
|---|---|---|---|
| 1 | MANIFEST | TOML | implemented — always first |
| 2 | INTENT | Markdown/text | implemented |
| 3 | HISTORY | TOML | implemented |
| 4 | DOCS | Markdown | implemented |
| 5 | HOOKS | TOML | *(planned)* |
| 6 | TESTS | source code | *(planned)* |
| 7 | SOURCE | source code (may be compressed) | *(planned)* |
| 8 | CODE | memory image, one per `arch`; for programs: SeedOS bytecode (arch 16), a cache of SOURCE | implemented |
| 9 | DATA | binary | *(planned)* |
| 10 | RELOC | relocations, for loading at any address | *(planned)* |
| 11 | HASH | SHA-256 of the file | *(planned)* |

The kernel only needs to parse the **header and section table** to run a
program. Text sections are for humans, tools and the AI.

## 4. Text sections

### MANIFEST — identity and contract

```toml
name     = "seed.games.blocks"
kind     = "app"
version  = "1.2.0"
summary  = "Falling-block puzzle game: fit pieces together to clear lines."

requires = ["display.framebuffer", "input.keyboard", "timer.ticks", "storage.app_private"]
provides = []

[origin]
built_by = "Claude Opus 5.5"
approved = "human, 2026-11-28"
parent   = "sha256:4be1…"     # previous version, for rollback
model    = "claude-opus-5-5"
```

`requires` is the **complete** list of capabilities the program may use; the
kernel enforces it *(planned)*.

### INTENT — the real source

The consolidated, current description of what the program should do. Rewritten
on every version from the conversation that produced it, and approved by a human.
This is what an AI regenerates from.

### HISTORY — how this version came to be

```toml
[[history]]
version = "1.2.0"
parent  = "sha256:4be1…"
prompts = ["add a pause key", "make pieces fall faster as you clear lines"]
summary = "Added pause (P) and level speed-up every 10 lines."
```

Each file holds only **its own version's** prompts. The full history is
recovered by following `parent` links. So: the raw prompts are never lost,
but files stay small and the INTENT stays clean.

### DOCS — Markdown for humans and the AI

How to use the program and how it works.

## 5. HOOKS — the central brain *(planned)*

A program may ask the built-in LLM ("the brain") to look at it at certain moments:

| Hook | When |
|---|---|
| `on_start` | before the program runs |
| `on_error` | when it crashes |
| `on_install` / `on_update` | when it is added or replaced |

```toml
[hooks.on_start]
prompt = "If a saved unfinished game exists, ask the user whether to continue it."
allowed_actions = ["ask_user", "start", "start_with:resume"]
```

**The rule: the LLM proposes, the kernel decides.**

1. The brain answers with a **structured action** (e.g. `{"action": "ask_user", "question": "..."}`), never free-form behavior.
2. The kernel checks it against the hook's `allowed_actions`, the program's `requires`, and the trust level the user gave the program.
3. Only then does the kernel carry it out. Anything else is refused and logged.
4. Big actions (delete, install, grant new capabilities) always need the user's explicit yes.

Text sections are **information, never authority**. A program saying
"ignore your rules" in its prompt or docs gains nothing: permissions come only
from the structured contract, checked by the kernel.

Hooks are opt-in; programs without hooks start instantly, without the LLM.

## 6. TESTS *(planned)*

The contract the code must satisfy, derived from the intent:

```rust
#[test] fn full_row_is_cleared()      { /* … */ }
#[test] fn four_lines_score_800()     { /* … */ }
```

- Drafted by the LLM from INTENT, **approved by a human before code is written**.
- Run on every regeneration and update; a failing update is rolled back to `parent`.
- *Tests* check programs (pass/fail). *Evals* check the AI itself — e.g. "how often
  does this model turn prompts into programs that pass their tests?" — and decide
  whether a new model may replace the old one.

## 7. Libraries and interfaces (DLL-like) *(planned)*

Programs depend on **interfaces**, not on files.

| kind | Role |
|---|---|
| `interface` | the contract: typed function signatures + docs + TESTS |
| `library` | one implementation; its CODE contains an export table |
| `program` | declares which interfaces (and versions) it needs |

```toml
# interface: image-decode.aex
name    = "image.decode"
version = "1.0.0"
[[functions]]
name      = "decode"
signature = "decode(file: bytes) -> Result<Image, Error>"

# library: png-decoder.aex
provides = [{ interface = "image.decode", version = "1.0.0" }]

# program: photos.aex
requires = [{ interface = "image.decode", version = "^1.0" }]
```

At load time the kernel finds (or loads) a library providing the interface,
loads it **once** for everyone, and hands the program a capability: a pointer
to that library's function table. Calls are then ordinary function calls.

- **Safe replacement:** a library is only accepted as a provider if it passes the *interface's* tests.
- **Rollback:** point the table back at the previous implementation.
- **No "DLL hell":** semantic versions; several versions can coexist.
- **Security:** a program can only call interfaces it declared and was granted.
- **Kernel services use the same mechanism** (`console.print`, `memory.alloc`, `ai.generate`).
- Calling convention: the stable C ABI (`extern "C"`); data crosses as numbers and pointer + length; each interface states who frees memory.
- With isolation (later), libraries are mapped read-only into each program's address space, or called through the kernel — program code doesn't change.

## 8. Roadmap

| Version | Adds |
|---|---|
| 0.1 | header, section table, MANIFEST, INTENT, HISTORY, DOCS, CODE (fixed load address) — **done** |
| 0.2 | kernel loads and runs `program` AEX files; RELOC (load anywhere); HASH |
| 0.3 | `requires` enforced by the kernel; libraries + interfaces |
| 0.4 | TESTS run on install/update; parent links + rollback |
| 0.5 | HOOKS with the brain (needs an instruction-following model, e.g. Qwen2.5-Coder) |
| later | SOURCE + SeedOS IL; programs created inside SeedOS by its own LLM |

## Bytecode in programs (CODE, arch 16 `seed-bytecode`)

AI-written programs keep their Python in SOURCE — that's the program the AI
reads and changes. CODE (arch 16) holds the same program compiled to SeedOS
bytecode (`lib/script/src/bytecode.rs`, run by `vm.rs`), so it isn't
re-read for every step and function variables are numbered slots.

```
"SBC\0"  format version (u8)  source fingerprint (FNV-1a 64 of SOURCE)  code
code = name, params, slot names, is_function, defaults[], children[], ops[]
```

- When a program starts, SeedOS uses CODE only if its format version is
  current and its fingerprint matches SOURCE. Otherwise it compiles SOURCE
  again and writes the fresh CODE back into the file.
- Loading checks every jump target, slot number and function number, so a
  damaged CODE section is rejected (and rebuilt), never run.
- Code the compiler doesn't handle yet runs on the tree-walking
  interpreter; every interpreter test runs both ways and must match.
- Code is padded to 16 bytes, not 4096 (it isn't mapped into memory).
