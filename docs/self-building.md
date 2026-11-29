# SeedOS builds itself

**Goal:** you describe what you want in plain language; SeedOS writes the program,
checks it, asks you, saves it, remembers it, and runs it — and later changes it
on request. Step by step, the OS gets built inside the OS.

## Layers

```
AI-built programs (.aex)   calculator · file manager · ...     ← the AI writes and rewrites these
Builder · Router           lib/brain                            ← AI logic (proposes)
Runtime                    lib/script (SeedOS Python)            ← runs programs safely
Kernel (native Rust)       memory · cores · disk · console · LLM ← small, stable, built on the Mac
```

The kernel stays small and is built on the Mac. Everything above it is what the
AI can write. Over time, more of the OS moves up into programs.

## The flow

```
you type a line
  → known command? (ls, apps, run, ai, ...)        → run it
  → a program's name? ("calculator")               → run it
  → otherwise: Router decides
       rules first: "start calculator" → run · "make a ... app" → create · "...?" → answer
       unclear: the model picks from numbered options (scores, corrected for its bias),
                and you confirm with one key
  → create: Builder → model writes code → interpreter checks it → error? send it back,
            retry (max 3) → name → you approve → /apps/<name>.aex → run now?
  → run:    /apps/<name>.aex → manifest (kind, runtime) → SOURCE → interpreter
  → answer: the assistant answers in text
```

The model **proposes**; the kernel **decides** and asks you before saving.

## Program files

AI-built programs are AEX files with text sections only:

| Section | Content |
|---|---|
| MANIFEST | name, version, `runtime = "seed-python"`, summary, `requires`, origin |
| INTENT | your request |
| HISTORY | prompts that produced this version |
| SOURCE | the program (SeedOS Python) |
| CODE (seed-bytecode) | SOURCE compiled to bytecode: a cache, rebuilt when SOURCE changes |

No machine code: SOURCE is the program. When it runs, SeedOS uses the saved
bytecode if it matches SOURCE, otherwise compiles it again and saves it (see
aex-format.md).

## SeedOS Python (lib/script)

A Python subset: numbers, strings, lists, dicts, if/while/for, def, try/except,
f-strings, lambda, list comprehensions, the common built-ins and methods.
No import, classes, `with` — the parser says so clearly, which lets the builder
feed the error back to the model. Programs reach the system only through the
kernel's `Host` (today: print, input; Ctrl-C stops a program).

## Storage

Two disks: the **boot disk** (read-only at runtime: loader, kernel, models) and
the **data disk** (`build/data.img`, FAT32, kept between runs): `/apps`, `/home`,
`/system`. Kernel driver: virtio-mmio block device; file system: lib/fat32.
Delete `build/data.img` to start over.

## Milestones

1. ✅ "Write and save a calculator": interpreter, data disk, builder, router, run.
2. "Write a two-panel file manager": bigger model (Qwen2.5-Coder 1.5B, longer
   context), program API for screen / keys / files, checked against `requires`.
3. ✅ "Add a feature to it": `add powers to calc` → the builder gets the current
   code + intent and writes the complete new version → check + trial run → diff
   (+/- lines) → you approve → saved as the next version (1.0.0 → 1.1.0). INTENT
   gets the change appended, HISTORY a new entry with a parent fingerprint; the old
   file goes to `/apps/.versions/<name>-<version>.aex`. Commands: `history <name>`,
   `undo <name>`, `restore <name> <version>`.
4. "Load it with SeedOS": settings + autostart.

## Known limits (milestone 1)

- The 0.5B model writes simple programs and doesn't always follow every rule
  (the calculator ignores `quit`). Milestone 2 moves to the 1.5B model.
- Ambiguous requests need a one-key confirmation.
- Each `ai` question is answered fresh (no conversation memory yet).
