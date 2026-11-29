Build the SeedOS kernel: the first code that runs after UEFI is gone.

- It receives a BootInfo from the SeedOS loader: the screen (framebuffer),
  the memory map, and files the loader read into memory beforehand.
- It drives the hardware itself: prints to the serial port and draws text on
  the screen with the SeedOS font; reads keys from the serial port and from
  the keyboard and mouse in the QEMU window.
- After boot it shows a graphic shell: a chat with SeedOS always on top, the
  running program below it, tabs to switch. If the screen is too small, a
  plain text console is used instead.
- It manages memory itself (the largest free region becomes the heap).
- It catches CPU exceptions and prints a clear crash report.
- It offers a small shell: list and show files, inspect AEX programs,
  show memory, and talk to the built-in language model with `ai`.
- Keep it small, readable and well commented; a human must be able to
  follow every part.
- The built-in language model is a coding assistant (a .gguf chat model,
  e.g. Qwen2.5-Coder). It is started during the boot splash, so `ai`
  answers right away; the story model is only a fallback.
- Use the hardware well: NEON vector instructions for the model's math, and
  every CPU core (started by the kernel itself) as workers for the model.
- Build itself: a request in plain language becomes a program (written by the
  model, checked by the interpreter, approved by the user, saved in /apps as
  an AEX file) that SeedOS remembers and runs again later.
- Change programs on request: the model rewrites the program, the user sees
  what changed and approves it, every version is kept (history, undo, restore).
