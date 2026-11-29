Build the Ainos kernel: the first code that runs after UEFI is gone.

- It receives a BootInfo from the Ainos loader: the screen (framebuffer),
  the memory map, and files the loader read into memory beforehand.
- It drives the hardware itself: prints to the serial port and draws text on
  the screen with the Ainos font; reads keys from the serial port.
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
