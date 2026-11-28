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
