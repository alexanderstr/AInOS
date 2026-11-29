# SeedOS kernel

## Boot
The SeedOS loader (a UEFI program) places this kernel at 0x4800_0000, calls
ExitBootServices, and jumps to `_start` with the BootInfo address in x0.
`_start` masks interrupts, sets up a 1 MB stack and calls `kernel_main`.

## Parts
| File | Job |
|---|---|
| main.rs | entry point, shell commands |
| console.rs | text to serial + screen; line input from serial and the window keyboard; plain text console (fallback) |
| desktop.rs | the graphic shell: chat, input box, tabs, app panel, focus, mouse |
| canvas.rs | drawing: back buffer, clipping, dirty-rectangle flush, mouse pointer |
| input.rs | virtio-input: keyboard (US layout) and tablet (absolute mouse) |
| uart.rs | PL011 serial port driver |
| heap.rs | bump allocator over the largest free memory region |
| exceptions.rs | vector table + crash report |
| timer.rs | ARM generic timer: time, idle events |
| smp.rs | wakes the other CPU cores (PSCI) and runs them as LLM workers |

## Shell commands
ai, ls, cat, inspect, mem, clear, crash, echo, help.

## Limits (v0.1)
Extra cores only run LLM work, interrupts off, memory is only freed for the latest allocation,
one app at a time in the graphic shell (the chat waits while an app waits for input), device addresses fixed for QEMU's `virt` machine.
