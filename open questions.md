# Open Questions

## Booting on real hardware (deferred — QEMU only for now)
- SeedOS is ARM64 and runs in QEMU on the Mac. Booting directly on Apple Silicon hardware is very hard (Apple's boot chain, undocumented hardware — see the Asahi Linux project for scale; their m1n1 + U-Boot path provides UEFI, so our loader could in principle run there). Is real hardware ever a goal, or is "SeedOS runs in a VM" enough?
- If we ever want a real PC (x86_64), the loader and most of the kernel port easily; the CPU-specific parts (exceptions, timer, serial) need an x86 version.

## Kernel
- Device addresses (serial port at 0x0900_0000) are hard-coded for QEMU's `virt` machine. Read them from the device tree instead?
- Speed gap bare-metal vs UEFI was `strict-align` (solved: kernel builds with `-C target-feature=-strict-align` and clears SCTLR_EL1.A). Rust warns that flag may become an error in a future release; fallback: load weight blocks with explicit `ld1` asm, or a custom target spec.

## AEX
- Manifest syntax: TOML for now. Revisit if machine processing gets awkward.
- Include SOURCE in every program, or only reserve the slot? (decide when programs exist)
