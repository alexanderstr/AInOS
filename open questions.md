# Open Questions

## Booting on real hardware (deferred — QEMU only for now)
- Ainos is ARM64 and runs in QEMU on the Mac. Booting directly on Apple Silicon hardware is very hard (Apple's boot chain, undocumented hardware — see the Asahi Linux project for scale; their m1n1 + U-Boot path provides UEFI, so our loader could in principle run there). Is real hardware ever a goal, or is "Ainos runs in a VM" enough?
- If we ever want a real PC (x86_64), the loader and most of the kernel port easily; the CPU-specific parts (exceptions, timer, serial) need an x86 version.

## Kernel
- Device addresses (serial port at 0x0900_0000) are hard-coded for QEMU's `virt` machine. Read them from the device tree instead?
- The bare-metal kernel generates ~77 tokens/s vs ~100 under UEFI. Why? (cache/MMU settings left by firmware? `strict-align` on the aarch64-unknown-none target?)

## AEX
- Manifest syntax: TOML for now. Revisit if machine processing gets awkward.
- Include SOURCE in every program, or only reserve the slot? (decide when programs exist)
