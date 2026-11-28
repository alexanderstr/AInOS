# Open Questions

## Booting on real hardware (deferred — QEMU only for now)
- Ainos is ARM64 and runs in QEMU on the Mac. Booting directly on Apple Silicon hardware is very hard (Apple's boot chain, undocumented hardware — see the Asahi Linux project for scale). Is real hardware ever a goal, or is "Ainos runs in a VM" enough?
- If we ever want a real PC (x86_64), Phase 1 code ports almost as-is; Phase 2 needs a new chip layer (~2k lines).
