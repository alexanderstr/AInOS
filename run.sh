#!/bin/sh
# Build Ainos and boot it in QEMU.
#
#   ./run.sh           QEMU window shows the screen; type in THIS terminal (serial console)
#   ./run.sh --serial  no window; everything in this terminal (Ctrl-A then X to quit)
#
# Boot chain: UEFI firmware → loader (BOOTAA64.EFI) → kernel.aex
set -e
cd "$(dirname "$0")"
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"

ESP=build/esp
mkdir -p "$ESP/EFI/BOOT"

echo "== Building Mac tools (aex-pack, mkdisk)"
(cd tools/aex-pack && cargo build --release -q)
(cd tools/mkdisk && cargo build --release -q)

echo "== Building kernel"
(cd kernel && cargo build --release -q)
tools/aex-pack/target/release/aex-pack \
  --elf kernel/target/aarch64-unknown-none/release/kernel \
  --kind kernel \
  --manifest kernel/aex/manifest.toml \
  --intent kernel/aex/intent.md \
  --history kernel/aex/history.toml \
  --docs kernel/aex/docs.md \
  -o "$ESP/kernel.aex"

echo "== Building loader"
(cd loader && cargo build --release -q)
# UEFI automatically boots EFI/BOOT/BOOTAA64.EFI (the standard path on 64-bit ARM).
cp loader/target/aarch64-unknown-uefi/release/loader.efi "$ESP/EFI/BOOT/BOOTAA64.EFI"

# Everything else on the disk: files from disk/, plus the model files.
cp disk/* "$ESP/"
cp models/*.bin models/*.gguf "$ESP/" 2>/dev/null || echo "Note: some model files are missing in models/ (see next steps.md)"

# Turn the folder into a real FAT32 disk image (QEMU's folder-as-disk
# shortcut stops at ~500 MB; the models are bigger).
tools/mkdisk/target/release/mkdisk "$ESP" build/disk.img

FIRMWARE="$(brew --prefix qemu)/share/qemu/edk2-aarch64-code.fd"
# CPU cores for Ainos (the M1 has 4 fast "performance" cores): CPUS=2 ./run.sh
COMMON="
  -machine virt -accel hvf -cpu host -m 3G -smp ${CPUS:-4}
  -drive if=pflash,format=raw,readonly=on,file=$FIRMWARE
  -drive if=none,id=disk,format=raw,file=build/disk.img
  -device virtio-blk-pci,drive=disk
"

echo "== Booting"
if [ "$1" = "--serial" ]; then
  exec qemu-system-aarch64 $COMMON -nographic
else
  exec qemu-system-aarch64 $COMMON \
    -device ramfb \
    -device qemu-xhci -device usb-kbd \
    -serial stdio
fi
