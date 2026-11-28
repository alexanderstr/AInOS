#!/bin/sh
# Build Ainos and boot it in QEMU.
#
#   ./run.sh           opens a QEMU window (screen + keyboard)
#   ./run.sh --serial  no window; output appears in this terminal (Ctrl-A then X to quit)
set -e
cd "$(dirname "$0")"

export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
cargo build --release

# QEMU shows build/esp to Ainos as a FAT disk. UEFI automatically boots
# the file at EFI/BOOT/BOOTAA64.EFI (the standard path on 64-bit ARM).
mkdir -p build/esp/EFI/BOOT
cp target/aarch64-unknown-uefi/release/ainos.efi build/esp/EFI/BOOT/BOOTAA64.EFI

# Also put on the disk: everything in os/disk/, plus the model files.
cp disk/* build/esp/
cp ../models/*.bin build/esp/ 2>/dev/null || echo "Note: no model files in ../models (see next steps.md)"

FIRMWARE="$(brew --prefix qemu)/share/qemu/edk2-aarch64-code.fd"

COMMON="
  -machine virt -accel hvf -cpu host -m 3G
  -drive if=pflash,format=raw,readonly=on,file=$FIRMWARE
  -drive if=none,id=esp,format=raw,file=fat:rw:build/esp
  -device virtio-blk-pci,drive=esp
"

if [ "$1" = "--serial" ]; then
  exec qemu-system-aarch64 $COMMON -nographic
else
  exec qemu-system-aarch64 $COMMON \
    -device ramfb \
    -device qemu-xhci -device usb-kbd \
    -serial stdio
fi
