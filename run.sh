#!/bin/sh
# Build SeedOS and boot it in QEMU.
#
#   ./run.sh           QEMU window shows the graphic shell; type and click in the
#                      window (the terminal works too: it's the serial console).
#                      Drag the window bigger (or ⌘F for full screen): the
#                      picture scales to fit.
#   ./run.sh --serial  no window; everything in this terminal
#
# In the terminal: Ctrl-C stops the running SeedOS program (back to seed>).
#                  Ctrl-A then X quits QEMU (shuts SeedOS down).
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
cp models/*.bin "$ESP/" 2>/dev/null || echo "Note: story model files are missing in models/ (see next steps.md)"

# Exactly ONE chat model goes on the boot disk (the loader preloads everything
# into memory). Default: the biggest .gguf in models/. Pick another with
#   MODEL=models/qwen2.5-coder-0.5b-instruct-q8_0.gguf ./run.sh
rm -f "$ESP"/*.gguf
MODEL="${MODEL:-$(ls -S models/*.gguf 2>/dev/null | head -1)}"
if [ -n "$MODEL" ]; then
  echo "== Chat model: $MODEL"
  cp "$MODEL" "$ESP/"
fi

# Turn the folder into a real FAT32 disk image (QEMU's folder-as-disk
# shortcut stops at ~500 MB; the models are bigger).
tools/mkdisk/target/release/mkdisk "$ESP" build/disk.img

# The data disk: SeedOS's own files (/apps, /home, /system). Created once from
# the data/ template and then KEPT between runs — it's where SeedOS saves things.
# To start over: rm build/data.img
if [ ! -f build/data.img ]; then
  echo "== Creating data disk (first run)"
  tools/mkdisk/target/release/mkdisk data build/data.img
fi

FIRMWARE="$(brew --prefix qemu)/share/qemu/edk2-aarch64-code.fd"
# CPU cores for SeedOS (the M1 has 4 fast "performance" cores): CPUS=2 ./run.sh
COMMON="
  -machine virt -accel hvf -cpu host -m ${MEMORY:-4G} -smp ${CPUS:-4}
  -drive if=pflash,format=raw,readonly=on,file=$FIRMWARE
  -drive if=none,id=disk,format=raw,file=build/disk.img
  -device virtio-blk-pci,drive=disk
  -drive if=none,id=data,format=raw,file=build/data.img
  -device virtio-blk-device,drive=data
  -device virtio-rng-device
  -netdev user,id=net0 -device virtio-net-device,netdev=net0
  -device virtio-keyboard-device -device virtio-tablet-device
  -global virtio-mmio.force-legacy=false
"

echo "== Booting"
if [ "$1" = "--serial" ]; then
  exec qemu-system-aarch64 $COMMON -nographic
else
  exec qemu-system-aarch64 $COMMON \
    -device ramfb -display cocoa,zoom-to-fit=on \
    -serial mon:stdio
fi
