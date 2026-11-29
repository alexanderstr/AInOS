/*
 * Memory layout of the SeedOS kernel.
 *
 * The kernel lives at a fixed address: 0x4800_0000 (128 MB into the QEMU
 * machine's RAM, which starts at 0x4000_0000). The loader puts it there.
 */
ENTRY(_start)

SECTIONS
{
    . = 0x48000000;
    __kernel_start = .;

    .text : {
        KEEP(*(.text.boot))      /* _start must come first */
        *(.text.vectors)         /* exception vector table */
        *(.text .text.*)
    }
    .rodata : ALIGN(16) { *(.rodata .rodata.*) }
    .data   : ALIGN(16) { *(.data .data.*) *(.got .got.*) }
    .bss    : ALIGN(16) { *(.bss .bss.*) *(COMMON) }   /* zero-filled by the loader; includes the stacks */
    __kernel_end = .;

    /DISCARD/ : { *(.comment) *(.note .note.*) *(.eh_frame .eh_frame_hdr) }
}
