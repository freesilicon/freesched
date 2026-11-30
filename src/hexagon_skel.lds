/* Clean-room ELF32 Hexagon shared-object linker script matching the
 * Qualcomm Hexagon DSP rtld loader contract:
 *   - Segment #0: PT_LOAD at file offset 0 (R E, 4 KiB page aligned)
 *   - Segment #1: PT_LOAD (RW, 4 KiB page aligned)
 *   - Segment #2: PT_DYNAMIC (RW)
 * No PT_PHDR at Segment #0, no GNU_RELRO, no GNU_STACK, SysV DT_HASH only.
 */
PHDRS {
  text    PT_LOAD FILEHDR PHDRS FLAGS(5); /* PF_R | PF_X */
  data    PT_LOAD               FLAGS(6); /* PF_R | PF_W */
  dynamic PT_DYNAMIC            FLAGS(6); /* PF_R | PF_W */
}

SECTIONS {
  . = SIZEOF_HEADERS;

  .dynsym   : { *(.dynsym) }           :text
  .dynstr   : { *(.dynstr) }           :text
  .hash     : { *(.hash) }             :text
  .rela.dyn : { *(.rela.dyn) }         :text
  .rela.plt : { *(.rela.plt) }         :text
  .plt      : { *(.plt) }              :text
  .text     : { *(.text .text.*) }     :text
  .rodata   : { *(.rodata .rodata.*) } :text

  . = ALIGN(0x1000);

  .dynamic  : { *(.dynamic) }          :data :dynamic
  .got      : { *(.got) }              :data
  .got.plt  : { *(.got.plt) }          :data
  .data     : { *(.data .data.*) }     :data
  .sdata    : { *(.sdata .sdata.*) }   :data
  .bss      : { *(.bss .bss.* COMMON) } :data

  /DISCARD/ : {
    *(.note.gnu.build-id)
    *(.gnu.hash)
    *(.comment)
    *(.eh_frame)
  }
}
