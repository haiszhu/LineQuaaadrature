// The kernel source, compiled when the kernels are created: the Command Line
// Tools carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _rf16_metal_source
_rf16_metal_source:
    .incbin "roots.metal"
    .byte 0
    .globl _rf16_metal_source_r32
_rf16_metal_source_r32:
    .incbin "roots_r32.metal"
    .byte 0
