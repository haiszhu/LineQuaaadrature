// The kernel source, compiled when the kernels are created: the Command Line
// Tools carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _ssq16_metal_source
_ssq16_metal_source:
    .incbin "ssq.metal"
    .byte 0
    .globl _ssq16_metal_source_r32
_ssq16_metal_source_r32:
    .incbin "ssq_r32.metal"
    .byte 0
