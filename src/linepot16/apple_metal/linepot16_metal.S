// The kernel source, compiled when the kernels are created: the Command Line
// Tools carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _linepot16_metal_source
_linepot16_metal_source:
    .incbin "uniform.metal"
    .byte 0
    .globl _linepot16_metal_source_r32
_linepot16_metal_source_r32:
    .incbin "uniform_r32.metal"
    .byte 0
    .globl _linepot16_swap_source
_linepot16_swap_source:
    .incbin "swap_vr16.metal"
    .byte 0
