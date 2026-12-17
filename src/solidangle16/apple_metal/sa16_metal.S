// The kernel source, compiled when the kernels are created: the Command Line
// Tools carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _sa16_metal_source
_sa16_metal_source:
    .incbin "angle.metal"
    .byte 0
    .globl _sa16_metal_source_r32
_sa16_metal_source_r32:
    .incbin "angle_r32.metal"
    .byte 0
