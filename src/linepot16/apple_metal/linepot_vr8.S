// The source of step 5 at orders 8 and 4, compiled on the device.
    .section __TEXT,__const
    .globl _linepot8_metal_source
_linepot8_metal_source:
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot16/apple_metal/layerpot_vr8.metal"
    .incbin "../../rootfinder16/apple_metal/roots_vr8.metal"
    .incbin "../../ssqmoments16/apple_metal/ssq_vr8.metal"
    .incbin "uniform_vr8.metal"
    .byte 0
    .globl _linepot4_metal_source
_linepot4_metal_source:
    .ascii "#define ORDER 4\n"
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr4.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot16/apple_metal/layerpot_vr8.metal"
    .incbin "../../rootfinder16/apple_metal/roots_vr8.metal"
    .incbin "../../rootfinder16/apple_metal/roots_vr4.metal"
    .incbin "../../ssqmoments16/apple_metal/ssq_vr8.metal"
    .incbin "../../ssqmoments16/apple_metal/ssq_vr4.metal"
    .incbin "uniform_vr4.metal"
    .byte 0
