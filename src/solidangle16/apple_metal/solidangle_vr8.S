// The source of step 6 at order 8, compiled on the device.
    .section __TEXT,__const
    .globl _solidangle8_metal_source
_solidangle8_metal_source:
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot16/apple_metal/layerpot_vr8.metal"
    .incbin "../../rootfinder16/apple_metal/roots_vr8.metal"
    .incbin "../../ssqmoments16/apple_metal/ssq_vr8.metal"
    .incbin "angle_vr8.metal"
    .byte 0
