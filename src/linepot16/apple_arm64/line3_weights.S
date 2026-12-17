// FP64 shared ZA, 64-byte streaming vector. Accumulation only: the inverse
// powers were formed by NEON before streaming mode (see line3_weights.c).
// One call handles one block of up to eight targets.
// x0=nq, x1=count (1..8), x2=powers K[nq][x7][8] (1/R, 1/R^3 and, when x7=3,
// 1/R^5, eight targets each), x3=packed w*P(n,nq), x4/x5/x6=contiguous
// effective weights for inverse powers 1/3/5 (n values per target row; x6 is
// not touched when x7=2), x7=number of powers (2 or 3).
// With three powers GL24 needs nine 8x8 tiles. The first pass fills eight;
// the ninth (power 5, columns 16..23) is replayed from K with four
// accumulators. Two powers fit in six.
.text
.macro store2 a,b,row,out
    mova z0.d,p0/m,za\a\()h.d[\row,0]
    mova z1.d,p0/m,za\b\()h.d[\row,0]
    st1d {z0.d},p0,[\out]
    st1d {z1.d},p0,[\out,#1,mul vl]
.endm
.macro store3 a,b,c,row,out
    store2 \a,\b,\row,\out
    mova z2.d,p0/m,za\c\()h.d[\row,0]
    st1d {z2.d},p0,[\out,#2,mul vl]
.endm
.macro core n
.globl _linepot16_accumulate\n
.p2align 4
_linepot16_accumulate\n:
    ptrue p0.d
    ptrue pn8.d
    zero {za}
    mov x9,x2
    mov x10,x3
    mov x11,x0
    cmp x7,#3
    b.ne Ltwo\@
Lsource\@:
    ld1d {z0.d-z1.d},pn8/z,[x9]
    ld1d {z2.d},p0/z,[x9,#2,mul vl]
    ld1d {z24.d-z25.d},pn8/z,[x10]
.if \n == 16
    fmopa za0.d,p0/m,p0/m,z0.d,z24.d
    fmopa za1.d,p0/m,p0/m,z0.d,z25.d
    fmopa za2.d,p0/m,p0/m,z1.d,z24.d
    fmopa za3.d,p0/m,p0/m,z1.d,z25.d
    fmopa za4.d,p0/m,p0/m,z2.d,z24.d
    fmopa za5.d,p0/m,p0/m,z2.d,z25.d
.else
    ld1d {z26.d},p0/z,[x10,#2,mul vl]
    fmopa za0.d,p0/m,p0/m,z0.d,z24.d
    fmopa za1.d,p0/m,p0/m,z0.d,z25.d
    fmopa za2.d,p0/m,p0/m,z0.d,z26.d
    fmopa za3.d,p0/m,p0/m,z1.d,z24.d
    fmopa za4.d,p0/m,p0/m,z1.d,z25.d
    fmopa za5.d,p0/m,p0/m,z1.d,z26.d
    fmopa za6.d,p0/m,p0/m,z2.d,z24.d
    fmopa za7.d,p0/m,p0/m,z2.d,z25.d
.endif
    add x9,x9,#192
    add x10,x10,#(8*\n)
    subs x11,x11,#1
    b.ne Lsource\@
    mov w12,#0
.if \n == 16
Lstore\@:
    store2 0,1,w12,x4
    store2 2,3,w12,x5
    store2 4,5,w12,x6
    add x4,x4,#128
    add x5,x5,#128
    add x6,x6,#128
    add w12,w12,#1
    cmp w12,w1
    b.lo Lstore\@
.else
    mov x16,x6
Lstore\@:
    store3 0,1,2,w12,x4
    store3 3,4,5,w12,x5
    store2 6,7,w12,x6
    add x4,x4,#192
    add x5,x5,#192
    add x6,x6,#192
    add w12,w12,#1
    cmp w12,w1
    b.lo Lstore\@

    // Ninth tile: power 5 against columns 16..23. Source node q goes to
    // accumulator q mod 4; nq is a multiple of 8.
    zero {za}
    mov x10,x3
    mov x11,x0
    add x15,x2,#128
Llast_tile\@:
    ld1d {z0.d},p0/z,[x15]
    ld1d {z1.d},p0/z,[x15,#3,mul vl]
    ld1d {z2.d},p0/z,[x15,#6,mul vl]
    add x17,x15,#576
    ld1d {z3.d},p0/z,[x17]
    ld1d {z24.d},p0/z,[x10,#2,mul vl]
    ld1d {z25.d},p0/z,[x10,#5,mul vl]
    add x17,x10,#384
    ld1d {z26.d},p0/z,[x17,#2,mul vl]
    ld1d {z27.d},p0/z,[x17,#5,mul vl]
    fmopa za0.d,p0/m,p0/m,z0.d,z24.d
    fmopa za1.d,p0/m,p0/m,z1.d,z25.d
    fmopa za2.d,p0/m,p0/m,z2.d,z26.d
    fmopa za3.d,p0/m,p0/m,z3.d,z27.d
    add x10,x10,#768
    add x15,x15,#768
    subs x11,x11,#4
    b.ne Llast_tile\@
    mov w12,#0
Lstore_last\@:
    mova z0.d,p0/m,za0h.d[w12,0]
    mova z1.d,p0/m,za1h.d[w12,0]
    mova z2.d,p0/m,za2h.d[w12,0]
    mova z3.d,p0/m,za3h.d[w12,0]
    fadd z0.d,z0.d,z1.d
    fadd z2.d,z2.d,z3.d
    fadd z0.d,z0.d,z2.d
    st1d {z0.d},p0,[x16,#2,mul vl]
    add x16,x16,#192
    add w12,w12,#1
    cmp w12,w1
    b.lo Lstore_last\@
.endif
    ret

    // 1/R and 1/R^3 only: K[nq][2][8].
Ltwo\@:
    ld1d {z0.d-z1.d},pn8/z,[x9]
    ld1d {z24.d-z25.d},pn8/z,[x10]
.if \n == 16
    fmopa za0.d,p0/m,p0/m,z0.d,z24.d
    fmopa za1.d,p0/m,p0/m,z0.d,z25.d
    fmopa za2.d,p0/m,p0/m,z1.d,z24.d
    fmopa za3.d,p0/m,p0/m,z1.d,z25.d
.else
    ld1d {z26.d},p0/z,[x10,#2,mul vl]
    fmopa za0.d,p0/m,p0/m,z0.d,z24.d
    fmopa za1.d,p0/m,p0/m,z0.d,z25.d
    fmopa za2.d,p0/m,p0/m,z0.d,z26.d
    fmopa za3.d,p0/m,p0/m,z1.d,z24.d
    fmopa za4.d,p0/m,p0/m,z1.d,z25.d
    fmopa za5.d,p0/m,p0/m,z1.d,z26.d
.endif
    add x9,x9,#128
    add x10,x10,#(8*\n)
    subs x11,x11,#1
    b.ne Ltwo\@
    mov w12,#0
Ltwo_store\@:
.if \n == 16
    store2 0,1,w12,x4
    store2 2,3,w12,x5
    add x4,x4,#128
    add x5,x5,#128
.else
    store3 0,1,2,w12,x4
    store3 3,4,5,w12,x5
    add x4,x4,#192
    add x5,x5,#192
.endif
    add w12,w12,#1
    cmp w12,w1
    b.lo Ltwo_store\@
    ret
.endm
core 16
core 24
