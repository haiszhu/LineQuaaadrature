"""The compiled steps of src/linepot16/line3_weights.f90, as in matlab/line3_weights.mw, on the CPU."""
from pg_launch import c16, f8, i4, i8, info, step


def linepot_build_ssq_weights_r64(ikernel,ref,device,npatches,local_start,m,tx,group,nr,edge):
    """Step 5: the root of each target and edge, the level rfc, and the weights where rfc is 4. At order 4 these are in tswap and
    wswap, for steps 6 and 7."""
    ng, mswap = ref.ng, (ref.nv == 10)*m
    rfc, troot, correction = i8(None,3,m), c16(None,3,m), c16(None,ref.ncorr,3,m)
    weff1, weff3, weff5 = f8(None,ng,3,m), f8(None,ng,3,m), f8(None,ng,3,m)
    tswap, wswap = c16(None,3,mswap), f8(None,8,3,mswap)
    step('linepot_build_ssq_weights_r64', f'ikernel {ikernel}, nv {ref.nv}', device, ikernel,ref.linepot,device,npatches,
         i8(local_start,npatches+1),i8(m),f8(tx,3,m),i4(group,m),nr,f8(edge,3,nr,3,npatches),rfc,troot,weff1,weff3,weff5,
         correction,info,i8(mswap),tswap,wswap)
    return rfc, troot, weff1, weff3, weff5, correction, tswap, wswap


def linepot_line3weights_uniform_refinement_r64(ikernel,ref,device,npatches,local_start,m,tx,group,nr,edge,rfc,weff1,weff3,weff5):
    """Step 5: the weights where rfc is 0 to 3."""
    weff1, weff3, weff5 = (f8(w,ref.ng,3,m).copy('F') for w in (weff1,weff3,weff5))
    step('linepot_line3weights_uniform_refinement_r64', f'ikernel {ikernel}, nv {ref.nv}', device, ikernel,ref.linepot,device,
         npatches,i8(local_start,npatches+1),i8(m),f8(tx,3,m),i4(group,m),nr,f8(edge,3,nr,3,npatches),i8(rfc,3,m),
         weff1,weff3,weff5,info)
    return weff1, weff3, weff5
