"""The compiled step of src/solidangle16/asvestas_solid_angle.f90, as in matlab/asvestas_solid_angle.mw, on the CPU."""
from pg_launch import c16, f8, i4, i8, info, step


def solidangle_evaluate_solid_angle_integral_fast_r64(ikernel,ref,device,npatches,local_start,m,tx,self,hself,group,qhat,nr,edge,
        deriv,r_vert,rfc,troot,weff1,weff3,weff5,tswap,wswap):
    """Step 6: the solid angle of each patch at its near targets, with 2 pi for targets on it."""
    ng, mswap, nmoment = ref.ng, tswap.shape[1], int(ref.nmoment[ikernel-1])
    moments, omega = f8(None,nmoment,3,m), f8(None,m)
    step('solidangle_evaluate_solid_angle_integral_fast_r64', f'nv {ref.nv}', device, ikernel,ref.solidangle,device,npatches,
         i8(local_start,npatches+1),i8(m),f8(tx,3,m),i4(self,m),i4(hself,m),i4(group,m),f8(qhat,3,npatches),nr,
         f8(edge,3,nr,3,npatches),f8(deriv,3,nr,3,npatches),f8(r_vert,3,3,npatches),i8(rfc,3,m),c16(troot,3,m),f8(weff1,ng,3,m),
         f8(weff3,ng,3,m),f8(weff5,ng,3,m),nmoment,moments,omega,info,i8(mswap),c16(tswap,3,mswap),f8(wswap,8,3,mswap))
    return nmoment, moments, omega
