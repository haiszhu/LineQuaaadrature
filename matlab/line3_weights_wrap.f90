! What MATLAB and Python call: the steps of src/linepot16/line3_weights.f90, with no mathematics of its own. ref is an address there. A size
! written as 1 or * is one that ref has: only the rank counts here.
subroutine linepot_build_ssq_weights_r64_wrap(ikernel,ref,device,npatches,local_start,m,tx,group,nr,edge,rfc,troot, &
      weff1,weff3,weff5,correction,info,mswap,tswap,wswap)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use linepot_line_weights_mod, only: linepot_tables, linepot_build_ssq_weights_r64
  implicit none
  integer(int64), intent(in) :: ref                          ! address
  integer, intent(in) :: ikernel,device,npatches,nr,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1)
  real(r64), intent(in) :: tx(3,m),edge(3,nr,3,npatches)
  integer(int64), intent(inout) :: rfc(3,m)
  complex(r64), intent(inout) :: troot(3,m),correction(1,3,*)
  real(r64), intent(inout) :: weff1(1,3,*),weff3(1,3,*),weff5(1,3,*)
  integer, intent(inout) :: info
  integer(int64), intent(in) :: mswap
  complex(r64), intent(inout) :: tswap(3,mswap)
  real(r64), intent(inout) :: wswap(8,3,mswap)
  type(linepot_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  if(mswap==0)then
    call linepot_build_ssq_weights_r64(ikernel,tables,device,npatches,local_start,m,tx,group,nr,edge,rfc,troot,weff1, &
        weff3,weff5,correction,info)
  else
    info=-1
    if(mswap/=m.or.device/=0.or.tables%nv/=10)return
    call linepot_build_ssq_weights_r64(ikernel,tables,device,npatches,local_start,m,tx,group,nr,edge,rfc,troot,weff1, &
        weff3,weff5,correction,info,tswap,wswap)
  end if
end subroutine

subroutine linepot_line3weights_uniform_refinement_r64_wrap(ikernel,ref,device,npatches,local_start,m,tx,group,nr,edge, &
      rfc,weff1,weff3,weff5,info)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use linepot_line_weights_mod, only: linepot_tables, linepot_line3weights_uniform_refinement_r64
  implicit none
  integer(int64), intent(in) :: ref                          ! address
  integer, intent(in) :: ikernel,device,npatches,nr,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1),rfc(3,m)
  real(r64), intent(in) :: tx(3,m),edge(3,nr,3,npatches)
  real(r64), intent(inout) :: weff1(1,3,*),weff3(1,3,*),weff5(1,3,*)
  integer, intent(out) :: info
  type(linepot_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  call linepot_line3weights_uniform_refinement_r64(ikernel,tables,device,npatches,local_start,m,tx,group,nr,edge,rfc, &
      weff1,weff3,weff5,info)
end subroutine
