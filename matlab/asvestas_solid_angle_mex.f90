! What MATLAB calls: the steps of src/asvestas_solid_angle.f90, with no mathematics of its own. ref is an address in MATLAB. A size
! written as 1 or * is one that ref has: only the rank counts here.
subroutine solidangle_evaluate_solid_angle_integral_fast_r64_mex(ikernel,ref,device,npatches,local_start,m,tx,self,hself, &
      group,qhat,nr,edge,deriv,r_vert,rfc,troot,weff1,weff3,weff5,omega,info)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use solidangle, only: solidangle_tables, solidangle_evaluate_solid_angle_integral_fast_r64
  implicit none
  integer, intent(in) :: ikernel
  integer(int64), intent(in) :: ref                          ! address
  integer, intent(in) :: device,npatches,nr,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1),rfc(3,m)
  complex(r64), intent(in) :: troot(3,m)
  logical, intent(in) :: self(m),hself(m)                    ! 0 or 1 in MATLAB
  real(r64), intent(in) :: tx(3,m),qhat(3,npatches),edge(3,nr,3,npatches),deriv(3,nr,3,npatches),r_vert(3,3,npatches)
  real(r64), intent(inout) :: weff1(1,3,*),weff3(1,3,*),weff5(1,3,*),omega(m)
  integer, intent(out) :: info
  type(solidangle_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  call solidangle_evaluate_solid_angle_integral_fast_r64(ikernel,tables,device,npatches,local_start,m,tx,self,hself, &
      group,qhat,nr,edge,deriv,r_vert,rfc,troot,weff1,weff3,weff5,omega,info)
end subroutine
