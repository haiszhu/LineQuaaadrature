! The tuned order-4 kernel, for asvestas_solid_angle.f90: swap_gl5.c in every platform folder. Unlike the others it
! returns how many targets it did, counted from the first, and the caller does the rest.
module solidangle4_kernels_mod
  implicit none
  public

  interface
    integer(c_int64_t) function swap_gl5(m,edges,tx,sx,deriv,ends,rfc,seed,e1,e2,qhat,tgl,wgl,w1,nq, &
         uniform,nm,scale,moments,ias) &
         bind(C,name='solidangle16_swap_gl5_r64')
      use iso_c_binding, only: c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: m,edges,nm
      real(c_double), intent(in) :: tx(*),sx(*),deriv(*),ends(*),e1(*),e2(*),qhat(*),tgl(*),wgl(*),w1(*),uniform(*)
      integer(c_int64_t), intent(in) :: rfc(*),nq(4)
      real(c_double), value :: scale
      complex(c_double_complex), intent(in) :: seed(*)
      real(c_double), intent(inout) :: ias(*)
      real(c_double), intent(inout), optional :: moments(*)
    end function
  end interface
end module
