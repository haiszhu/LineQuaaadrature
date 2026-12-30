! The tuned order-4 kernels, for asvestas_solid_angle.f90, in the form of orders/vr16.f90: swap_gl4.c in every platform folder.
module solidangle4_kernels_mod
  implicit none
  public

  interface
    integer(c_int) function swap_gl4(m,edges,tx,sx,ends,rfc,first,seed,e1,e2,qhat,tgl,legmat,w1,nq,uniform,nm,scale,moments,ias) &
         bind(C,name='solidangle16_swap_gl4_r64')
      use iso_c_binding, only: c_int,c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: m,edges,nm
      real(c_double), intent(in) :: tx(3,m),sx(3,8,edges),ends(3,2,edges),e1(3),e2(3),qhat(3),tgl(8),legmat(8,8),w1(8,*),uniform(2,9,*)
      integer(c_int64_t), intent(in) :: rfc(edges,m),first(edges),nq(4)
      complex(c_double_complex), intent(in) :: seed(*)
      real(c_double), value :: scale
      real(c_double), intent(inout) :: moments(nm,edges,m),ias(m)
    end function
  end interface
end module
