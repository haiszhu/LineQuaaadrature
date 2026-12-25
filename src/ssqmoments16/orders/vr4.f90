! The tuned order-4 kernel, for single_root_moments.f90, in the form of orders/vr16.f90: remainder_gl4.c in every
! platform folder.
module ssqmoments4_kernels_mod
  implicit none
  public

  interface
    integer(c_int) function remainder_gl4(nquad,n,z,tgl,hi,lo,depth,w1,correction) &
         bind(C,name='ssqmoments16_remainder_gl4_r64')
      use iso_c_binding, only: c_int,c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: nquad,n,depth
      complex(c_double_complex), intent(in) :: z(n)
      real(c_double), intent(in) :: tgl(nquad),hi(nquad,nquad),lo(nquad,nquad)
      real(c_double), intent(out) :: w1(nquad,n)
      complex(c_double_complex), intent(out) :: correction(depth,n)
    end function
  end interface
end module
