! The tuned order-8 kernel, for single_root_moments.f90, in the form of orders/vr16.f90: remainder_gl8.c in every
! platform folder.
module ssqmoments8_kernels_mod
  implicit none
  public

  interface
    integer(c_int) function remainder_gl8(n,z,tgl,hi,w1,correction,correction5,weights) &
         bind(C,name='ssqmoments16_remainder_gl8_r64')
      use iso_c_binding, only: c_int,c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: n
      complex(c_double_complex), intent(in) :: z(n)
      real(c_double), intent(in) :: tgl(8),hi(8,8)
      real(c_double), intent(out) :: w1(8,n)
      complex(c_double_complex), intent(out), optional :: correction(n),correction5(n)
      real(c_double), intent(out), optional :: weights(8,n)
    end function
  end interface
end module
