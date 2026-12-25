! The tuned order-8 kernel, for rootfinder.f90, in the form of orders/vr16.f90: refine_gl8.c in every platform folder.
module rootfinder8_kernels_mod
  implicit none
  public

  ! The kernel of the platform's folder, tried first: 0 when it did the work, any other value leaves it to the plain
  ! code of rootfinder.f90.
  interface
    integer(c_int32_t) function refine_gl8(m,tx,edges,coeff,troot,ifconv) bind(C,name='rootfinder16_refine_gl8_r64')
      use iso_c_binding, only: c_int32_t,c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: m,edges
      real(c_double), intent(in) :: tx(3,m),coeff(8,3,edges)
      complex(c_double_complex), intent(out) :: troot(edges,m)
      integer(c_int64_t), intent(out) :: ifconv(edges,m)
    end function
  end interface
end module
