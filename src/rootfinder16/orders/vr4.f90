! The tuned order-4 kernel, for rootfinder.f90, in the form of orders/vr16.f90: refine_gl4.c in every platform folder.
module rootfinder4_kernels_mod
  implicit none
  public

  ! The kernel of the platform's folder, tried first. ifconv is 1 for the pairs that converged. Where there is no
  ! kernel it returns nonzero and the plain code of rootfinder.f90 does them.
  interface
    integer(c_int32_t) function refine_gl4(m,tx,edges,coeff,tol,troot,ifconv) bind(C,name='rootfinder16_refine_gl4_r64')
      use iso_c_binding, only: c_int32_t,c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: m,edges
      real(c_double), value :: tol
      real(c_double), intent(in) :: tx(3,m),coeff(8,3,edges)
      complex(c_double_complex), intent(out) :: troot(edges,m)
      integer(c_int64_t), intent(out) :: ifconv(edges,m)
    end function
  end interface
end module
