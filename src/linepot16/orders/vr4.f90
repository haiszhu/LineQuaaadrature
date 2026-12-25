! The tuned order-4 kernel, for line3_weights.f90, in the form of orders/vr16.f90: line3_weights4.c in every platform
! folder. The levels of the pairs from the linear part of the edge, and the targets of the pairs with rfc = 4.
module linepot4_kernels_mod
  implicit none
  public

  interface
    integer(c_int) function levels_gl4(m,edges,tx,coeff,rho0,rfc,count,list,xs) bind(C,name='linepot16_levels_gl4_r64')
      use iso_c_binding, only: c_int,c_int64_t,c_double
      integer(c_int64_t), value :: m,edges
      real(c_double), value :: rho0
      real(c_double), intent(in) :: tx(3,m),coeff(4,3,edges)
      integer(c_int64_t), intent(out) :: rfc(edges,m),count(edges),list(m,edges)
      real(c_double), intent(out) :: xs(3,m,edges)
    end function
  end interface
end module
