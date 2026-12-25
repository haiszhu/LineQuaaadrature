! The tuned order-16 kernels, for asvestas_solid_angle.f90. Every platform folder has all of them in C under these names,
! in asvestas.c and projected.c. A kernel returns 0 when it did the work. Otherwise it declines, and the caller goes on
! with its own plain code. route, seed and rfc are one edge's entries, stride apart.
module solidangle16_kernels_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_double, c_double_complex
  implicit none
  public

  interface
    ! Adds to ias the Gauss sums of the targets with rfc = level on the n nodes sx, with wc = w (qhat x y').
    ! Declines with ias unchanged.
    integer(c_int) function asvestas_targets(m,n,tx,sx,wc,qhat,rfc,stride,level,ias) &
         bind(C,name='solidangle16_asvestas_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n,stride,level
      real(c_double), intent(in) :: tx(*),sx(*),wc(*),qhat(*)
      integer(c_int64_t), intent(in) :: rfc(*)
      real(c_double), intent(inout) :: ias(*)
    end function
    ! The projected roots of the targets with route = 4, from their distance roots seed. leg takes the values at the n
    ! nodes to Legendre coefficients; P_k = first(k) t P_(k-1) - second(k) P_(k-2). The other entries of roots stay.
    integer(c_int) function project_targets(m,n,tx,sx,stride,route,seed,e1,e2,leg,first,second,roots) &
         bind(C,name='solidangle16_project_r64')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n,stride
      real(c_double), intent(in) :: tx(*),sx(*),e1(*),e2(*),leg(*),first(*),second(*)
      integer(c_int64_t), intent(in) :: route(*)
      complex(c_double_complex), intent(in) :: seed(*)
      complex(c_double_complex), intent(inout) :: roots(*)
    end function
    ! The three sums of one target with rfc = 4 on the n nodes sx, with gamma' = dgamma, |r| and a = qhat.r:
    ! sums = [w.h, w1.(a h/|r|), w12.(|t-z| a/|r|)] and h = Im(gamma'/gamma - 1/(t-root)).
    integer(c_int) function root_sums(n,tx,sx,e1,e2,qhat,dgamma,t,w,w1,w12,z,root,sums) &
         bind(C,name='solidangle16_root_sums_r64')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: tx(*),sx(*),e1(*),e2(*),qhat(*),t(*),w(*),w1(*),w12(*)
      complex(c_double_complex), intent(in) :: dgamma(*),z,root
      real(c_double), intent(out) :: sums(3)
    end function
  end interface
end module
