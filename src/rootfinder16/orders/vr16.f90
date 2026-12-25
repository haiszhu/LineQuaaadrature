! The tuned order-16 kernels, for rootfinder.f90. Every platform folder has all of them in C under these names, in
! initial_guesses.c, refine_newton.c and refine_batch.c. A kernel returns 0 when it did the work. Otherwise it
! declines, and rootfinder.f90 goes on with its own plain code.
module rootfinder16_kernels_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int8_t, c_int64_t, c_double, c_double_complex
  implicit none
  public

  interface
    ! The guesses and marks of line_quad_l4_screen_r64. bounds are those of screen_bounds; with all_seeds=0 a target
    ! beyond them gets NaN.
    integer(c_int) function initial_guesses(m,tx,n,edges,tgl,sxbd,bounds,inverse_major,inverse_minor,tinit,marked,all_seeds) &
        bind(C,name='rootfinder16_initial_guesses_r64')
      import :: c_int, c_int8_t, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n,edges
      real(c_double), intent(in) :: tx(3,m),tgl(n),sxbd(n,3,edges),bounds(8,edges)
      real(c_double), value :: inverse_major,inverse_minor
      complex(c_double_complex), intent(out) :: tinit(edges,m)
      integer(c_int8_t), intent(out) :: marked(edges,m)
      integer(c_int), value :: all_seeds
    end function
    ! Newton for one root. Declines also when it does not converge.
    integer(c_int) function refine_newton(n,xhat,yhat,zhat,x0,y0,z0,tinit,troot) &
        bind(C,name='rootfinder16_refine_newton_r64')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: xhat(n),yhat(n),zhat(n)
      real(c_double), value :: x0,y0,z0
      complex(c_double_complex), value :: tinit
      complex(c_double_complex), intent(inout) :: troot
    end function
    ! Newton for the targets pairs of one edge, both counted from 0. ifconv is 1 for each root that converged.
    integer(c_int) function refine_edge(nc,coeff,count,pairs,tx,edges,edge,tinit,troot,ifconv) &
        bind(C,name='rootfinder16_refine_edge_r64')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: nc,count,edges,edge
      real(c_double), intent(in) :: coeff(nc,3),tx(3,*)
      integer(c_int64_t), intent(in) :: pairs(count)
      complex(c_double_complex), intent(in) :: tinit(*)
      complex(c_double_complex), intent(inout) :: troot(*)
      integer(c_int64_t), intent(inout) :: ifconv(*)
    end function
  end interface
end module
