! The tuned order-8 kernels, for line3_weights.f90 and lap3d_edge_weights.f90, in the form of orders/vr16.f90: ssq_gl8.c
! and edge_weights8.c in every platform folder. The first two return 0 when they did the work.
module linepot8_kernels_mod
  implicit none
  public

  interface
    integer(c_int) function ssq_gl8(m,tx,sx,edges,nq,rho,tgl,hi,ifconv,rfc,troot,e1,powers,c,lambda) &
         bind(C,name='linepot16_ssq_gl8_r64')
      use iso_c_binding, only: c_int,c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: m,edges,powers
      real(c_double), value :: rho
      real(c_double), intent(in) :: tx(3,m),sx(3,8,edges),tgl(8),hi(8,8)
      integer(c_int64_t), intent(in) :: nq(4),ifconv(edges,m)
      integer(c_int64_t), intent(out) :: rfc(edges,m)
      complex(c_double_complex), intent(inout) :: troot(edges,m)
      real(c_double), intent(inout) :: e1(8,edges,m),lambda(8,edges,m)
      complex(c_double_complex), intent(out) :: c(powers,edges,m)
    end function
    integer(c_int) function line3_uniform_gl8(m,tx,edges,rfc,nq,sx,wparam,p,powers,e1,e3,e5) &
         bind(C,name='linepot16_line3_uniform_gl8_r64')
      use iso_c_binding, only: c_int,c_int64_t,c_double
      integer(c_int64_t), value :: m,edges,powers
      integer(c_int64_t), intent(in) :: rfc(*),nq(4)
      real(c_double), intent(in) :: tx(*),sx(3,*),wparam(*),p(*)
      real(c_double), intent(inout) :: e1(*),e3(*),e5(*)
    end function
    ! The edge weights of lap3d_edge_weights.f90. t holds the nodes of one edge and lambda their barycentric weights. rfc to
    ! weff5 are those of linepot_build_ssq_weights_r64 for the same tx and edge.
    !
    ! line(3,8,3,m): r/R^3. The shapes are those of its callers, for the shared name with order 16.
    subroutine linepot8_lap3ddlpn_edge_weights_r64(m,tx,edge,t,lambda,rfc,root,correction, &
        weff1,weff3,line) bind(C,name='linepot8_lap3ddlpn_edge_weights_r64')
      use iso_c_binding, only: c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),edge(3,24),t(8),lambda(8)
      integer(c_int64_t), intent(in) :: rfc(3,m)
      complex(c_double_complex), intent(in) :: root(3,m),correction(1,3,m)
      real(c_double), intent(in) :: weff1(8,3,m),weff3(8,3,m)
      real(c_double), intent(out) :: line(*)
    end subroutine
    ! line: r/R^3, then 3 r r/R^5 - I/R^3 as xx, xy, xz, yy, yz, zz.
    subroutine linepot8_lap3ddlpnn_edge_weights_r64(m,tx,edge,t,lambda,rfc,root,correction, &
        weff1,weff3,weff5,line) bind(C,name='linepot8_lap3ddlpnn_edge_weights_r64')
      use iso_c_binding, only: c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),edge(3,8,3),t(8),lambda(8)
      integer(c_int64_t), intent(in) :: rfc(3,m)
      complex(c_double_complex), intent(in) :: root(3,m),correction(2,3,m)
      real(c_double), intent(in) :: weff1(8,3,m),weff3(8,3,m),weff5(8,3,m)
      real(c_double), intent(out) :: line(24,9,m)
    end subroutine
    ! line: r r/R^3 as xx, xy, xz, yy, yz, zz.
    subroutine linepot8_sto3ddlp_edge_weights_r64(m,tx,edge,t,lambda,rfc,root,correction, &
        weff1,weff3,line) bind(C,name='linepot8_sto3ddlp_edge_weights_r64')
      use iso_c_binding, only: c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),edge(3,8,3),t(8),lambda(8)
      integer(c_int64_t), intent(in) :: rfc(3,m)
      complex(c_double_complex), intent(in) :: root(3,m),correction(1,3,m)
      real(c_double), intent(in) :: weff1(8,3,m),weff3(8,3,m)
      real(c_double), intent(out) :: line(24,6,m)
    end subroutine
    ! line: r (r.a)/R^3 for the target normals a = tnx.
    subroutine linepot8_sto3dslpn_edge_weights_r64(m,tx,tnx,edge,t,lambda,rfc,root,correction, &
        weff1,weff3,line) bind(C,name='linepot8_sto3dslpn_edge_weights_r64')
      use iso_c_binding, only: c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),tnx(3,m),edge(3,8,3),t(8),lambda(8)
      integer(c_int64_t), intent(in) :: rfc(3,m)
      complex(c_double_complex), intent(in) :: root(3,m),correction(1,3,m)
      real(c_double), intent(in) :: weff1(8,3,m),weff3(8,3,m)
      real(c_double), intent(out) :: line(24,3,m)
    end subroutine
    ! line: r/R^3, r (r.a)/R^3 and r r (r.a)/R^5.
    subroutine linepot8_sto3ddlpn_edge_weights_r64(m,tx,tnx,edge,t,lambda,rfc,root,correction, &
        weff1,weff3,weff5,line) bind(C,name='linepot8_sto3ddlpn_edge_weights_r64')
      use iso_c_binding, only: c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),tnx(3,m),edge(3,8,3),t(8),lambda(8)
      integer(c_int64_t), intent(in) :: rfc(3,m)
      complex(c_double_complex), intent(in) :: root(3,m),correction(2,3,m)
      real(c_double), intent(in) :: weff1(8,3,m),weff3(8,3,m),weff5(8,3,m)
      real(c_double), intent(out) :: line(24,12,m)
    end subroutine
  end interface
end module
