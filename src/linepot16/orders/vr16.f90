! The tuned order-16 kernels, for line3_weights.f90 and lap3d_edge_weights.f90. Every platform folder has all of them in C
! under these names, in line3_weights.c, ssq.c and line_nodal.c. The first three return 0 when they did the work. Otherwise
! they decline, and the caller goes on with its own plain code. An absent argument arrives as a null pointer.
module linepot16_kernels_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_double, c_double_complex
  implicit none
  public

  interface
    ! Step 3 of line3_weights.f90 for one level and edge: the targets tx(:,ids(1:batch)) against the nref nodes sx of the
    ! level. packed_p(n,nref) is P^T times the weights wparam; without it the level's nodes are the edge's own n nodes
    ! sx0. The results of target i start at w1(1+(i-1)*stride). work is scratch, sized by the caller.
    integer(c_int) function uniform_weights(n,nref,batch,stride,sx,wparam,packed_p,sx0,tx,ids,power, &
         w1,w3,w5,e1,e3,e5,work,w7,e7) bind(C,name='linepot16_uniform_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: n,nref,batch,stride,power
      real(c_double), intent(in) :: sx(*),wparam(*),sx0(*),tx(*)
      real(c_double), intent(in), optional :: packed_p(*)
      integer(c_int64_t), intent(in) :: ids(*)
      real(c_double), intent(inout) :: w1(*),w3(*),w5(*),e1(*),e3(*),e5(*),work(*)
      real(c_double), intent(inout), optional :: w7(*),e7(*)
    end function
    ! Newton's method for count <= 4 roots z of step 4, ids(:,j) = [edge,target]. All or none.
    integer(c_int) function polish_roots(n,count,tx,sx,ids,tgl,lambda,z) bind(C,name='linepot16_polish_r64')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: n,count
      integer(c_int64_t), intent(in) :: ids(2,*)
      real(c_double), intent(in) :: tx(*),sx(*),tgl(*),lambda(*)
      complex(c_double_complex), intent(inout) :: z(*)
    end function
    ! weff_p = w_p/R^p at the nodes sx of one edge and target.
    integer(c_int) function ssq_scale(n,tx,sx,w1,w3,w5,e1,e3,e5,w7,e7) bind(C,name='linepot16_ssq_scale_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: tx(*),sx(*),w1(*),w3(*),w5(*)
      real(c_double), intent(inout) :: e1(*),e3(*),e5(*)
      real(c_double), intent(in), optional :: w7(*)
      real(c_double), intent(inout), optional :: e7(*)
    end function
    ! Step 1 of lap3d_edge_weights.f90 on one edge. It has no other version: nonzero is a target on a node.
    integer(c_int) function linepot16_line_nodal_r64(tx,y,d,rot,alpha,order,swap,w1,w3,w5,ld,w,grad,hess) &
        bind(C,name='linepot16_line_nodal_r64')
      import :: c_int, c_int64_t, c_double
      real(c_double), intent(in) :: tx(3),y(3,16),d(3,16),rot(3,3),w1(16),w3(16),w5(16)
      real(c_double), value :: alpha
      integer(c_int), value :: order,swap
      integer(c_int64_t), value :: ld
      real(c_double), intent(inout) :: w(*),grad(3),hess(6)
    end function
  end interface
end module
