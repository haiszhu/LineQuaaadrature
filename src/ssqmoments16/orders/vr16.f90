! The tuned order-16 kernels, for the top files of src/ and for linepot16. Every platform folder has all of them in C
! under these names, in nearby_moments.c, moment_recurrence.c and gl_transform.c. A kernel returns 0 when it did the work.
! Otherwise it declines, and the caller goes on with its own plain code. An absent argument arrives as a null pointer.
module ssqmoments16_kernels_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_double, c_double_complex
  implicit none
  public

  interface
    ! I1 to I(max_power) for one root z = a+ib near the interval, in double-double.
    integer(c_int) function single_nearby(n,a,b,i1,i3,i5,max_power,i7) bind(C,name='ssqmoments16_single_nearby_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), value :: a,b
      real(c_double), intent(inout) :: i1(n),i3(n),i5(n)
      integer(c_int), value :: max_power
      real(c_double), intent(inout), optional :: i7(n)
    end function
    ! I12 for the roots a+ib and p+iq near each other, and I1 of the first.
    integer(c_int) function dual_nearby(n,a,b,p,q,i12,i1) bind(C,name='ssqmoments16_dual_nearby_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), value :: a,b,p,q
      real(c_double), intent(inout) :: i12(n)
      real(c_double), intent(inout), optional :: i1(n)
    end function
    ! The recurrences alone, in double-double, from seeds in the two parts initial_hi+initial_lo:
    ! [I1(0),X(0),I1(1),X(1),u2-u1,u2+u1]. X is I3 or I12, with roots = [a,b,p,q].
    integer(c_int) function pair_moments(n,roots,initial_hi,initial_lo,i1,paired) bind(C,name='ssqmoments16_pair_moments_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: roots(4),initial_hi(2,3),initial_lo(2,3)
      real(c_double), intent(inout) :: i1(n),paired(n)
    end function
    integer(c_int) function i1_recurrence(n,a,b,initial_hi,initial_lo,i1) bind(C,name='ssqmoments16_i1_recurrence_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), value :: a,b
      real(c_double), intent(in) :: initial_hi(2,3),initial_lo(2,3)
      real(c_double), intent(inout) :: i1(n)
    end function
    ! Moments to nodal weights, in place: two columns, or one.
    integer(c_int) function apply_gl(n,hi,lo,moments) bind(C,name='ssqmoments16_apply_gl_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: hi(n,n),lo(n,n)
      real(c_double), intent(inout) :: moments(n,2)
    end function
    integer(c_int) function apply_gl_one(n,hi,lo,moments) bind(C,name='ssqmoments16_apply_gl_one_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: hi(n,n),lo(n,n)
      real(c_double), intent(inout) :: moments(n)
    end function
    ! The next two take count <= 4 targets at once, set done(j) to 1 for those they did and 0 for the others, and return 0
    ! when that is all of them.
    !
    ! I12 to nodal weights: dual_rsqrt_pow_weights_r64.
    integer(c_int) function dual_weights(n,count,z,w,hi,lo,weights,done) bind(C,name='ssqmoments16_dual_weights_r64')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: n,count
      complex(c_double_complex), intent(in) :: z(count),w(count)
      real(c_double), intent(in) :: hi(n,n),lo(n,n)
      real(c_double), intent(inout) :: weights(n,count)
      integer(c_int), intent(out) :: done(count)
    end function
    ! The swap weights at the nodes t, times |t-z|^p. Without correction: w1, and w3 with max_power = 3. With correction: w1,
    ! and the remainders K3 to K(max_power) of rsqrt_pow_remainder_moments_r64. The results have room for four targets.
    integer(c_int) function single_weights(n,count,z,t,hi,lo,max_power,w1,w3,done,correction) &
        bind(C,name='ssqmoments16_single_weights_r64')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: n,count
      complex(c_double_complex), intent(in) :: z(count)
      real(c_double), intent(in) :: t(n),hi(n,n),lo(n,n)
      integer(c_int), value :: max_power
      real(c_double), intent(inout) :: w1(n,4),w3(n,4)
      integer(c_int), intent(out) :: done(count)
      complex(c_double_complex), intent(inout), optional :: correction(3,4)
    end function
  end interface
end module
