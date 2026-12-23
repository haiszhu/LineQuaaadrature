! Moment-to-node transform: the nodal weights w(1:n) with sum_i w(i) t(i)**k = I_k,
! k=0,...,n-1, turn the monomial moments of rsqrt_pow_integrals_r64 and
! dual_rsqrt_pow_integrals_r64 into weights on the Gauss-Legendre nodes t.
submodule (line_ssq_moments) gl_transform
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none

#ifdef SSQMOMENTS16_LINUX_X86
  interface
    integer(c_int) function try_gl_avx2(n,hi,lo,moments) bind(C,name='ssqmoments16_try_gl_avx2')
      import c_int, c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: hi(n,n),lo(n,n)
      real(c_double), intent(inout) :: moments(n,2)
    end function
    integer(c_int) function try_gl_one_avx2(n,hi,lo,moments) bind(C,name='ssqmoments16_try_gl_one_avx2')
      import c_int, c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: hi(n,n),lo(n,n)
      real(c_double), intent(inout) :: moments(n)
    end function
    integer(c_int) function dual_four(n,z,w,hi,lo,weights) bind(C,name="ssqmoments16_dual_nearby_four")
      use iso_c_binding, only: c_double_complex
      import c_int64_t,c_double,c_int
      integer(c_int64_t), value :: n
      complex(c_double_complex), intent(in) :: z(4),w(4)
      real(c_double), intent(in) :: hi(n,n),lo(n,n)
      real(c_double), intent(out) :: weights(n,4)
    end function
  end interface
#endif

contains

  ! Prepare once for each shared node set. The two parts retain the accuracy
  ! needed when the monomial-to-node transform has large cancelling terms.
  module procedure rsqrt_pow_integrals_prepare_gl_transform_r64
    real(real128) :: nodes(n),inverse(n,n)
    integer(int64) :: j,k

    nodes=real(t,real128)
    inverse=0
    do j=1,n
      inverse(j,j)=1
    end do
    ! Björck–Pereyra solve applied to the identity.
    do k=1,n
      do j=n,k+1,-1
        inverse(j,:)=inverse(j,:)-nodes(k)*inverse(j-1,:)
      end do
    end do
    do k=n-1,1,-1
      do j=k+1,n
        inverse(j,:)=inverse(j,:)/(nodes(j)-nodes(j-k))
      end do
      do j=k,n-1
        inverse(j,:)=inverse(j,:)-inverse(j+1,:)
      end do
    end do
    hi=real(inverse,real64)
    lo=real(inverse-real(hi,real128),real64)
  end procedure

  module procedure rsqrt_pow_integrals_apply_gl_transform_r64
#ifdef SSQMOMENTS16_APPLE_NEON
    if(n==16.or.n==24)then
      call apply_gl_neon(n,hi,lo,moments)
      return
    end if
#endif
#ifdef SSQMOMENTS16_LINUX_X86
    if(try_gl_avx2(n,hi,lo,moments)/=0)return
#endif
    call rsqrt_pow_integrals_apply_gl_transform_portable_r64(n,hi,lo,moments)
  end procedure

  module procedure rsqrt_pow_integrals_apply_gl_transform_one_r64
#ifdef SSQMOMENTS16_APPLE_NEON
    if(try_gl_one_neon(n,hi,lo,moments)/=0)return
#elif defined(SSQMOMENTS16_LINUX_X86)
    if(try_gl_one_avx2(n,hi,lo,moments)/=0)return
#endif
    ! Preserve the backend's summation order for every other rule.
    block
      real(real64) :: pair(n,2)
      pair(:,1)=moments
      pair(:,2)=0
      call rsqrt_pow_integrals_apply_gl_transform_r64(n,hi,lo,pair)
      moments=pair(:,1)
    end block
  end procedure

#ifndef SSQMOMENTS16_APPLE_NEON
  module procedure dual_rsqrt_pow_weights_four_r64
    integer :: j,mask
#ifdef SSQMOMENTS16_LINUX_X86
    mask=dual_four(n,z,w,hi,lo,weights)
#else
    mask=0
#endif
    ier=0
    if (mask==15) return
    ! Retry rejected targets individually. The portable build handles all four here.
    block
      real(real64) :: unused32(n),unused14(n)
      do j=1,4
        if (btest(mask,j-1)) cycle
        call dual_rsqrt_pow_integrals_r64(z(j),w(j),n,weights(:,j),unused32,unused14,ier,.false.)
        if (ier/=0) return
        call rsqrt_pow_integrals_apply_gl_transform_one_r64(n,hi,lo,weights(:,j))
      end do
    end block
  end procedure
#endif

  ! Separate so that the vector path allocates no automatic arrays.
  subroutine rsqrt_pow_integrals_apply_gl_transform_portable_r64(n,hi,lo,moments)
    integer(int64), intent(in) :: n
    real(real64), intent(in) :: hi(n,n),lo(n,n)
    real(real64), intent(inout) :: moments(n,2)
    real(real64) :: total(n),correction(n),term(n),next(n),delta(n),moment
    integer(int64) :: j,k

    do j=1,2
      total=0
      correction=0
      do k=1,n
        moment=moments(k,j)
        term=hi(:,k)*moment
        next=total+term
        delta=next-total
        correction=correction+((total-(next-delta))+(term-delta) &
             +ieee_fma(hi(:,k),moment,-term)+lo(:,k)*moment)
        total=next
      end do
      moments(:,j)=total+correction
    end do
  end subroutine
end submodule gl_transform
