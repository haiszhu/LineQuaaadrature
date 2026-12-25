! Moment-to-node transform: the nodal weights w(1:n) with sum_i w(i) t(i)**k = I_k,
! k=0,...,n-1, turn the monomial moments of rsqrt_pow_integrals_r64 and
! dual_rsqrt_pow_integrals_r64 into weights on the Gauss-Legendre nodes t.
submodule (line_ssq_moments) gl_transform
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none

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
    if(apply_gl(n,hi,lo,moments)==0)return
    call rsqrt_pow_integrals_apply_gl_transform_portable_r64(n,hi,lo,moments)
  end procedure

  module procedure rsqrt_pow_integrals_apply_gl_transform_one_r64
    if(apply_gl_one(n,hi,lo,moments)==0)return
    ! Preserve the backend's summation order for every other rule.
    block
      real(real64) :: pair(n,2)
      pair(:,1)=moments
      pair(:,2)=0
      call rsqrt_pow_integrals_apply_gl_transform_r64(n,hi,lo,pair)
      moments=pair(:,1)
    end block
  end procedure

  module procedure dual_rsqrt_pow_weights_r64
    integer(c_int) :: done(count)
    integer(int64) :: j

    ier=0
    if (dual_weights(n,count,z,w,hi,lo,weights,done)==0) return
    ! The kernel leaves a target outside its domain. Take it on its own, with
    ! the domain tests and the fallback of the one-target routine.
    block
      real(real64) :: unused32(n),unused14(n)
      do j=1,count
        if (done(j)==1) cycle
        call dual_rsqrt_pow_integrals_r64(z(j),w(j),n,weights(:,j),unused32,unused14,ier,.false.)
        if (ier/=0) return
        call rsqrt_pow_integrals_apply_gl_transform_one_r64(n,hi,lo,weights(:,j))
      end do
    end block
  end procedure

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
