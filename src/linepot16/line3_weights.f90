module linepot16_line_weights_mod
  use iso_fortran_env, only: int32, int64, real64
  use ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use rootfinder16_mod, only: line_quad_l4_screen_r64, &
      line_quad_l4_refine_r64
  use line_ssq_moments, only: rsqrt_pow_integrals_r64, rsqrt_pow_integrals_apply_gl_transform_r64, &
      rsqrt_pow_remainder_moments_r64
#ifdef LINEPOT16_APPLE_SME
  use line_ssq_moments, only: rsqrt_pow_integrals_two_r64
#endif
#if defined(LINEPOT16_APPLE_SME) || defined(LINEPOT16_LINUX_X86)
  use iso_c_binding, only: c_int, c_int64_t, c_double, c_double_complex
#endif
  implicit none
  private
  public :: linepot16_line3weights_uniform_refinement_r64, linepot16_build_ssq_weights_r64

  interface
    subroutine dgemm(transa,transb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc)
      import :: real64, int32
      character(len=1), intent(in) :: transa, transb
      integer(int32), intent(in) :: m, n, k, lda, ldb, ldc
      real(real64), intent(in) :: alpha, beta, a(lda,*), b(ldb,*)
      real(real64), intent(inout) :: c(ldc,*)
    end subroutine
  end interface

#ifdef LINEPOT16_APPLE_SME
  ! NEON inverse powers accumulated on SME where linepot16_sme_available()
  ! answers nonzero, through dgemm otherwise.
  interface
    subroutine polish_neon(n,tx0,sx0,tx1,sx1,tgl,lambda,z) bind(C,name='linepot16_polish_neon')
      import c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: tx0(*),sx0(*),tx1(*),sx1(*),tgl(*),lambda(*)
      complex(c_double_complex), intent(inout) :: z(2)
    end subroutine
#ifdef SSQMOMENTS16_APPLE_NEON
    integer(c_int) function remainder_neon(n,z,t,hi,lo,depth,w1,c) bind(C,name='ssqmoments16_remainder_neon')
      import c_int,c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: n
      integer(c_int), value :: depth
      complex(c_double_complex), intent(in) :: z(2)
      real(c_double), intent(in) :: t(n),hi(n,n),lo(n,n)
      real(c_double), intent(out) :: w1(n,2)
      complex(c_double_complex), intent(out) :: c(3,2)
    end function
#endif
    subroutine sme_weights(n,nq,batch,stride,sx,p,sx0,tx,ids,w1,w3,w5,e1,e3,e5,work,max_power,w7,e7) &
        bind(C,name='linepot16_sme_weights')
      import c_int64_t,c_double
      integer(c_int64_t), value :: n,nq,batch,stride,max_power
      real(c_double), intent(in) :: sx(*),p(*),sx0(*),tx(*)
      integer(c_int64_t), intent(in) :: ids(*)
      real(c_double), intent(inout) :: w1(*),w3(*),w5(*),e1(*),e3(*),e5(*),work(*)
      real(c_double), intent(inout), optional :: w7(*),e7(*)
    end subroutine
    subroutine identity_weights(n,batch,stride,sx,wt,tx,ids,w1,w3,w5,e1,e3,e5,max_power,w7,e7) &
        bind(C,name='linepot16_line3_identity')
      import c_int64_t,c_double
      integer(c_int64_t), value :: n,batch,stride,max_power
      real(c_double), intent(in) :: sx(*),wt(*),tx(*)
      integer(c_int64_t), intent(in) :: ids(*)
      real(c_double), intent(inout) :: w1(*),w3(*),w5(*),e1(*),e3(*),e5(*)
      real(c_double), intent(inout), optional :: w7(*),e7(*)
    end subroutine
  end interface
#endif

#ifdef LINEPOT16_LINUX_X86
  interface
    integer(c_int) function use_ssq_avx2() bind(C,name='linepot16_use_ssq_avx2')
      import c_int
    end function
    subroutine polish_avx2(n,tx,sx,ids,tgl,lambda,z) bind(C,name='linepot16_polish_avx2')
      import c_int64_t,c_double,c_double_complex
      integer(c_int64_t),value :: n
      integer(c_int64_t),intent(in) :: ids(2,4)
      real(c_double),intent(in) :: tx(*),sx(*),tgl(*),lambda(*)
      complex(c_double_complex),intent(inout) :: z(4)
    end subroutine
#ifdef SSQMOMENTS16_LINUX_X86
    integer(c_int) function single_four(n,z,t,hi,lo,depth,w1,w3,c) bind(C,name='ssqmoments16_single_four')
      import c_int,c_int64_t,c_double,c_double_complex
      integer(c_int64_t),value :: n
      integer(c_int),value :: depth
      complex(c_double_complex),intent(in) :: z(4)
      real(c_double),intent(in) :: t(n),hi(n,n),lo(n,n)
      real(c_double),intent(out) :: w1(n,4),w3(n,4)
      complex(c_double_complex),intent(out) :: c(3,4)
    end function
#endif
    subroutine ssq_scale_avx2(n,tx,sx,w1,w3,w5,e1,e3,e5,w7,e7) bind(C,name='linepot16_ssq_scale_avx2')
      import c_int64_t,c_double
      integer(c_int64_t),value :: n
      real(c_double),intent(in) :: tx(*),sx(*),w1(*),w3(*),w5(*)
      real(c_double),intent(out) :: e1(*),e3(*),e5(*)
      real(c_double),intent(in),optional :: w7(*)
      real(c_double),intent(out),optional :: e7(*)
    end subroutine
    integer(c_int) function try_uniform_avx2(n,nref,batch,stride,sx,wparam,packed_p,sx0,tx,ids,power, &
         w1,w3,w5,e1,e3,e5,w7,e7) bind(C,name='linepot16_try_uniform_avx2')
      import c_int,c_int64_t,c_double
      integer(c_int64_t), value :: n,nref,batch,stride,power
      real(c_double), intent(in) :: sx(*),wparam(*),sx0(*),tx(*)
      real(c_double), intent(in), optional :: packed_p(*)
      integer(c_int64_t), intent(in) :: ids(*)
      real(c_double), intent(inout) :: w1(*),w3(*),w5(*),e1(*),e3(*),e5(*)
      real(c_double), intent(inout), optional :: w7(*),e7(*)
    end function
  end interface
#endif

contains

  subroutine linepot16_line3weights_uniform_refinement_r64( &
      m, tx, nquad, sbdnp, rfc, nq, sxbd0, sxbd, wparam, p, &
      w1, w3, w5, weff1, weff3, weff5, max_power, w7, weff7)
    ! max_power = 1 or 3 (default 5) skips the higher inverse powers, as in
    ! linepot16_build_ssq_weights_r64, and leaves their w and weff alone.
    ! max_power = 7 adds 1/R^7 in w7 and weff7.
    integer(int64), intent(in) :: m, nquad, sbdnp, rfc(sbdnp,m), nq(4)
    real(real64), intent(in) :: tx(3,m), sxbd0(3,nquad,sbdnp)
    real(real64), intent(in) :: sxbd(3,sum(nq),sbdnp), wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(inout) :: w1(nquad,sbdnp,m), w3(nquad,sbdnp,m), w5(nquad,sbdnp,m)
    real(real64), intent(inout) :: weff1(nquad,sbdnp,m), weff3(nquad,sbdnp,m), weff5(nquad,sbdnp,m)
    integer, intent(in), optional :: max_power
    real(real64), intent(inout), optional :: w7(nquad,sbdnp,m), weff7(nquad,sbdnp,m)

    real(real64), allocatable :: kernel(:,:,:), effective(:,:,:)
    real(real64) :: d(3), r2, r, inv2
    integer(int64) :: offset(0:4), targets(m)
    integer(int64) :: e, i, j, lo, hi, batch, k, row
    integer :: level, power
#if defined(LINEPOT16_APPLE_SME) || defined(LINEPOT16_LINUX_X86)
    logical :: fused, identity
#endif
#ifdef LINEPOT16_APPLE_SME
    integer(int64) :: npowers
    real(real64), allocatable :: packed_p(:,:), work(:)
#elif defined(LINEPOT16_LINUX_X86)
    real(real64), allocatable :: packed_p(:,:)
#endif

    if (m == 0 .or. sbdnp == 0 .or. nquad == 0) return
    power = 5
    if (present(max_power)) power = max_power
    if (power /= 1 .and. power /= 3 .and. power /= 5 .and. power /= 7) &
        error stop 'linepot16_line3weights_uniform_refinement_r64: max_power must be 1, 3, 5 or 7'
    if (power == 7 .and. .not. (present(w7) .and. present(weff7))) &
        error stop 'linepot16_line3weights_uniform_refinement_r64: max_power = 7 needs w7 and weff7'
#ifdef LINEPOT16_APPLE_SME
    if (nquad == 16 .or. nquad == 24) then
      ! Inverse powers for the largest edge-level batch: 24 values per node and
      ! 8-target block, 32 with 1/R^7.
      npowers = 0
      do level = 1, 4
        do e = 1, sbdnp
          npowers = max(npowers, ((count(rfc(e,:) == level-1)+7)/8)*nq(level))
        end do
      end do
      ! Packed targets, contiguous outputs, 128-byte alignment slack, inverse powers.
      k = max(3,(power+1)/2)
      allocate(work(24*((m+7)/8)+k*nquad*m+16+8*k*npowers))
    end if
#endif

    offset(0) = 0
    do level = 1, 4
      offset(level) = offset(level-1)+nq(level)
    end do

    do level = 1, 4
      lo = offset(level-1)+1
      hi = offset(level)
#if defined(LINEPOT16_APPLE_SME) || defined(LINEPOT16_LINUX_X86)
      fused = (nquad == 16 .or. nquad == 24) .and. nq(level) > 0 .and. mod(nq(level),8_int64) == 0
      identity = .false.
      if (fused .and. level == 1 .and. nq(level) == nquad) then
        identity = all(sxbd(:,lo:hi,:) == sxbd0)
        do j = 1, nquad
          row = lo+j-1
          identity = identity .and. p(row,j)==1 .and. all(p(row,:j-1)==0) .and. all(p(row,j+1:)==0)
        end do
      end if
      if (fused .and. .not.identity) then
        allocate(packed_p(nquad,nq(level)))
        do j = 1, nq(level)
          row = lo+j-1
          packed_p(:,j) = p(row,:)*wparam(row)
        end do
      end if
#endif
      do e = 1, sbdnp
        batch = 0
        do i = 1, m
          if (rfc(e,i) /= level-1) cycle
          batch = batch+1
          targets(batch) = i
        end do
        if (batch == 0) cycle
#ifdef LINEPOT16_APPLE_SME
        if (identity .and. power == 7) then
          call identity_weights(nquad,batch,nquad*sbdnp,sxbd0(1,1,e),wparam(lo),tx,targets, &
              w1(1,e,1),w3(1,e,1),w5(1,e,1),weff1(1,e,1),weff3(1,e,1),weff5(1,e,1),int(power,int64), &
              w7(1,e,1),weff7(1,e,1))
          cycle
        else if (identity) then
          call identity_weights(nquad,batch,nquad*sbdnp,sxbd0(1,1,e),wparam(lo),tx,targets, &
              w1(1,e,1),w3(1,e,1),w5(1,e,1),weff1(1,e,1),weff3(1,e,1),weff5(1,e,1),int(power,int64))
          cycle
        end if
        if (fused .and. power == 7) then
          call sme_weights(nquad,nq(level),batch,nquad*sbdnp,sxbd(1,lo,e),packed_p,sxbd0(1,1,e),tx,targets, &
              w1(1,e,1),w3(1,e,1),w5(1,e,1),weff1(1,e,1),weff3(1,e,1),weff5(1,e,1),work,int(power,int64), &
              w7(1,e,1),weff7(1,e,1))
          cycle
        else if (fused) then
          call sme_weights(nquad,nq(level),batch,nquad*sbdnp,sxbd(1,lo,e),packed_p,sxbd0(1,1,e),tx,targets, &
              w1(1,e,1),w3(1,e,1),w5(1,e,1),weff1(1,e,1),weff3(1,e,1),weff5(1,e,1),work,int(power,int64))
          cycle
        end if
#endif
#ifdef LINEPOT16_LINUX_X86
        if (fused .and. power == 7) then
          if(try_uniform_avx2(nquad,nq(level),batch,nquad*sbdnp,sxbd(1,lo,e),wparam(lo),packed_p, &
               sxbd0(1,1,e),tx,targets,int(power,int64),w1(1,e,1),w3(1,e,1),w5(1,e,1), &
               weff1(1,e,1),weff3(1,e,1),weff5(1,e,1),w7(1,e,1),weff7(1,e,1))/=0)cycle
        else if (fused) then
          if(try_uniform_avx2(nquad,nq(level),batch,nquad*sbdnp,sxbd(1,lo,e),wparam(lo),packed_p, &
               sxbd0(1,1,e),tx,targets,int(power,int64),w1(1,e,1),w3(1,e,1),w5(1,e,1), &
               weff1(1,e,1),weff3(1,e,1),weff5(1,e,1))/=0)cycle
        end if
#endif
        allocate(effective(nquad,batch,4))
        allocate(kernel(nq(level),batch,4))
        do k = 1, batch
          i = targets(k)
          do j = 1, nq(level)
            row = lo+j-1
            ! Form the displacement before the norm for near-edge targets.
            d = sxbd(:,row,e)-tx(:,i)
            r2 = sum(d*d)
            inv2 = 1/r2
            kernel(j,k,1) = wparam(row)/sqrt(r2)
            kernel(j,k,2) = kernel(j,k,1)*inv2
            kernel(j,k,3) = kernel(j,k,2)*inv2
            if (power == 7) kernel(j,k,4) = kernel(j,k,3)*inv2
          end do
        end do

        effective = 0
        if (nq(level) > 0) then
          do j = 1, (power+1)/2
            call dgemm('T','N',int(nquad,int32),int(batch,int32),int(nq(level),int32),1.0_real64,p(lo,1), &
                int(size(p,1),int32),kernel(1,1,j),int(nq(level),int32),0.0_real64,effective(1,1,j),int(nquad,int32))
          end do
        end if
        deallocate(kernel)
        do k = 1, batch
          i = targets(k)
          weff1(:,e,i) = effective(:,k,1)
          if (power >= 3) weff3(:,e,i) = effective(:,k,2)
          if (power >= 5) weff5(:,e,i) = effective(:,k,3)
          if (power == 7) weff7(:,e,i) = effective(:,k,4)
          do j = 1, nquad
            d = sxbd0(:,j,e)-tx(:,i)
            r2 = sum(d*d)
            r = sqrt(r2)
            w1(j,e,i) = effective(j,k,1)*r
            if (power >= 3) w3(j,e,i) = effective(j,k,2)*(r*r2)
            if (power >= 5) w5(j,e,i) = effective(j,k,3)*(r*r2*r2)
            if (power == 7) w7(j,e,i) = effective(j,k,4)*(r*r2*r2*r2)
          end do
        end do
        deallocate(effective)
      end do
#if defined(LINEPOT16_APPLE_SME) || defined(LINEPOT16_LINUX_X86)
      if (fused .and. .not.identity) deallocate(packed_p)
#endif
    end do
  end subroutine

  subroutine linepot16_build_ssq_weights_r64( &
      m, tx, nquad, sbdnp, nq, sxbd0, tgl, legmat, transform_hi, transform_lo, &
      rfc, troot, w1, w3, w5, weff1, weff3, weff5, max_power, w7, weff7, correction, real_limit_tol)
    ! RRQ's build_ssq_weights_r64 with the level choice of every pair.
    ! troot is the complex root of |edge(t) - target|^2 from rootfinder16.
    ! rfc(e,i) = 0..3 is the coarsest level L1-L4 (nq/nquad subpanels) whose
    ! Bernstein ellipses, rho = exp(20/nquad), exclude troot; rfc = 4 means
    ! even L4 does not, and those pairs get singularity swap weights: the
    ! ssqmoments16 moments of 1/|t - troot|^k, the moment-to-node transform
    ! prepared by rsqrt_pow_integrals_prepare_gl_transform_r64 for tgl, and
    ! w_k = lambda_k |t - troot|^k. Other pairs keep their weights, for
    ! linepot16_line3weights_uniform_refinement_r64. A root that does not
    ! converge gives rfc = 3 and a NaN troot. legmat(k,j) =
    ! (2k-1)/2 wgl(j) P_{k-1}(tgl(j)). max_power = 1 or 3 (default 5) skips
    ! the higher moments and leaves NaN in the rfc = 4
    ! weights of the skipped powers; max_power = 0 gives only rfc and troot
    ! and leaves every weight alone. max_power = 7 adds 1/R^7 in w7 and
    ! weff7, which are needed then and get NaN at rfc = 4 with a lower power.
    ! It chooses the levels with rho = exp(23/nquad): a Gauss rule's error at
    ! the ellipse grows with the power, most for a target on the edge's
    ! continuation, where the root is nearly real, and exp(20/nquad) leaves
    ! 1/R^7 at 7e-12 there.
    ! Optional correction(j,e,i) returns K_(2j+1) for a nonreal rfc=4
    ! root. Only w1 and weff1 are built there. For all other pairs the
    ! correction is zero and direct weights follow the usual rules.
    ! Its first dimension selects the highest power (1,2,3 -> 3,5,7).
    ! With correction and power 7, a positive real_limit_tol opts into the
    ! real limit for polished exterior roots with |Im(z)| below the tolerance.
    ! Return a real troot, w1 and weff1 only, with zero complex corrections.
    ! The caller then applies the real exterior Taylor moments.
    integer(int64), intent(in) :: m, nquad, sbdnp, nq(4)
    real(real64), intent(in) :: tx(3,m), sxbd0(3,nquad,sbdnp), tgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    integer(int64), intent(out) :: rfc(sbdnp,m)
    complex(real64), intent(out) :: troot(sbdnp,m)
    real(real64), intent(inout) :: w1(nquad,sbdnp,m), w3(nquad,sbdnp,m), w5(nquad,sbdnp,m)
    real(real64), intent(inout) :: weff1(nquad,sbdnp,m), weff3(nquad,sbdnp,m), weff5(nquad,sbdnp,m)
    integer, intent(in), optional :: max_power
    real(real64), intent(inout), optional :: w7(nquad,sbdnp,m), weff7(nquad,sbdnp,m)
    complex(real64), intent(out), optional :: correction(:,:,:)
    real(real64), intent(in), optional :: real_limit_tol
    ! RRQ refines with the first 16 Legendre coefficients.
    integer(int64), parameter :: max_coefficients = 16
    real(real64) :: sx(nquad,3,sbdnp), coeff(min(nquad,max_coefficients),3,sbdnp), lambda(nquad)
    real(real64) :: relative(nquad,3), moments(nquad,2), i5(nquad), i7(nquad), dist(nquad)
    real(real64) :: rho, inverse_major, inverse_minor, position, local, panels(4), nan, tol
    complex(real64) :: tinit(sbdnp,m), z, offset(nquad), inverse(nquad), q(nquad), s0, x(3), dx(3), step
    integer(int64) :: ifconv(sbdnp,m), nc, e, i, j, k, segment, status
#ifdef LINEPOT16_APPLE_SME
    integer(int64), allocatable :: ssq(:,:)
    integer(int64) :: count_ssq, first, lane, last, e2, i2
    complex(real64) :: roots(2)
    real(real64) :: pair1(nquad,2), pair3(nquad,2)
    logical :: paired
#ifdef SSQMOMENTS16_APPLE_NEON
    complex(real64) :: pair_k(3,2)
    real(real64) :: d(3)
    integer(c_int) :: depth
#endif
#endif
    integer :: level, power, direct_power
    logical :: refine(sbdnp,m)
#ifdef LINEPOT16_LINUX_X86
    logical :: vector
    integer(int64) :: count_ssq, first, lane, live, ids(2,4), edge, target
    integer(c_int) :: mask, depth
    complex(real64) :: roots(4), corrections(3,4)
    real(real64) :: batch1(nquad,4), batch3(nquad,4), d(3), r2, r
    vector=use_ssq_avx2()/=0.and.(nquad==16.or.nquad==24)
#endif

    if (m == 0 .or. sbdnp == 0 .or. nquad == 0) return
    power = 5
    if (present(correction)) power = 2*size(correction,1)+1
    if (present(max_power)) power = max_power
    if (power /= 0 .and. power /= 1 .and. power /= 3 .and. power /= 5 .and. power /= 7) &
        error stop 'linepot16_build_ssq_weights_r64: max_power must be 0, 1, 3, 5 or 7'
    if (power == 7 .and. .not. (present(w7) .and. present(weff7))) &
        error stop 'linepot16_build_ssq_weights_r64: max_power = 7 needs w7 and weff7'
    if (present(correction)) then
      if (power < 3 .or. size(correction,1) /= (power-1)/2 .or. &
          size(correction,2) /= sbdnp .or. size(correction,3) /= m) &
          error stop 'linepot16_build_ssq_weights_r64: correction needs ((max_power-1)/2,edges,targets), max_power=3,5,7'
      correction = 0
    end if
    tol = 0
    if (present(real_limit_tol) .and. present(correction) .and. power == 7) tol = max(0._real64,real_limit_tol)
    direct_power = power
    nan = ieee_value(nan,ieee_quiet_nan)
    nc = min(nquad,max_coefficients)
    do e = 1, sbdnp
      sx(:,:,e) = transpose(sxbd0(:,:,e))
      coeff(:,:,e) = matmul(legmat(:nc,:),sx(:,:,e))
    end do
    ! Barycentric weights of the Gauss nodes.
    do j = 1, nquad
      lambda(j) = 1
      do k = 1, nquad
        if (k /= j) lambda(j) = lambda(j)*(tgl(j)-tgl(k))
      end do
      lambda(j) = 1/lambda(j)
    end do

    ! The level decision needs every chord seed, including distant pairs.
    call line_quad_l4_screen_r64(m,tx,nquad,sbdnp,tgl,sx,tinit,refine,all_seeds=.true.)
    refine = .true.
    troot = tinit
    ifconv = 0
    call line_quad_l4_refine_r64(m,tx,nc,sbdnp,coeff,tinit,refine,troot,ifconv)

    rho = exp(20.0_real64/real(nquad,real64))
    if (power == 7) rho = exp(23.0_real64/real(nquad,real64))
    inverse_major = 2/(rho+1/rho)
    inverse_minor = 2/(rho-1/rho)
    panels = real(nq/nquad,real64)
#ifdef LINEPOT16_APPLE_SME
    paired = .not.present(correction) .and. (power == 1 .or. power == 3) .and. (nquad == 16 .or. nquad == 24)
#ifdef SSQMOMENTS16_APPLE_NEON
    if (present(correction)) paired = nquad == 16 .or. nquad == 24
    depth = (power-1)/2
#endif
    count_ssq = 0
    if (paired) allocate(ssq(2,m*sbdnp))
#elif defined(LINEPOT16_LINUX_X86)
    count_ssq = 0
#endif
    do i = 1, m
      do e = 1, sbdnp
        if (ifconv(e,i) /= 1) then
          rfc(e,i) = 3
          troot(e,i) = cmplx(nan,nan,kind=real64)
          cycle
        end if
        z = troot(e,i)
        rfc(e,i) = 4
        do level = 1, 4
          ! Nearest subpanel of the level, in its local coordinate.
          position = max(-1.0_real64,min(1.0_real64,real(z,real64)))
          segment = min(int(panels(level),int64),1+int(floor(panels(level)*(position+1)/2),int64))
          local = panels(level)*(real(z,real64)+1)-(2*segment-1)
          if ((inverse_major*local)**2+(inverse_minor*panels(level)*aimag(z))**2 < 1) cycle
          rfc(e,i) = level-1
          exit
        end do
        if (rfc(e,i) < 4) cycle
#ifdef LINEPOT16_APPLE_SME
        ! Pair swaps for both Newton and the moment recurrence. Preserve slots
        ! even when consecutive roots come from different edges.
        if (paired) then
          count_ssq = count_ssq + 1
          ssq(:,count_ssq) = [e,i]
          cycle
        end if
#elif defined(LINEPOT16_LINUX_X86)
        if (vector) then
          count_ssq = count_ssq+1
          cycle
        end if
#endif
        ! The weights amplify a root error by 1/Im(troot), and the root above
        ! carries rounding of the coordinates' magnitude. Newton on the
        ! barycentric interpolant of the target-relative nodes, O(nquad) a
        ! step, leaves rounding of |edge - target| only. It converges
        ! quadratically, so a step below 1e-8 Im(z) leaves nothing above that
        ! rounding. From the batch root one step does; five allow a start
        ! 30% off.
          do j = 1, nquad
            relative(j,:) = sxbd0(:,j,e)-tx(:,i)
          end do
          do k = 1, 5
            offset = z-tgl
            inverse = conjg(offset)/(real(offset,real64)**2+aimag(offset)**2)
            q = lambda*inverse
            s0 = sum(q)
            do j = 1, 3
              x(j) = sum(q*relative(:,j))/s0
            end do
            q = q*inverse
            do j = 1, 3
              dx(j) = sum(q*(x(j)-relative(:,j)))/s0
            end do
            step = sum(x*x)/(2*sum(x*dx))
            z = z-step
            if (abs(step) <= 1e-8_real64*abs(aimag(z))) exit
          end do
        if (tol > 0) then
          if (abs(real(z,real64)) > 1 .and. abs(aimag(z)) < tol) z = real(z,real64)
        end if
        troot(e,i) = z
        if (power == 0) cycle
        ! Real exterior roots use direct weights unless the caller handles the limit.
        if (present(correction)) direct_power = merge(1,power,aimag(z) /= 0 .or. (tol > 0 .and. abs(real(z,real64)) > 1))
        if (direct_power == 7) then
          call rsqrt_pow_integrals_r64(z,nquad,moments(:,1),moments(:,2),i5,status,max_power=direct_power,i7=i7)
        else
          call rsqrt_pow_integrals_r64(z,nquad,moments(:,1),moments(:,2),i5,status,max_power=direct_power)
        end if
        if (status /= 0) error stop 'linepot16_build_ssq_weights_r64: singularity swap moments failed'
        call store_weights(e,i,z)
      end do
    end do
#ifdef LINEPOT16_APPLE_SME
    do first = 1, count_ssq, 2
      ! For an odd tail, duplicate its input for Newton and use just
      ! the first lane for the one-root moment call.
      last = min(first+1,count_ssq)
      e = ssq(1,first)
      i = ssq(2,first)
      e2 = ssq(1,last)
      i2 = ssq(2,last)
      roots = [troot(e,i),troot(e2,i2)]
      call polish_neon(nquad,tx(:,i),sxbd0(:,:,e),tx(:,i2),sxbd0(:,:,e2),tgl,lambda,roots)
      if (tol > 0) then
        where (abs(real(roots,real64)) > 1 .and. abs(aimag(roots)) < tol) roots = real(roots,real64)
      end if
      troot(e,i) = roots(1)
      if (first < last) troot(e2,i2) = roots(2)
#ifdef SSQMOMENTS16_APPLE_NEON
      ! A pair containing a real-limit lane needs the per-root path below.
      if (present(correction) .and. first < last .and. (tol == 0 .or. all(aimag(roots) /= 0))) then
        if (remainder_neon(nquad,roots,tgl,transform_hi,transform_lo,depth,pair1,pair_k) /= 0) then
          do lane = 1, 2
            e = ssq(1,first+lane-1)
            i = ssq(2,first+lane-1)
            correction(:,e,i) = pair_k(:depth,lane)
            w1(:,e,i) = pair1(:,lane)
            w3(:,e,i) = nan
            w5(:,e,i) = nan
            weff3(:,e,i) = nan
            weff5(:,e,i) = nan
            if (present(w7)) w7(:,e,i) = nan
            if (present(weff7)) weff7(:,e,i) = nan
            do j = 1, nquad
              d = sxbd0(:,j,e)-tx(:,i)
              weff1(j,e,i) = pair1(j,lane)/sqrt(sum(d*d))
            end do
          end do
          cycle
        end if
      end if
#endif
      if (first < last .and. .not.present(correction)) then
        call rsqrt_pow_integrals_two_r64(roots,nquad,pair1,pair3,status)
        if (status /= 0) error stop 'linepot16_build_ssq_weights_r64: paired moments failed'
        do lane = 1, 2
          moments(:,1) = pair1(:,lane)
          moments(:,2) = pair3(:,lane)
          call store_weights(ssq(1,first+lane-1),ssq(2,first+lane-1),roots(lane))
        end do
      else
        ! Odd tail or a pair outside the NEON domain.
        do lane = 1, last-first+1
          z = roots(lane)
          if (present(correction)) direct_power = merge(1,power,aimag(z) /= 0 .or. (tol > 0 .and. abs(real(z,real64)) > 1))
          call rsqrt_pow_integrals_r64(z,nquad,moments(:,1),moments(:,2),i5,status,max_power=direct_power,i7=i7)
          if (status /= 0) error stop 'linepot16_build_ssq_weights_r64: single moments failed'
          call store_weights(ssq(1,first+lane-1),ssq(2,first+lane-1),z)
        end do
      end if
    end do
#elif defined(LINEPOT16_LINUX_X86)
    ! Scan the existing level flags in target and edge order. Only four
    ! indices need storage. Repeat the last valid pair for a short tail.
    edge = 0
    target = 1
    depth = merge((power-1)/2,0,present(correction))
    do first = 1, count_ssq, 4
      live = min(4_int64,count_ssq-first+1)
      do lane = 1, 4
        if (lane <= live) then
          do
            edge = edge+1
            if (edge > sbdnp) then
              edge = 1
              target = target+1
            end if
            if (rfc(edge,target) == 4) exit
          end do
        end if
        ids(:,lane) = [edge,target]
        roots(lane) = troot(edge,target)
      end do
      call polish_avx2(nquad,tx,sxbd0,ids,tgl,lambda,roots)
      if (tol > 0) then
        where (abs(real(roots,real64)) > 1 .and. abs(aimag(roots)) < tol) roots = real(roots,real64)
      end if
      mask = 0
#ifdef SSQMOMENTS16_LINUX_X86
      if (present(correction) .or. power == 3) &
        mask = single_four(nquad,roots,tgl,transform_hi,transform_lo,depth,batch1,batch3,corrections)
#endif
      do lane = 1, live
        e = ids(1,lane)
        i = ids(2,lane)
        z = roots(lane)
        troot(e,i) = z
        if (power == 0) cycle
        if (.not.btest(mask,int(lane-1))) then
          ! Exterior roots and exceptional seeds keep their own precision and real-limit rule.
          if (present(correction)) direct_power = merge(1,power,aimag(z) /= 0 .or. (tol > 0 .and. abs(real(z,real64)) > 1))
          call rsqrt_pow_integrals_r64(z,nquad,moments(:,1),moments(:,2),i5,status,max_power=direct_power,i7=i7)
          if (status /= 0) error stop 'linepot16_build_ssq_weights_r64: single moments failed'
          call store_weights(e,i,z)
          cycle
        end if
        w1(:,e,i) = batch1(:,lane)
        if (present(correction)) then
          correction(:,e,i) = corrections(:depth,lane)
          w3(:,e,i) = nan
          weff3(:,e,i) = nan
        else
          w3(:,e,i) = batch3(:,lane)
        end if
        w5(:,e,i) = nan
        weff5(:,e,i) = nan
        if (present(w7)) w7(:,e,i) = nan
        if (present(weff7)) weff7(:,e,i) = nan
        do j = 1, nquad
          d = sxbd0(:,j,e)-tx(:,i)
          r2 = sum(d*d)
          r = sqrt(r2)
          weff1(j,e,i) = batch1(j,lane)/r
          if (.not.present(correction)) weff3(j,e,i) = batch3(j,lane)/(r*r2)
        end do
      end do
    end do
#endif
  contains
    ! Apply the same compensated GL transform and distance scaling to each
    ! result, regardless of how its moments were computed.
    subroutine store_weights(e,i,z)
      integer(int64), intent(in) :: e,i
      complex(real64), intent(in) :: z
      integer(int64) :: j
      real(real64) :: d(3), r, r2
      if (direct_power == 1) moments(:,2) = 0
      call rsqrt_pow_integrals_apply_gl_transform_r64(nquad,transform_hi,transform_lo,moments)
      dist = abs(tgl-z)
      w1(:,e,i) = moments(:,1)*dist
      if (present(correction) .and. direct_power == 1 .and. aimag(z) /= 0) then
        call rsqrt_pow_remainder_moments_r64(z,nquad,tgl,w1(:,e,i),correction(:,e,i),status)
        if (status /= 0) error stop 'linepot16_build_ssq_weights_r64: remainder moments failed'
      end if
      w3(:,e,i) = nan
      if (direct_power >= 3) w3(:,e,i) = moments(:,2)*dist**3
      w5(:,e,i) = nan
      if (present(w7)) w7(:,e,i) = nan
      if (direct_power >= 5) then
        moments(:,1) = i5
        moments(:,2) = 0
        if (direct_power == 7) moments(:,2) = i7
        call rsqrt_pow_integrals_apply_gl_transform_r64(nquad,transform_hi,transform_lo,moments)
        w5(:,e,i) = moments(:,1)*dist**5
        if (direct_power == 7) w7(:,e,i) = moments(:,2)*dist**7
      end if
#ifdef LINEPOT16_LINUX_X86
      if(vector)then
        if(present(w7).and.present(weff7))then
          call ssq_scale_avx2(nquad,tx(:,i),sxbd0(:,:,e),w1(:,e,i),w3(:,e,i),w5(:,e,i), &
               weff1(:,e,i),weff3(:,e,i),weff5(:,e,i),w7(:,e,i),weff7(:,e,i))
        else
          call ssq_scale_avx2(nquad,tx(:,i),sxbd0(:,:,e),w1(:,e,i),w3(:,e,i),w5(:,e,i), &
               weff1(:,e,i),weff3(:,e,i),weff5(:,e,i))
        end if
        return
      end if
#endif
      do j = 1, nquad
        d = sxbd0(:,j,e)-tx(:,i)
        r2 = sum(d*d)
        r = sqrt(r2)
        weff1(j,e,i) = w1(j,e,i)/r
        weff3(j,e,i) = w3(j,e,i)/(r*r2)
        weff5(j,e,i) = w5(j,e,i)/(r*r2*r2)
        if (present(w7) .and. present(weff7)) weff7(j,e,i) = w7(j,e,i)/(r*r2*r2*r2)
      end do
    end subroutine
  end subroutine
end module
