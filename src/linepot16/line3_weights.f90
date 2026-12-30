! Weights at the Gauss nodes t_j of an edge y(t), t in [-1,1], for the integrals of a smooth f over a power of the
! distance R(t) = |y(t)-x| to a target x:
!
!     int f(t)/R(t)^p dt = sum_j weff_p(j) f(t_j) ,   weff_p = w_p/R^p ,   p = 1, 3, 5, 7 .
!
! The steps, for every order:
!   1. Root      R^2 has a complex root z near the edge, and how close it is to [-1,1] decides the rest (rootfinder16).
!   2. Level     rfc = 0 to 3 is the coarsest of up to four uniform subdivisions of the edge whose Gauss rule is accurate:
!                the Bernstein ellipses of its panels leave z outside. rfc = 4 if none does.
!   3. Uniform   rfc = 0 to 3: the Gauss rule wparam on the level's nodes s_q, with f interpolated there by the matrix p:
!                weff_p(j) = sum_q p(q,j) wparam(q)/R(s_q)^p.
!   4. Swap      rfc = 4: 1/R^p = (|t-z|/R)^p / |t-z|^p. The first factor is smooth. The second integrates in closed form,
!                with nodal weights lambda_p (ssqmoments16), so that w_p = lambda_p |t-z|^p. Or lambda_1 serves every
!                power, and correction returns what it misses of the higher ones.
! linepot_build_ssq_weights_r64 takes steps 1, 2 and 4, and linepot_line3weights_uniform_refinement_r64 step 3. An order's
! own arguments pick its version. At order 4 solidangle16 computes the uniform integrals of t^k/R^p with the solid angle.
!
! The tuned kernels are tried first and return 0 when they did the work; the code here is what they compute, and runs
! where they decline.
module linepot_line_weights_mod
  use iso_fortran_env, only: int32, int64, real64
  use ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use iso_c_binding, only: c_int, c_ptr, c_null_ptr
  use rootfinder, only: line_quad_l4_screen_r64, line_quad_l4_refine_r64
  use line_ssq_moments, only: rsqrt_pow_integrals_r64, rsqrt_pow_integrals_apply_gl_transform_r64, &
      rsqrt_pow_remainder_moments_r64
  use ssqmoments16_kernels_mod, only: single_weights
  use linepot16_kernels_mod, only: uniform_weights, polish_roots, ssq_scale
  use linepot8_kernels_mod, only: ssq_gl8, line3_uniform_gl8, linepot8_gpu_build_ssq_weights_r64, &
      linepot8_gpu_line3weights_uniform_refinement_r64
  use linepot4_kernels_mod, only: levels_gl4
  implicit none
  private
  public :: linepot_line3weights_uniform_refinement_r64, linepot_build_ssq_weights_r64
  public :: linepot8_build_ssq_weights_r64      ! for a caller with a flat correction, which the shared name cannot match

  ! The tables for one order are set by rrq_reference_r64. The nr samples of an edge are the nroot nodes of
  ! the fit, then at swap+1 the nodes tgl, which give the root, and at level+1 those of the four levels one after another. At orders 16 and 8 all
  ! three start at the first sample. The ng weights go with the nodes tgl. At order 4 only swaps use them,
  ! and the edge samples end with the eight nodes tgl.
  type, public :: linepot_tables
    integer :: nv=0                                          ! nodes of a patch, 136, 36 or 10 for order 16, 8 or 4
    integer :: nr=0,ng=0,ncorr=0                             ! samples, weights and corrections of an edge
    integer :: nroot=0,swap=0,level=0
    integer :: power(13)=0                                   ! the highest p of 1/R^p, for each ikernel
    integer(int64) :: nq(4)=0
    real(real64), pointer, contiguous :: tgl(:)=>null(),wgl(:)=>null(),legmat(:,:)=>null()
    real(real64), pointer, contiguous :: transform_hi(:,:)=>null(),transform_lo(:,:)=>null()
    real(real64), pointer, contiguous :: wparam(:)=>null(),refine(:,:)=>null()
    type(c_ptr) :: gpu=c_null_ptr                            ! the GPU's tables
  end type

  ! The generic interface handles step 5 for every order.
  interface linepot_line3weights_uniform_refinement_r64
    module procedure linepot_line3weights_uniform_refinement_r64
    module procedure linepot16_line3weights_uniform_refinement_r64, linepot8_line3weights_uniform_refinement_r64
  end interface
  interface linepot_build_ssq_weights_r64
    module procedure linepot_build_ssq_weights_r64
    module procedure linepot16_build_ssq_weights_r64, linepot8_build_ssq_weights_r64, linepot4_build_ssq_weights_r64
  end interface

  interface
    subroutine dgemm(transa,transb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc)
      import :: real64, int32
      character(len=1), intent(in) :: transa, transb
      integer(int32), intent(in) :: m, n, k, lda, ldb, ldc
      real(real64), intent(in) :: alpha, beta, a(lda,*), b(ldb,*)
      real(real64), intent(inout) :: c(ldc,*)
    end subroutine
  end interface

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
    integer(int64) :: offset(0:4)
    integer(int64), allocatable :: targets(:)
    integer(int64) :: e, i, j, lo, hi, batch, k, row
    integer(int64) :: npowers
    integer :: level, power
    logical :: fused, identity
    real(real64), allocatable :: packed_p(:,:), work(:)

    if (m == 0 .or. sbdnp == 0 .or. nquad == 0) return
    power = 5
    if (present(max_power)) power = max_power
    if (power /= 1 .and. power /= 3 .and. power /= 5 .and. power /= 7) &
        error stop 'linepot16_line3weights_uniform_refinement_r64: max_power must be 1, 3, 5 or 7'
    if (power == 7 .and. .not. (present(w7) .and. present(weff7))) &
        error stop 'linepot16_line3weights_uniform_refinement_r64: max_power = 7 needs w7 and weff7'
    allocate(targets(m))
    if (nquad == 16 .or. nquad == 24) then
      ! Scratch of the tuned kernel. Inverse powers for the largest edge-level batch: 24 values per node and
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

    offset(0) = 0
    do level = 1, 4
      offset(level) = offset(level-1)+nq(level)
    end do

    do level = 1, 4
      lo = offset(level-1)+1
      hi = offset(level)
      ! The tuned kernel takes P times the weights, or no P where the level is
      ! the edge's own nodes.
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
      do e = 1, sbdnp
        batch = 0
        do i = 1, m
          if (rfc(e,i) /= level-1) cycle
          batch = batch+1
          targets(batch) = i
        end do
        if (batch == 0) cycle
        if (fused .and. power == 7) then
          if (uniform_weights(nquad,nq(level),batch,nquad*sbdnp,sxbd(1,lo,e),wparam(lo),packed_p, &
               sxbd0(1,1,e),tx,targets,int(power,int64),w1(1,e,1),w3(1,e,1),w5(1,e,1), &
               weff1(1,e,1),weff3(1,e,1),weff5(1,e,1),work,w7(1,e,1),weff7(1,e,1)) == 0) cycle
        else if (fused) then
          if (uniform_weights(nquad,nq(level),batch,nquad*sbdnp,sxbd(1,lo,e),wparam(lo),packed_p, &
               sxbd0(1,1,e),tx,targets,int(power,int64),w1(1,e,1),w3(1,e,1),w5(1,e,1), &
               weff1(1,e,1),weff3(1,e,1),weff5(1,e,1),work) == 0) cycle
        end if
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
      if (allocated(packed_p)) deallocate(packed_p)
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
    real(real64) :: rho, inverse_major, inverse_minor, position, local, panels(4), nan, tol, d(3), r2, r
    real(real64) :: batch1(nquad,4), batch3(nquad,4)
    complex(real64), allocatable :: tinit(:,:)
    complex(real64) :: roots(4), corrections(3,4), z, offset(nquad), inverse(nquad), q(nquad), s0, x(3), dx(3), step
    integer(int64), allocatable :: ifconv(:,:), ssq(:,:)
    integer(int64) :: nc, e, i, j, k, segment, status, count_ssq, first, lane, live
    integer(c_int) :: done(4), declined
    integer :: level, power, direct_power
    logical, allocatable :: refine(:,:)
    logical :: tuned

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

    allocate(tinit(sbdnp,m),ifconv(sbdnp,m),refine(sbdnp,m),ssq(2,m*sbdnp))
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
    count_ssq = 0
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
        count_ssq = count_ssq+1
        ssq(:,count_ssq) = [e,i]
      end do
    end do

    ! The swap, for up to four pairs at once, whatever their edges.
    do first = 1, count_ssq, 4
      live = min(4_int64,count_ssq-first+1)
      do lane = 1, live
        roots(lane) = troot(ssq(1,first+lane-1),ssq(2,first+lane-1))
      end do
      ! The weights amplify a root error by 1/Im(troot), and the root above
      ! carries rounding of the coordinates' magnitude. Newton on the
      ! barycentric interpolant of the target-relative nodes, O(nquad) a
      ! step, leaves rounding of |edge - target| only. It converges
      ! quadratically, so a step below 1e-8 Im(z) leaves nothing above that
      ! rounding. From the batch root one step does; five allow a start
      ! 30% off.
      tuned = polish_roots(nquad,live,tx,sxbd0,ssq(1,first),tgl,lambda,roots) == 0
      do lane = 1, merge(0_int64,live,tuned)
        e = ssq(1,first+lane-1)
        i = ssq(2,first+lane-1)
        z = roots(lane)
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
        roots(lane) = z
      end do
      if (tol > 0) then
        where (abs(real(roots(:live),real64)) > 1 .and. abs(aimag(roots(:live))) < tol) &
            roots(:live) = real(roots(:live),real64)
      end if

      ! The weights of the whole group from its moments. The kernel leaves out
      ! roots outside its domain, real ones among them.
      done = 0
      if (tuned .and. present(correction)) then
        declined = single_weights(nquad,live,roots,tgl,transform_hi,transform_lo,int(power,c_int),batch1,batch3, &
             done,corrections)
      else if (tuned .and. (power == 1 .or. power == 3)) then
        declined = single_weights(nquad,live,roots,tgl,transform_hi,transform_lo,int(power,c_int),batch1,batch3,done)
      end if
      do lane = 1, live
        e = ssq(1,first+lane-1)
        i = ssq(2,first+lane-1)
        z = roots(lane)
        troot(e,i) = z
        if (power == 0) cycle
        if (done(lane) /= 1) then
          ! Real exterior roots use direct weights unless the caller handles the limit.
          if (present(correction)) direct_power = merge(1,power,aimag(z) /= 0 .or. (tol > 0 .and. abs(real(z,real64)) > 1))
          call rsqrt_pow_integrals_r64(z,nquad,moments(:,1),moments(:,2),i5,status,max_power=direct_power,i7=i7)
          if (status /= 0) error stop 'linepot16_build_ssq_weights_r64: singularity swap moments failed'
          call store_weights(e,i,z)
          cycle
        end if
        w1(:,e,i) = batch1(:,lane)
        w3(:,e,i) = nan
        weff3(:,e,i) = nan
        w5(:,e,i) = nan
        weff5(:,e,i) = nan
        if (present(w7)) w7(:,e,i) = nan
        if (present(weff7)) weff7(:,e,i) = nan
        if (present(correction)) then
          correction(:,e,i) = corrections(:(power-1)/2,lane)
        else if (power == 3) then
          w3(:,e,i) = batch3(:,lane)
        end if
        do j = 1, nquad
          d = sxbd0(:,j,e)-tx(:,i)
          r2 = sum(d*d)
          r = sqrt(r2)
          weff1(j,e,i) = w1(j,e,i)/r
          if (power == 3 .and. .not. present(correction)) weff3(j,e,i) = w3(j,e,i)/(r*r2)
        end do
      end do
    end do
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
      dist = sqrt((tgl-real(z,real64))**2+aimag(z)**2)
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
      if (tuned .and. present(w7) .and. present(weff7)) then
        if (ssq_scale(nquad,tx(:,i),sxbd0(:,:,e),w1(:,e,i),w3(:,e,i),w5(:,e,i), &
             weff1(:,e,i),weff3(:,e,i),weff5(:,e,i),w7(:,e,i),weff7(:,e,i)) == 0) return
      else if (tuned) then
        if (ssq_scale(nquad,tx(:,i),sxbd0(:,:,e),w1(:,e,i),w3(:,e,i),w5(:,e,i), &
             weff1(:,e,i),weff3(:,e,i),weff5(:,e,i)) == 0) return
      end if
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

  subroutine linepot8_line3weights_uniform_refinement_r64(m,tx,nquad,sbdnp,rfc,nq,sxbd,wparam,p, &
       weff1,weff3,weff5,max_power)
    ! linepot16_line3weights_uniform_refinement_r64 for the levels nq of 8-node
    ! panels, without the weights w before the division by the distance. The pairs
    ! with rfc = 0 to 3 get weff1 and, for max_power = 3 and 5, weff3 and weff5.
    integer(int64), intent(in) :: m,nquad,sbdnp,rfc(sbdnp,m),nq(4)
    real(real64), intent(in) :: tx(3,m),sxbd(3,sum(nq),sbdnp),wparam(sum(nq)),p(sum(nq),nquad)
    real(real64), intent(inout) :: weff1(nquad,sbdnp,m),weff3(nquad,sbdnp,m),weff5(nquad,sbdnp,m)
    integer, intent(in) :: max_power
    integer(int64), parameter :: batch=256
    real(real64) :: kernel(maxval(nq)),r2(maxval(nq))
    integer(int64) :: e,i,first,lo,hi,n

    if (nquad/=8) error stop 'linepot8_line3weights_uniform_refinement_r64: nquad must be 8'
    if (m<1 .or. sbdnp<1) return
    do first=1,m,batch
      if (line3_uniform_gl8(min(batch,m-first+1),tx(1,first),sbdnp,rfc(1,first),nq,sxbd,wparam,p,(max_power-1_int64)/2, &
           weff1(1,1,first),weff3(1,1,first),weff5(1,1,first))/=0) exit
    end do
    do i=first,m
      do e=1,sbdnp
        if (rfc(e,i)>3) cycle
        n=nq(rfc(e,i)+1)
        lo=sum(nq(:rfc(e,i)))+1
        hi=lo+n-1
        r2(:n)=(sxbd(1,lo:hi,e)-tx(1,i))**2+(sxbd(2,lo:hi,e)-tx(2,i))**2+(sxbd(3,lo:hi,e)-tx(3,i))**2
        kernel(:n)=wparam(lo:hi)/sqrt(r2(:n))
        weff1(:,e,i)=matmul(kernel(:n),p(lo:hi,:))
        if (max_power>1) weff3(:,e,i)=matmul(kernel(:n)/r2(:n),p(lo:hi,:))
        if (max_power>3) weff5(:,e,i)=matmul(kernel(:n)/r2(:n)**2,p(lo:hi,:))
      end do
    end do
  end subroutine

  subroutine linepot8_build_ssq_weights_r64(m,tx,nquad,sbdnp,nq,sxbd0,tgl,legmat,transform_hi,transform_lo, &
       rfc,troot,w1,weff1,max_power,correction)
    ! linepot16_build_ssq_weights_r64 for the levels nq of 8-node panels. Order 8
    ! does not use transform_lo and has no weights of 1/R**3 and up. rfc = 0 to 3 is
    ! the coarsest level whose Bernstein ellipses rho exclude the root, where
    ! the Gauss rule's error is rho**(-16), about 1e-11. A root inside those of
    ! all levels takes the singularity swap, rfc = 4: weff1 are then the weights
    ! of 1/R, w1 those of 1/|t-troot| and correction(j,e,i) the remainders
    ! K_(2j+1) for max_power = 3 and 5. correction is zero elsewhere, and the
    ! weights are left to linepot8_line3weights_uniform_refinement_r64. troot has
    ! Im > 0. A root that does not converge gives rfc = 3 and a NaN troot.
    integer(int64), intent(in) :: m,nquad,sbdnp,nq(4)
    real(real64), intent(in) :: tx(3,m),sxbd0(3,nquad,sbdnp),tgl(nquad),legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad),transform_lo(nquad,nquad)
    integer(int64), intent(out) :: rfc(sbdnp,m)
    complex(real64), intent(out) :: troot(sbdnp,m)
    real(real64), intent(inout) :: w1(nquad,sbdnp,m),weff1(nquad,sbdnp,m)
    integer, intent(in) :: max_power
    complex(real64), intent(out) :: correction((max_power-1)/2,sbdnp,m)
    ! The FP64 moments of order 8 need rho < 5.
    real(real64), parameter :: rho=4.9_real64
    real(real64) :: coeff(8,3,sbdnp)
    integer(int64), allocatable :: ifconv(:,:)
    integer(int64) :: e,powers
    integer :: k,n
    real(real64) :: r2(8),wr(8,1),l1(8,1),panels,local
    complex(real64) :: k3(1),k5(1)
    integer(int64) :: i
    integer :: j

    if (nquad/=8) error stop 'linepot8_build_ssq_weights_r64: nquad must be 8'
    if (max_power/=1 .and. max_power/=3 .and. max_power/=5) &
        error stop 'linepot8_build_ssq_weights_r64: max_power must be 1, 3 or 5'
    if (m<1 .or. sbdnp<1) return
    allocate(ifconv(sbdnp,m))
    powers=(max_power-1)/2
    coeff=0
    do e=1,sbdnp
      do k=1,3
        do n=1,8
          coeff(:,k,e)=coeff(:,k,e)+legmat(:,n)*sxbd0(k,n,e)
        end do
      end do
    end do
    call line_quad_l4_refine_r64(m,tx,sbdnp,coeff,troot,ifconv)
    if (ssq_gl8(m,tx,sxbd0,sbdnp,nq,rho,tgl,transform_hi,ifconv,rfc,troot,weff1,powers,correction,w1)==0) return
    correction=0
    do i=1,m
      do e=1,sbdnp
        if (ifconv(e,i)/=1) then
          rfc(e,i)=3
          troot(e,i)=ieee_value(0._real64,ieee_quiet_nan)
          cycle
        end if
        rfc(e,i)=4
        do j=4,1,-1
          ! The root in the coordinates of the panel nearest to it.
          panels=real(nq(j)/8,real64)
          local=abs(real(troot(e,i),real64))+1
          local=panels*local-2*min(aint(local*panels/2),panels-1)-1
          if ((2*local/(rho+1/rho))**2+(2*panels*aimag(troot(e,i))/(rho-1/rho))**2>=1) rfc(e,i)=j-1
        end do
        if (rfc(e,i)<4) cycle
        do j=1,8
          r2(j)=sum((sxbd0(:,j,e)-tx(:,i))**2)
        end do
        call rsqrt_pow_remainder_moments_r64(1_int64,troot(e:e,i),tgl,transform_hi,wr,k3,k5,l1)
        w1(:,e,i)=l1(:,1)
        weff1(:,e,i)=wr(:,1)/sqrt(r2)
        if (powers>0) correction(1,e,i)=k3(1)
        if (powers>1) correction(2,e,i)=k5(1)
      end do
    end do
  end subroutine

  subroutine linepot4_build_ssq_weights_r64(m,tx,sbdnp,sxbd0,legmat,tol,nquad,tgl,wgl,transform_hi,transform_lo, &
      rfc,troot,w1,w3,w5,correction,nq)
    ! linepot16_build_ssq_weights_r64 for one panel per edge. sxbd0 holds the
    ! edges at their nquad = 8 Gauss nodes tgl and legmat the transform to
    ! Legendre coefficients. The weights are at these nodes and the roots
    ! troot, to tol, are of the polynomial through them: with the root of another
    ! curve |t-troot|/R is not smooth next to the edge.
    ! A root outside the Bernstein ellipse rho leaves the plain Gauss rule,
    ! rfc = 0, with w1 = w3 = w5 = wgl. A root inside takes the singularity
    ! swap, rfc = 4: w1 are the weights of 1/R, before the division by R as
    ! wgl, correction(k,e,i) the remainder K_(2k+1), and w3 and w5 are left
    ! alone; correction is zero elsewhere. A root that does not converge gives
    ! rfc = 3, a NaN troot and the Gauss rule.
    ! nq adds the uniform levels of
    ! linepot16_build_ssq_weights_r64: rfc = 0..3 is the coarsest one, nq/nq(1)
    ! equal panels of nq(1) nodes, whose Bernstein ellipses exclude the root,
    ! for errors of 1e-6 in 1/R; nq(l) = 0 skips level l-1. The test takes the root of
    ! the linear part of the edge, which needs no iteration, and
    ! rho = rho0 exp(p b) on p panels, b the size of the quadratic and
    ! cubic Legendre coefficients over the linear one: the two roots differ by
    ! about b. rho0 = exp(7.6/nq(1)), and exp((9+d)/nq(1)) with d = size(correction,1)
    ! powers more, for errors to 2e-6 in 1/R^3 and 5e-6 in 1/R^5. A pair inside the
    ! ellipses gets its root and the same test with that and rho0, because b
    ! puts far roots inside. A pair whose root
    ! does not converge gets the finest level. Only the
    ! pairs with rfc = 4 get a root and weights here. With nq they come first
    ! in troot, w1 and correction, one after the other: edge by edge, each
    ! edge's targets in order. solidangle16 and quatapprox16's order-4
    ! kernels take them so, and the former has the sums of the others.
    integer(int64), intent(in) :: m,sbdnp,nquad
    real(real64), intent(in) :: tx(3,m),sxbd0(3,nquad,sbdnp),legmat(nquad,nquad),tol
    real(real64), intent(in) :: tgl(nquad),wgl(nquad),transform_hi(nquad,nquad),transform_lo(nquad,nquad)
    integer(int64), intent(out) :: rfc(sbdnp,m)
    complex(real64), intent(out) :: troot(sbdnp,m)
    real(real64), intent(inout) :: w1(nquad,sbdnp,m),w3(nquad,sbdnp,m),w5(nquad,sbdnp,m)
    complex(real64), intent(inout), contiguous :: correction(:,:,:)
    integer(int64), intent(in), optional :: nq(4)
    real(real64), parameter :: rho=exp(2.25_real64), major=2/(rho+1/rho), minor=2/(rho-1/rho)
    integer(int64), parameter :: chunk=64
    real(real64) :: coeff(8,3,sbdnp),chunk_w1(nquad,chunk)
    complex(real64) :: roots(chunk),chunk_c(size(correction,1),chunk)
    integer(int64) :: ids(2,chunk),depth,swaps,used,e,i,j,k

    if (nquad/=8) error stop 'linepot4_build_ssq_weights_r64: nquad must be 8'
    if (m<1 .or. sbdnp<1) return
    depth=size(correction,1,int64)
    do e=1,sbdnp
      do k=1,3
        coeff(:,k,e)=matmul(legmat,sxbd0(k,:,e))
      end do
    end do
    if (present(nq)) then
      call uniform_levels(troot,w1,correction)
      return
    end if
    call line_quad_l4_refine_r64(m,tx,sbdnp,coeff,tol,troot,rfc)
    ! Most calls swap every pair, and then the weights go where they belong.
    swaps=0
    do i=1,m
      do e=1,sbdnp
        swaps=swaps+merge(1_int64,0_int64,rfc(e,i)==1.and. &
              (major*real(troot(e,i),real64))**2+(minor*aimag(troot(e,i)))**2<1)
      end do
    end do
    if (swaps==m*sbdnp) then
      rfc=4
      call swap_weights(swaps,troot,w1,correction)
      return
    end if
    do i=1,m
      do e=1,sbdnp
        if (rfc(e,i)/=1) then
          rfc(e,i)=3
          troot(e,i)=ieee_value(0._real64,ieee_quiet_nan)
        else if ((major*real(troot(e,i),real64))**2+(minor*aimag(troot(e,i)))**2<1) then
          rfc(e,i)=4
        else
          rfc(e,i)=0
        end if
      end do
    end do

    used=0
    do i=1,m
      do e=1,sbdnp
        if (rfc(e,i)/=4) then
          w1(:,e,i)=wgl
          w3(:,e,i)=wgl
          w5(:,e,i)=wgl
          correction(:,e,i)=0
          cycle
        end if
        used=used+1
        swaps=swaps-1
        ids(:,used)=[e,i]
        roots(used)=troot(e,i)
        if (used<chunk .and. swaps>0) cycle
        call swap_weights(used,roots,chunk_w1,chunk_c)
        do j=1,used
          w1(:,ids(1,j),ids(2,j))=chunk_w1(:,j)
          correction(:,ids(1,j),ids(2,j))=chunk_c(:,j)
        end do
        used=0
      end do
    end do
  contains
    ! The weights and remainders of n roots, one after the other in memory.
    subroutine swap_weights(n,z,w,c)
      integer(int64), intent(in) :: n
      complex(real64), intent(in) :: z(n)
      real(real64), intent(inout) :: w(nquad,n)
      complex(real64), intent(inout) :: c(depth,n)
      call rsqrt_pow_remainder_moments_r64(nquad,n,z,tgl,transform_hi,transform_lo,depth,w,c)
    end subroutine

    ! The levels of every pair, and the swap weights of those with rfc = 4.
    subroutine uniform_levels(roots4,weights4,correction4)
      complex(real64), intent(out) :: roots4(1,m*sbdnp)
      real(real64), intent(out) :: weights4(nquad,m*sbdnp)
      complex(real64), intent(out) :: correction4(depth,m*sbdnp)
      real(real64) :: xs(3,m,sbdnp),size2,bend,rho0,rho,panels,local,offset(3),b2,ellipse
      integer(int64) :: count(sbdnp),list(m,sbdnp),converged(1,m),l,level
      logical :: done

      rho0=exp(merge(7.6_real64,9._real64+depth,depth==0)/nq(1))
      done=all(nq==nq(1)*[1,2,3,4])
      if (done) done=levels_gl4(m,sbdnp,tx,coeff(:4,:,:),rho0,rfc,count,list,xs)==0
      do e=1,merge(0_int64,sbdnp,done)
        size2=sum(coeff(2,:,e)**2)
        bend=sqrt((sum(coeff(3,:,e)**2)+sum(coeff(4,:,e)**2))/size2)
        count(e)=0
        do i=1,m
          offset=tx(:,i)-coeff(1,:,e)
          rfc(e,i)=4
          do l=4,1,-1
            if (nq(l)==0) cycle
            panels=real(nq(l)/nq(1),real64)
            rho=rho0*exp(panels*bend)
            ! The root a+-ib, in the coordinates of the panel nearest to it.
            local=abs(dot_product(offset,coeff(2,:,e)))/size2
            b2=sum(offset**2)/size2-local**2
            local=panels*(local+1)-2*min(aint((local+1)*(panels/2)),panels-1)-1
            ellipse=(2/(rho+1/rho)*local)**2+(2*panels/(rho-1/rho))**2*b2
            if (ellipse>=1) rfc(e,i)=l-1
          end do
          if (rfc(e,i)<4) cycle
          count(e)=count(e)+1
          list(count(e),e)=i-1
          xs(:,count(e),e)=tx(:,i)
        end do
      end do
      used=0
      do e=1,sbdnp
        if (count(e)==0) cycle
        call line_quad_l4_refine_r64(count(e),xs(:,:,e),1_int64,coeff(:,:,e:e),tol,roots4(:,used+1:used+count(e)),converged)
        k=used
        do j=1,count(e)
          k=k+1
          roots4(1,k)=roots4(1,used+j)
          level=4
          if (converged(1,j)/=1) level=maxloc(nq,1)-1
          ! The root itself against the ellipses of rho0.
          do l=4,1,-1
            if (nq(l)==0 .or. converged(1,j)/=1) cycle
            panels=real(nq(l)/nq(1),real64)
            local=abs(real(roots4(1,k),real64))
            local=panels*(local+1)-2*min(aint((local+1)*(panels/2)),panels-1)-1
            if ((2/(rho0+1/rho0)*local)**2+(2*panels/(rho0-1/rho0)*aimag(roots4(1,k)))**2>=1) level=l-1
          end do
          if (level==4) cycle
          rfc(e,list(j,e)+1)=level
          k=k-1
        end do
        used=k
      end do
      if (used>0) call swap_weights(used,roots4,weights4,correction4)
    end subroutine
  end subroutine

  ! Step 5: the level rfc for each target and edge, and the root and weights where rfc is 4. The near targets of patch p, those of
  ! group 3 and 4, come one after another in rfc to correction, from local_start(p) on, in the order they have in tx.
  subroutine linepot_build_ssq_weights_r64(ikernel,ref,device,npatches,local_start,m,tx,group,nr,edge, &
      rfc,troot,weff1,weff3,weff5,correction,info,tswap,wswap)
    integer, intent(in) :: ikernel
    type(linepot_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    integer(int64), intent(in) :: local_start(npatches+1),m   ! targets local_start(p) to local_start(p+1)-1 of patch p
    real(real64), intent(in) :: tx(3,m)
    integer, intent(in) :: group(m)                          ! 3 near the patch, 4 on it, the others are done
    integer, intent(in) :: nr
    real(real64), intent(in) :: edge(3,nr,3,npatches)
    integer(int64), intent(inout) :: rfc(3,m)
    complex(real64), intent(inout) :: troot(3,m)
    real(real64), intent(inout) :: weff1(ref%ng,3,m),weff3(ref%ng,3,m),weff5(ref%ng,3,m)
    complex(real64), intent(inout) :: correction(ref%ncorr,3,m)
    integer, intent(inout) :: info
    ! Order 4 can send the swaps straight to steps 6 and 7: the pairs with rfc=4 alone, edge by edge, their remainders in
    ! correction in the same order. In that case troot and weff1 stay untouched.
    complex(real64), optional, intent(inout) :: tswap(3,m)
    real(real64), optional, intent(inout) :: wswap(8,3,m)
    integer(int64), parameter :: batch=256
    real(real64), allocatable :: w1(:,:,:),w3(:,:,:),w5(:,:,:)
    complex(real64), allocatable :: c(:,:,:)
    real(real64) :: txc(3,batch),x0(3),base(3,size(ref%tgl),3)
    integer(int64) :: ids(batch+1),i,j,k,l,nt,g,e,n
    integer :: p,depth,power

    if (device/=0) then                                      ! the GPU
      info=linepot8_gpu_build_ssq_weights_r64(ref%power(ikernel),ref%nv,npatches,m,local_start,tx,group,edge,rfc,ikernel, &
          ref%gpu,troot,weff1,weff3)
      return
    end if
    info=-1
    if (present(tswap).neqv.present(wswap)) return
    info=0
    g=size(ref%tgl); power=ref%power(ikernel); depth=(power-1)/2
    if (ref%nv/=10) allocate(w1(g,3,batch),w3(g,3,batch),w5(g,3,batch))
    if (ref%nv==36.or.(ref%nv==136.and.depth>0)) allocate(c(depth,3,batch))
    do p=1,npatches
      ! The edges' g nodes and the targets are taken from a point of the patch. The root of a close target feels rounding by its ratio
      ! to the distance, and in the coordinates of the mesh that is the rounding of the whole mesh.
      x0=edge(:,1,1,p)
      do e=1,3
        do n=1,g
          base(:,n,e)=edge(:,ref%swap+n,e,p)-x0
        end do
      end do
      j=local_start(p); k=j                                  ! k: where the next near target goes
      do
        nt=0
        do while (j<local_start(p+1).and.nt<batch)
          ids(nt+1)=j                                        ! it stays if it is near
          nt=nt+merge(1,0,group(j)>=3)
          j=j+1
        end do
        if (nt==0) exit
        do i=1,nt
          txc(:,i)=tx(:,ids(i))-x0
        end do
        select case (ref%nv)
        case (136)
          call linepot16_build_ssq_weights_r64(nt,txc,g,3_int64,ref%nq,base,ref%tgl,ref%legmat,ref%transform_hi,ref%transform_lo, &
              rfc(1,k),troot(1,k),w1,w3,w5,weff1(1,1,k),weff3(1,1,k),weff5(1,1,k),max_power=power,correction=c(:,:,:nt))
          ! A target on a node of the edge still has the finite weights w1.
          where (.not.weff1(:,:,k:k+nt-1)<=huge(1._real64).and.spread(rfc(:,k:k+nt-1),1,ref%ng)==4) &
              weff1(:,:,k:k+nt-1)=1.e60_real64*w1(:,:,:nt)
        case (36)
          call linepot8_build_ssq_weights_r64(nt,txc,g,3_int64,ref%nq,base,ref%tgl,ref%legmat,ref%transform_hi,ref%transform_lo, &
              rfc(1,k),troot(1,k),w1,weff1(1,1,k),max_power=power,correction=c(:,:,:nt))
        case default
          ! Order 4 returns the pairs with rfc=4 alone, edge by edge, each edge's targets in order.
          order4: block
            real(real64) :: w1(8,3*nt),w3(8,3*nt),w5(8,3*nt),x(8,3),r(8)
            complex(real64) :: z(3*nt),c(depth,3,nt)

            if (present(tswap)) then
              call linepot4_build_ssq_weights_r64(nt,txc,3_int64,base,ref%legmat,1.e-9_real64,g,ref%tgl,ref%wgl,ref%transform_hi, &
                  ref%transform_lo,rfc(1,k),tswap(1,k),wswap(1,1,k),w3,w5,c,ref%nq)
              correction(:depth,:,k:k+nt-1)=c
              k=k+nt
              cycle
            end if
            call linepot4_build_ssq_weights_r64(nt,txc,3_int64,base,ref%legmat,1.e-9_real64,g,ref%tgl,ref%wgl,ref%transform_hi, &
                ref%transform_lo,rfc(1,k),z,w1,w3,w5,c,ref%nq)
            l=0
            do e=1,3
              do n=1,8
                x(n,:)=base(:,n,e)
              end do
              do i=k,k+nt-1
                troot(e,i)=0
                if (rfc(e,i)/=4) cycle
                l=l+1
                troot(e,i)=z(l)
                r=sqrt((x(:,1)-txc(1,i-k+1))**2+(x(:,2)-txc(2,i-k+1))**2+(x(:,3)-txc(3,i-k+1))**2)
                weff1(:,e,i)=w1(:,l)/(r+1.e-60_real64)
                do n=1,depth
                  correction(n,e,i)=c(n,mod(l-1,3_int64)+1,(l-1)/3+1)
                end do
              end do
            end do
          end block order4
        end select
        if (depth>0.and.ref%nv/=10) correction(:depth,:,k:k+nt-1)=c(:,:,:nt)
        k=k+nt
      end do
    end do
  end subroutine

  ! Step 5: the weights where rfc is 0 to 3, on that level's nodes.
  subroutine linepot_line3weights_uniform_refinement_r64(ikernel,ref,device,npatches,local_start,m,tx,group,nr,edge,rfc, &
      weff1,weff3,weff5,info)
    integer, intent(in) :: ikernel
    type(linepot_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    integer(int64), intent(in) :: local_start(npatches+1),m   ! targets local_start(p) to local_start(p+1)-1 of patch p
    real(real64), intent(in) :: tx(3,m)
    integer, intent(in) :: group(m)                          ! 3 near the patch, 4 on it, the others are done
    integer, intent(in) :: nr
    real(real64), intent(in) :: edge(3,nr,3,npatches)
    integer(int64), intent(in) :: rfc(3,m)
    real(real64), intent(inout) :: weff1(ref%ng,3,m),weff3(ref%ng,3,m),weff5(ref%ng,3,m)
    integer, intent(out) :: info
    integer(int64), parameter :: batch=256
    real(real64), allocatable :: w1(:,:,:),w3(:,:,:),w5(:,:,:)
    real(real64) :: txc(3,batch+1)
    integer(int64) :: j,k,nt,g
    integer :: p,power

    if (device/=0) then                                      ! the GPU
      info=linepot8_gpu_line3weights_uniform_refinement_r64(ref%nv,m,local_start,tx,group,edge,rfc,weff1,weff3,ikernel,ref%gpu)
      return
    end if
    info=0
    if (ref%nv==10) return                                   ! order 4 uses the moments from step 6
    g=ref%ng; power=ref%power(ikernel)
    if (ref%nv==136) allocate(w1(g,3,batch),w3(g,3,batch),w5(g,3,batch))
    do p=1,npatches
      j=local_start(p); k=j
      do
        nt=0
        do while (j<local_start(p+1).and.nt<batch)
          txc(:,nt+1)=tx(:,j)                                ! it stays if it is near
          nt=nt+merge(1,0,group(j)>=3)
          j=j+1
        end do
        if (nt==0) exit
        select case (ref%nv)
        case (136)
          call linepot16_line3weights_uniform_refinement_r64(nt,txc,g,3_int64,rfc(1,k),ref%nq,edge(:,:ref%nroot,:,p), &
              edge(1,1,1,p), &
              ref%wparam,ref%refine,w1,w3,w5,weff1(1,1,k),weff3(1,1,k),weff5(1,1,k),max_power=power)
        case (36)
          call linepot8_line3weights_uniform_refinement_r64(nt,txc,g,3_int64,rfc(1,k),ref%nq,edge(1,1,1,p), &
              ref%wparam,ref%refine,weff1(1,1,k),weff3(1,1,k),weff5(1,1,k),max_power=power)
        end select
        k=k+nt
      end do
    end do
  end subroutine
end module
