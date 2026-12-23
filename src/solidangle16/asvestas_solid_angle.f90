#if defined(SOLIDANGLE16_APPLE_NEON) || defined(SOLIDANGLE16_LINUX_X86)
#define SOLIDANGLE16_SIMD
#endif
module solidangle16_mod
  ! Solid angle of a curved triangle from its edges, by the Asvestas line
  ! integral in the gauge of a unit vector qhat. The level choice rfc and the
  ! distance roots troot come from linepot16's linepot16_build_ssq_weights_r64
  ! (max_power=0 gives only those); the moment-to-node transform from
  ! ssqmoments16's rsqrt_pow_integrals_prepare_gl_transform_r64.
  use iso_fortran_env, only: real64, int64
  use line_ssq_moments, only: dual_rsqrt_pow_integrals_r64, rsqrt_pow_integrals_apply_gl_transform_r64, &
       rsqrt_pow_integrals_apply_gl_transform_one_r64, dual_rsqrt_pow_integrals_two_r64
#ifdef SOLIDANGLE16_LINUX_X86
  use line_ssq_moments, only: dual_rsqrt_pow_weights_four_r64
#endif
#ifdef SOLIDANGLE16_SIMD
  use, intrinsic :: iso_c_binding, only: c_int,c_int64_t,c_double,c_double_complex
#endif
  implicit none
  private
  public :: solidangle16_evaluate_solid_angle_integral_fast_r64

#ifdef SOLIDANGLE16_SIMD
  interface
    integer(c_int) function project_targets(m,n,tx,sx,stride,route,seed,e1,e2,leg,first,second,roots) &
#ifdef SOLIDANGLE16_APPLE_NEON
         bind(C,name='solidangle16_project_neon')
#else
         bind(C,name='solidangle16_project_avx2')
#endif
      import c_int,c_int64_t,c_double,c_double_complex
      integer(c_int64_t),value :: m,n,stride
      real(c_double),intent(in) :: tx(*),sx(*),e1(*),e2(*),leg(*),first(*),second(*)
      integer(c_int64_t),intent(in) :: route(*)
      complex(c_double_complex),intent(in) :: seed(*)
      complex(c_double_complex),intent(out) :: roots(*)
    end function
    integer(c_int) function try_asvestas_targets(m,n,tx,sx,wc,qhat,rfc,stride,level,ias) &
#ifdef SOLIDANGLE16_APPLE_NEON
         bind(C,name='solidangle16_try_asvestas_neon')
#else
         bind(C,name='solidangle16_try_asvestas_avx2')
#endif
      import c_int,c_int64_t,c_double
      integer(c_int64_t), value :: m,n,stride,level
      real(c_double), intent(in) :: tx(*),sx(*),wc(*),qhat(*)
      integer(c_int64_t), intent(in) :: rfc(*)
      real(c_double), intent(inout) :: ias(*)
    end function
  end interface
#endif

contains

  ! RRQ's evaluate_solid_angle_integral_fast_r64. Adds to ias(i) the edge
  ! integrals of target i: rfc 0-3 sum the gauge integrand on the nodes of
  ! level L1-L4 (sxbd, sxbd_deriv and wparam concatenated in level order, as
  ! in linepot16); rfc 4 uses the dual-root moments of troot and the root of
  ! the edge projected along qhat; other rfc values are skipped. sxbd_end
  ! holds the edge end points. Optional ssq_w1 holds linepot16's w1 (before
  ! division by physical distance) for these same roots and nodes. Only
  ! rfc=4 entries are read. Omit it for a roots-only call.
  subroutine solidangle16_evaluate_solid_angle_integral_fast_r64(m, tx, nquad, sbdnp, nq, sxbd, sxbd_deriv, &
      wparam, sxbd_end, qhat, tgl, wgl, legmat, transform_hi, transform_lo, rfc, troot, ias, ssq_w1)
    integer(int64), intent(in) :: m, nquad, sbdnp, nq(4), rfc(sbdnp,m)
    real(real64), intent(in) :: tx(3,m), sxbd(3,sum(nq),sbdnp), sxbd_deriv(3,sum(nq),sbdnp), wparam(sum(nq))
    real(real64), intent(in) :: sxbd_end(3,2,sbdnp), qhat(3), tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    complex(real64), intent(in) :: troot(sbdnp,m)
    real(real64), intent(inout) :: ias(m)
    real(real64), intent(in), optional :: ssq_w1(nquad,sbdnp,m)
    real(real64), parameter :: pi = acos(-1.0_real64)
    integer(int64), parameter :: lanes = 8
    real(real64) :: e1(3), e2(3), wc(3,sum(nq)), d(3,nquad), ch(nquad,3), legendre_first(nquad), legendre_second(nquad)
    real(real64) :: a(nquad), r(nquad), d1(nquad), d2(nquad), hh(nquad), i32(nquad), i14(nquad), weights(nquad,2)
    real(real64) :: f1(nquad), f12(nquad), w1(nquad), w12(nquad), de(3,2), r0, phase_est, ang, phase
    real(real64) :: projected_re, projected_im, tq(lanes,3), acc(lanes), dx, dy, dz
    complex(real64) :: projected(nquad), projected_deriv(nquad), cw(nquad), dcw(nquad), root, ends(2), endpoint_product
    complex(real64) :: value, slope, step, prev, cur, next
    integer(int64) :: offset(0:4), e, j, k, direction, status, level, count, i, targets(lanes)
    integer(int64) :: pending
#ifdef SOLIDANGLE16_LINUX_X86
    real(real64) :: batch(nquad,4)
    complex(real64) :: distance(4), projection(4)
#endif
    integer :: iter
#ifdef SOLIDANGLE16_SIMD
    logical :: vector
    complex(real64) :: roots(m)
#endif

    direction = minloc(abs(qhat),dim=1,kind=int64)
    e1 = 0
    e1(direction) = 1
    e1 = e1-qhat(direction)*qhat
    e1 = e1/norm2(e1)
    e2 = [qhat(2)*e1(3)-qhat(3)*e1(2),qhat(3)*e1(1)-qhat(1)*e1(3),qhat(1)*e1(2)-qhat(2)*e1(1)]
    offset = [0_int64,nq(1),sum(nq(:2)),sum(nq(:3)),sum(nq)]
    ! P_k = legendre_first(k) t P_{k-1} - legendre_second(k) P_{k-2}.
    do k = 1, nquad
      legendre_first(k) = real(2*k-1,real64)/real(k,real64)
      legendre_second(k) = real(k-1,real64)/real(k,real64)
    end do

    do e = 1, sbdnp
      do k = 1, sum(nq)
        wc(:,k) = wparam(k)*[qhat(2)*sxbd_deriv(3,k,e)-qhat(3)*sxbd_deriv(2,k,e), &
            qhat(3)*sxbd_deriv(1,k,e)-qhat(1)*sxbd_deriv(3,k,e),qhat(1)*sxbd_deriv(2,k,e)-qhat(2)*sxbd_deriv(1,k,e)]
      end do
      projected_deriv = cmplx(matmul(e1,sxbd_deriv(:,:nquad,e)),matmul(e2,sxbd_deriv(:,:nquad,e)),kind=real64)

      ! rfc 0-3: group targets by level. The Fortran path uses eight (last group
      ! padded with its first target), so the node loop runs across targets.
      ! Each target still sums its nodes in order, and each dot product starts
      ! from zero as dot_product does, so ias is bit for bit the one-target loop's.
      do level = 0, 3
#ifdef SOLIDANGLE16_SIMD
        if(m>0.and.nq(level+1)>0)then
          if(try_asvestas_targets(m,nq(level+1),tx,sxbd(1,offset(level)+1,e),wc(1,offset(level)+1), &
               qhat,rfc(e,1),sbdnp,level,ias)/=0)cycle
        endif
#endif
        j = 0
        do
          count = 0
          do while (count < lanes .and. j < m)
            j = j+1
            if (rfc(e,j) /= level) cycle
            count = count+1
            targets(count) = j
          end do
          if (count == 0) exit
          targets(count+1:) = targets(1)
          do i = 1, lanes
            tq(i,:) = tx(:,targets(i))
            acc(i) = ias(targets(i))
          end do
          do k = offset(level)+1, offset(level+1)
            do i = 1, lanes
              dx = sxbd(1,k,e)-tq(i,1)
              dy = sxbd(2,k,e)-tq(i,2)
              dz = sxbd(3,k,e)-tq(i,3)
              r0 = sqrt(0+dx*dx+dy*dy+dz*dz)
              acc(i) = acc(i)+(0+dx*wc(1,k)+dy*wc(2,k)+dz*wc(3,k)) &
                  /(r0*(r0-(0+qhat(1)*dx+qhat(2)*dy+qhat(3)*dz)))
            end do
          end do
          ias(targets(:count)) = acc(:count)
        end do
      end do

#ifdef SOLIDANGLE16_SIMD
      vector=.false.
      if(m>0.and.(nquad==16.or.nquad==24))then
        vector=project_targets(m,nquad,tx,sxbd(1,1,e),sbdnp,rfc(e,1),troot(e,1),e1,e2,legmat, &
             legendre_first,legendre_second,roots)/=0
      end if
#endif
      pending = 0
      do j = 1, m
        select case (rfc(e,j))
        case (4)
          ! The loops keep the operation order of the array expressions they
          ! replace (left-to-right sums from zero, no contraction).
          do k = 1, nquad
            d(:,k) = sxbd(:,k,e)-tx(:,j)
          end do
#ifdef SOLIDANGLE16_SIMD
          if(vector)then
            root=roots(j)
          else
#endif
            call legendre_coefficients(nquad,legmat,d,ch)
            do k = 1, nquad
              cw(k) = cmplx(ch(k,1)*e1(1)+ch(k,2)*e1(2)+ch(k,3)*e1(3), &
                  ch(k,1)*e2(1)+ch(k,2)*e2(2)+ch(k,3)*e2(3),kind=real64)
            end do
            ! The projected root. The edge seen along qhat from the target is
            ! the complex polynomial gamma(t) = sum cw(k) P_{k-1}(t), with one
            ! root near the distance root, above or below the real axis, where
            ! |gamma|^2 has that root and its conjugate. Newton on gamma from
            ! troot finds it with its sign. dcw holds the coefficients of
            ! gamma', (2k+1)(a_{k+1} + a_{k+3} + ...) for P_k, so one Legendre
            ! recurrence gives both. Newton converges quadratically, so a step
            ! below 1e-8 Im(root) leaves nothing above rounding, as in linepot16.
            ! A target on the continuation of the edge has a real root beyond
            ! its end, where Im(root) is rounding; there the step falls below
            ! 1e-15, rootfinder16's tolerance.
            ! cw comes from the target-relative nodes: the edge's own
            ! coefficients with the target taken off the constant round at the
            ! edge's size, and that root error, over Im(root), reaches ias.
            dcw(nquad) = 0
            do k = nquad-1, 1, -1
              dcw(k) = cw(k+1)
              if (k < nquad-1) dcw(k) = dcw(k)+dcw(k+2)
            end do
            do k = 1, nquad
              dcw(k) = (2*k-1)*dcw(k)
            end do
            root = troot(e,j)
            status = 1
            do iter = 1, 20
              prev = 1
              cur = root
              value = cw(1)+cw(2)*root
              slope = dcw(1)+dcw(2)*root
              do k = 2, nquad-1
                next = legendre_first(k)*root*cur-legendre_second(k)*prev
                value = value+cw(k+1)*next
                slope = slope+dcw(k+1)*next
                prev = cur
                cur = next
              end do
              step = value/slope
              root = root-step
              if (abs(step) <= max(1e-8_real64*abs(aimag(root)),1e-15_real64)) then
                status = 0
                exit
              end if
            end do
            if (status /= 0) error stop 'solidangle16: projected root'
#ifdef SOLIDANGLE16_SIMD
          end if
#endif
          d1 = abs(tgl-troot(e,j))
          if (present(ssq_w1)) then
            ! I12 needs the unrounded I1 recurrence, but only I12 needs
            ! transforming. The second column can serve the next rfc=4 target.
            w1 = ssq_w1(:,e,j)
#ifdef SOLIDANGLE16_LINUX_X86
            ! Keep one block of four I12 columns live, in the original target order.
            if (pending == 0 .and. vector) then
              count = 0
              do i = j,m
                if (rfc(e,i) /= 4) cycle
                count = count+1
                distance(count) = troot(e,i)
                projection(count) = roots(i)
                if (count == 4) exit
              end do
              if (count == 4) then
                call dual_rsqrt_pow_weights_four_r64(distance,projection,nquad, &
                     transform_hi,transform_lo,batch,status)
                if (status /= 0) error stop 'solidangle16: dual-root moments'
                pending = 4
              end if
            end if
            if (pending > 0) then
              weights(:,1) = batch(:,5-pending)
              pending = pending-1
#else
            if (j == pending) then
              weights(:,1) = weights(:,2)
              pending = 0
#endif
            else
#ifdef SOLIDANGLE16_APPLE_NEON
              if (vector) then
                do i = j+1, m
                  if (rfc(e,i) /= 4) cycle
                  pending = i
                  call dual_rsqrt_pow_integrals_two_r64([troot(e,j),troot(e,i)],[root,roots(i)],nquad,weights,status)
                  if (status /= 0) error stop 'solidangle16: dual-root moments'
                  call rsqrt_pow_integrals_apply_gl_transform_r64(nquad,transform_hi,transform_lo,weights)
                  exit
                end do
              end if
#endif
              if (pending == 0) then
                call dual_rsqrt_pow_integrals_r64(troot(e,j),root,nquad,weights(:,1),i32,i14,status,.false.)
                if (status /= 0) error stop 'solidangle16: dual-root moments'
                call rsqrt_pow_integrals_apply_gl_transform_one_r64(nquad,transform_hi,transform_lo,weights(:,1))
              end if
            end if
          else
            call dual_rsqrt_pow_integrals_r64(troot(e,j),root,nquad,weights(:,1),i32,i14,status,.false., &
                i1=weights(:,2))
            if (status /= 0) error stop 'solidangle16: dual-root moments'
            call rsqrt_pow_integrals_apply_gl_transform_r64(nquad,transform_hi,transform_lo,weights)
            w1 = weights(:,2)*d1
          end if
          d2 = abs(tgl-root)
          w12 = weights(:,1)*d1*d2**2

          do k = 1, nquad
            projected_re = e1(1)*d(1,k)+e1(2)*d(2,k)+e1(3)*d(3,k)
            projected_im = e2(1)*d(1,k)+e2(2)*d(2,k)+e2(3)*d(3,k)
            projected(k) = cmplx(projected_re,projected_im,kind=real64)
            a(k) = qhat(1)*d(1,k)+qhat(2)*d(2,k)+qhat(3)*d(3,k)
            r(k) = sqrt(d(1,k)*d(1,k)+d(2,k)*d(2,k)+d(3,k)*d(3,k))
          end do
          hh = aimag(projected_deriv/projected-1/(tgl-root))
          phase_est = atan2(-aimag(root),-1-real(root,real64))-atan2(-aimag(root),1-real(root,real64)) &
              -dot_product(wgl,hh)
          do k = 1, 2
            de(:,k) = sxbd_end(:,k,e)-tx(:,j)
            ends(k) = cmplx(e1(1)*de(1,k)+e1(2)*de(2,k)+e1(3)*de(3,k), &
                e2(1)*de(1,k)+e2(2)*de(2,k)+e2(3)*de(3,k),kind=real64)
          end do
          endpoint_product = ends(2)*conjg(ends(1))
          ang = atan2(aimag(endpoint_product),real(endpoint_product,real64))
          phase = -ang-2*pi*anint((-phase_est-ang)/(2*pi))
          f1 = a*hh/r
          f12 = a/(r*d2**2)
          ias(j) = ias(j)+(phase-dot_product(w1,f1)-aimag(root)*dot_product(w12,f12))
        end select
      end do
    end do
  end subroutine

  ! ch = matmul(legmat,transpose(d)). Each entry sums k=1..n in order from
  ! zero, as the intrinsic does; 4x3 register blocks keep the sums independent.
  subroutine legendre_coefficients(n,legmat,d,ch)
    integer(int64), intent(in) :: n
    real(real64), intent(in) :: legmat(n,n), d(3,n)
    real(real64), intent(out) :: ch(n,3)
    real(real64) :: s11,s21,s31,s41,s12,s22,s32,s42,s13,s23,s33,s43,l1,l2,l3,l4,dx,dy,dz
    integer(int64) :: i,k
    integer :: c
    do i=1,n-3,4
      s11=0; s21=0; s31=0; s41=0
      s12=0; s22=0; s32=0; s42=0
      s13=0; s23=0; s33=0; s43=0
      do k=1,n
        l1=legmat(i,k); l2=legmat(i+1,k); l3=legmat(i+2,k); l4=legmat(i+3,k)
        dx=d(1,k); dy=d(2,k); dz=d(3,k)
        s11=s11+l1*dx; s21=s21+l2*dx; s31=s31+l3*dx; s41=s41+l4*dx
        s12=s12+l1*dy; s22=s22+l2*dy; s32=s32+l3*dy; s42=s42+l4*dy
        s13=s13+l1*dz; s23=s23+l2*dz; s33=s33+l3*dz; s43=s43+l4*dz
      end do
      ch(i,1)=s11; ch(i+1,1)=s21; ch(i+2,1)=s31; ch(i+3,1)=s41
      ch(i,2)=s12; ch(i+1,2)=s22; ch(i+2,2)=s32; ch(i+3,2)=s42
      ch(i,3)=s13; ch(i+1,3)=s23; ch(i+2,3)=s33; ch(i+3,3)=s43
    end do
    do i=n-mod(n,4_int64)+1,n
      do c=1,3
        s11=0
        do k=1,n
          s11=s11+legmat(i,k)*d(c,k)
        end do
        ch(i,c)=s11
      end do
    end do
  end subroutine
end module solidangle16_mod
