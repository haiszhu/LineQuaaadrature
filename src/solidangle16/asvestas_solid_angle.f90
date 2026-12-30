! The solid angle of a curved triangle at a target x, from the triangle's three edges alone. With the unit gauge vector
! q = qhat and r = y-x, an edge y(t), t in [-1,1], adds the Asvestas line integral
!
!     int r.(q x y') / (|r| (|r| - q.r)) dt = - int Im(gamma'/gamma) (1 + a/|r|) dt ,   a = q.r .
!
! gamma(t) = e1.r + i e2.r is the edge as seen from x along q, with e1, e2, q a right-handed frame. The steps, for every
! order:
!   1. Far edges    rfc = 0 to 3 is the level that linepot16 found fine enough: the Gauss sum on that level's nodes.
!   2. Root         rfc = 4 is an edge too close for that. |r|^2 has the complex root z near the edge (rootfinder16), and
!                   gamma its own root w next to it: Newton's method from z.
!   3. Weights      1/|t-z| and the pole of 1/gamma are taken out of the integrand and integrated in closed form, by
!                   linepot16's weights ssq_w1 and ssqmoments16's moments with z and w. The rest is smooth.
!   4. Sum          The change of arg gamma between the ends of the edge's polynomial, the way from there to the
!                   vertices with its own 1+a/|r|, and the sums of step 3.
! All orders have moments of 1/(|t-z| |t-w|^2). An order's own arguments pick its version of
! solidangle_evaluate_solid_angle_integral_fast_r64.
!
! The tuned kernels are tried first; the code here is what they compute, and runs where they decline.
module solidangle
  use iso_fortran_env, only: real64, int64
  use iso_c_binding, only: c_ptr, c_null_ptr
  use line_ssq_moments, only: dual_rsqrt_pow_integrals_r64, dual_rsqrt_pow_weights_r64, &
       rsqrt_pow_integrals_apply_gl_transform_r64
  use solidangle16_kernels_mod, only: asvestas_targets, project_targets, root_sums
  use solidangle8_kernels_mod, only: swap_gl8_kernel, uniform_gl8_kernel, &
       solidangle8_gpu_evaluate_solid_angle_integral_fast_r64
  use solidangle4_kernels_mod, only: swap_gl4
  implicit none
  private
  public :: solidangle_evaluate_solid_angle_integral_fast_r64
  public :: solidangle4_evaluate_solid_angle_integral_fast_r64  ! for a caller whose arrays the shared name cannot match

  ! The tables for one order are set by rrq_reference_r64. The nr samples of an edge have the nodes tgl at
  ! swap+1, and at orders 16 and 8 are those of the four levels. Order 4 has these in uniform instead.
  type, public :: solidangle_tables
    integer :: nv=0,nr=0,ng=0,swap=0                         ! nodes of a patch, samples and weights of an edge
    integer(int64) :: nq(4)=0
    real(real64), pointer, contiguous :: tgl(:)=>null(),wgl(:)=>null(),legmat(:,:)=>null()
    real(real64), pointer, contiguous :: transform_hi(:,:)=>null(),transform_lo(:,:)=>null()
    real(real64), pointer, contiguous :: wparam(:)=>null(),uniform(:,:,:)=>null()
    type(c_ptr) :: gpu=c_null_ptr                            ! the GPU's tables
  end type

  ! The generic interface handles step 6 for every order.
  interface solidangle_evaluate_solid_angle_integral_fast_r64
    module procedure solidangle_evaluate_solid_angle_integral_fast_r64
    module procedure solidangle16_evaluate_solid_angle_integral_fast_r64, solidangle8_evaluate_solid_angle_integral_fast_r64, &
         solidangle4_evaluate_solid_angle_integral_fast_r64
  end interface

contains

  ! RRQ's evaluate_solid_angle_integral_fast_r64. The level choice rfc and the
  ! distance roots troot come from linepot16's linepot_build_ssq_weights_r64
  ! (max_power=0 gives only those); the moment-to-node transform from
  ! ssqmoments16's rsqrt_pow_integrals_prepare_gl_transform_r64. Adds to ias(i) the edge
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
    real(real64) :: a(nquad), r(nquad), hh(nquad), i32(nquad), i14(nquad), weights(nquad,2)
    real(real64) :: sums(2), w1(nquad), de(3,2), r0, phase_est, ang, phase, lift, beta(nquad), last(nquad,2)
    real(real64) :: projected_re, projected_im, tq(lanes,3), acc(lanes), dx, dy, dz
    complex(real64) :: projected(nquad), projected_deriv(nquad), cw(nquad), dcw(nquad), root, ends(2), endpoint_product
    complex(real64) :: value, slope, step, prev, cur, next
    integer(int64) :: offset(0:4), e, j, k, direction, status, level, count, i, targets(lanes)
    integer(int64) :: grouped, used
    real(real64) :: batch(nquad,4)
    complex(real64) :: distance(4), projection(4), roots(m)
    integer :: iter, near
    logical :: projected_all

    if (m < 1) return
    direction = minloc(abs(qhat),dim=1,kind=int64)
    e1 = 0
    e1(direction) = 1
    e1 = e1-qhat(direction)*qhat
    e1 = e1/norm2(e1)
    e2 = [qhat(2)*e1(3)-qhat(3)*e1(2),qhat(3)*e1(1)-qhat(1)*e1(3),qhat(1)*e1(2)-qhat(2)*e1(1)]
    offset = [0_int64,nq(1),sum(nq(:2)),sum(nq(:3)),sum(nq)]
    beta = [(1/product(tgl(k)-tgl,mask=tgl/=tgl(k)),k=1,nquad)]
    last = reshape([(beta/(k-tgl)*product(k-tgl),k=-1,1,2)],[nquad,2_int64])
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

      ! rfc 0-3: group targets by level. Here eight at a time (last group
      ! padded with its first target), so the node loop runs across targets.
      ! Each target still sums its nodes in order, and each dot product starts
      ! from zero as dot_product does, so ias is bit for bit the one-target loop's.
      do level = 0, 3
        if (nq(level+1) < 1) cycle
        if (asvestas_targets(m,nq(level+1),tx,sxbd(1,offset(level)+1,e),wc(1,offset(level)+1), &
             qhat,rfc(e,1),sbdnp,level,ias) == 0) cycle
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

      projected_all = project_targets(m,nquad,tx,sxbd(1,1,e),sbdnp,rfc(e,1),troot(e,1),e1,e2,legmat, &
           legendre_first,legendre_second,roots) == 0
      ! Right above a straight edge both sides give the same angle, and the moments need one.
      if (projected_all) then
        where (rfc(e,:) == 4 .and. aimag(roots) == 0) roots = cmplx(real(roots,real64),1e-15_real64,kind=real64)
      end if
      grouped = 0
      used = 0
      do j = 1, m
        select case (rfc(e,j))
        case (4)
          ! The loops keep the operation order of the array expressions they
          ! replace (left-to-right sums from zero, no contraction).
          do k = 1, nquad
            d(:,k) = sxbd(:,k,e)-tx(:,j)
          end do
          if (projected_all) then
            root = roots(j)
          else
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
            if (aimag(root) == 0) root = cmplx(real(root,real64),1e-15_real64,kind=real64)
            roots(j) = root
          end if
          if (present(ssq_w1)) then
            w1 = ssq_w1(:,e,j)
            ! The weights of I12, for this and the next rfc=4 targets whose
            ! projected roots are known, up to four at once.
            if (used == grouped) then
              grouped = 0
              do i = j, m
                if (rfc(e,i) /= 4) cycle
                grouped = grouped+1
                distance(grouped) = troot(e,i)
                projection(grouped) = roots(i)
                if (grouped == 4 .or. .not. projected_all) exit
              end do
              call dual_rsqrt_pow_weights_r64(grouped,distance,projection,nquad,transform_hi,transform_lo,batch,status)
              if (status /= 0) error stop 'solidangle16: dual-root moments'
              used = 0
            end if
            used = used+1
            weights(:,1) = batch(:,used)
          else
            call dual_rsqrt_pow_integrals_r64(troot(e,j),root,nquad,weights(:,1),i32,i14,status,.false., &
                i1=weights(:,2))
            if (status /= 0) error stop 'solidangle16: dual-root moments'
            call rsqrt_pow_integrals_apply_gl_transform_r64(nquad,transform_hi,transform_lo,weights)
            w1 = weights(:,2)*abs(tgl-troot(e,j))
          end if
          do k = 1, nquad
            projected_re = e1(1)*d(1,k)+e1(2)*d(2,k)+e1(3)*d(3,k)
            projected_im = e2(1)*d(1,k)+e2(2)*d(2,k)+e2(3)*d(3,k)
            projected(k) = cmplx(projected_re,projected_im,kind=real64)
          end do
          do k = 1, 2
            de(:,k) = sxbd_end(:,k,e)-tx(:,j)
            ends(k) = cmplx(e1(1)*de(1,k)+e1(2)*de(2,k)+e1(3)*de(3,k), &
                e2(1)*de(1,k)+e2(2)*de(2,k)+e2(3)*de(3,k),kind=real64)
          end do
          call polynomial_ends(nquad,beta,last,tgl,projected,projected_deriv,root,qhat,de,ends,lift,hh,near)
          status = near
          if (near == 0) status = root_sums(nquad,tx(1,j),sxbd(1,1,e),e1,e2,qhat,projected_deriv,beta,tgl,wgl,w1,weights, &
              troot(e,j),root,sums)
          if (status /= 0) then
            do k = 1, nquad
              a(k) = qhat(1)*d(1,k)+qhat(2)*d(2,k)+qhat(3)*d(3,k)
              r(k) = max(sqrt(d(1,k)*d(1,k)+d(2,k)*d(2,k)+d(3,k)*d(3,k)),tiny(1._real64)) ! the target may be the node
            end do
            ! int Im(gamma'/gamma) (a/r) dt. With gamma = (t-w) Q, hh = Im(Q'/Q), P = a h and the smooth h = |t-z|/r this is
            !   sum w1 (a/r) hh + Im(sum lambda (P(t)-P(w))/(t-w) + P(w) J),
            ! lambda = w1/|t-z| the weights of 1/|t-z| and J = int dt/((t-w)|t-z|). J grows like the inverse of the distance, so
            ! a(w) comes from the edge's own polynomial, and only h is interpolated, both with the barycentric weights beta. They
            ! are taken from their values at k, the node closest to w: da and dh are small next to it, and nothing cancels there.
            pole: block
              real(real64) :: x(nquad),s(nquad),h(nquad),lambda(nquad)
              complex(real64) :: g(nquad),quotient(nquad),da,dh,p
              x = tgl-real(root,real64)
              s = 1/(x**2+aimag(root)**2)
              g = cmplx(x*s,aimag(root)*s,real64)              ! 1/(t-w)
              h = sqrt((tgl-real(troot(e,j),real64))**2+aimag(troot(e,j))**2)
              lambda = w1/h
              h = h/r
              k = maxloc(s,1)
              p = sum(beta*g)
              da = sum(beta*(a-a(k))*g)/p
              dh = sum(beta*(h-h(k))*g)/p
              p = (a(k)+da)*(h(k)+dh)
              quotient = (a*h-p)*g
              quotient(k) = -(a(k)*dh+(h(k)+dh)*da)*g(k)
              sums = [dot_product(wgl,hh),sum(w1*(a/r)*hh)+aimag(sum(lambda*quotient)+p*sum(weights(:,1)*(tgl-conjg(root))))]
            end block pole
          end if
          phase_est = atan2(-aimag(root),-1-real(root,real64))-atan2(-aimag(root),1-real(root,real64)) &
              -sums(1)
          endpoint_product = ends(2)*conjg(ends(1))
          ang = atan2(aimag(endpoint_product),real(endpoint_product,real64))
          phase = -ang-2*pi*anint((-phase_est-ang)/(2*pi))
          ias(j) = ias(j)+(phase-sums(2))-lift
        end select
      end do
    end do
  end subroutine

  ! What the swap needs of gamma = (t-w) Q(t), the edge at its n nodes seen along qhat from the target, with the root w. dgamma is
  ! gamma', d are the vertices less the target, and ends come in as these two seen along qhat.
  ! hh = Im(Q'/Q) at the nodes. Next to a node, number near, gamma and t-w are rounding. There Q comes from the other nodes, which
  ! hold it as its degree is below n-1. beta are the barycentric weights, last the nodal polynomials at t = -1 and 1.
  ! ends come back as those of the polynomial, (t-w) Q(t) at t = -1 and 1. It misses the vertices a little, and near a vertex the
  ! angle feels it. Right above one, where all of them are rounding, the angle of its end still cancels that of t-w. lift is the
  ! way from there to the vertices, with its own 1+a/r, so that the edges of a patch close.
  subroutine polynomial_ends(n,beta,last,tgl,gamma,dgamma,w,qhat,d,ends,lift,hh,near)
    integer(int64), intent(in) :: n
    real(real64), intent(in) :: beta(n),last(n,2),tgl(n),qhat(3),d(3,2)
    complex(real64), intent(in) :: gamma(n),dgamma(n),w
    complex(real64), intent(inout) :: ends(2)
    real(real64), intent(inout) :: lift,hh(n)
    integer, intent(inout) :: near
    complex(real64) :: q(n),vertex,turn
    real(real64) :: t(n),s(n),a,r
    integer :: k,side
    ! 1/(tgl-w) = (t+i Im(w)) s, and the quotients in real numbers, two at a time.
    t = tgl-real(w,real64)
    s = 1/(t**2+aimag(w)**2)
    q = cmplx((t*real(gamma,real64)-aimag(w)*aimag(gamma))*s,(t*aimag(gamma)+aimag(w)*real(gamma,real64))*s,real64)
    hh = (aimag(dgamma)*real(gamma,real64)-real(dgamma,real64)*aimag(gamma))/(real(gamma,real64)**2+aimag(gamma)**2)-aimag(w)*s
    near = maxloc(s,1)
    if (s(near) < 1e4_real64) near = 0
    if (near > 0) then
      q(near) = -sum(beta*q,mask=tgl/=tgl(near))/beta(near)
      hh(near) = aimag(sum(beta*(q-q(near))/(tgl(near)-tgl),mask=tgl/=tgl(near))/(beta(near)*q(near)))
    end if
    lift = 0
    do k = 1, 2
      side = 2*k-3
      vertex = ends(k)
      if (vertex == 0) vertex = (3.e-30_real64,4.e-30_real64) ! any direction, the same for both of its edges
      ends(k) = (side-w)*sum(last(:,k)*q)
      turn = vertex*conjg(ends(k))
      a = dot_product(qhat,d(:,k))
      r = max(norm2(d(:,k)),abs(vertex))                       ! the target may be the vertex
      lift = lift+side*atan2(aimag(turn),real(turn,real64))*merge(abs(vertex)**2/(r*(r-a)),1+a/r,a < 0)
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

  subroutine solidangle8_evaluate_solid_angle_integral_fast_r64(m,tx,nquad,sbdnp,nq,sxbd,sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl, &
      legmat,transform_hi,transform_lo,rfc,troot,ias,ssq_w1,weff1)
    ! solidangle16_evaluate_solid_angle_integral_fast_r64 for the levels nq of
    ! 8-node panels, with rfc, troot (Im > 0), weff1 and ssq_w1 from
    ! linepot_build_ssq_weights_r64. A pair with rfc = 0 to 3 takes the Gauss
    ! rule wparam on the nodes of its level, the first 8 of sxbd for rfc = 0, and
    ! needs no root, weff1 or ssq_w1. A pair with rfc = 4
    ! takes the singularity swap of that routine, with the projected root w as the second root, in the tuned kernel swap_gl8_kernel.
    integer(int64), intent(in) :: m,nquad,sbdnp,nq(4),rfc(sbdnp,m)
    real(real64), intent(in) :: tx(3,m),sxbd(3,sum(nq),sbdnp),sxbd_deriv(3,sum(nq),sbdnp),wparam(sum(nq)),sxbd_end(3,2,sbdnp),qhat(3)
    real(real64), intent(in) :: tgl(8),wgl(8),legmat(8,8),transform_hi(8,8),transform_lo(8,8)
    real(real64), intent(in) :: ssq_w1(8,sbdnp,m),weff1(8,sbdnp,m)
    complex(real64), intent(in) :: troot(sbdnp,m)
    real(real64), intent(inout) :: ias(m)
    integer(int64), parameter :: batch=256
    integer(int64), parameter :: group=16
    integer(int64) :: direction,i,n
    real(real64) :: e1(3),e2(3)

    if (nquad/=8) error stop 'solidangle8_evaluate_solid_angle_integral_fast_r64: nquad must be 8'
    if (m<1) return
    direction=minloc(abs(qhat),dim=1,kind=int64)
    e1=0
    e1(direction)=1
    e1=e1-qhat(direction)*qhat
    e1=e1/norm2(e1)
    e2=[qhat(2)*e1(3)-qhat(3)*e1(2),qhat(3)*e1(1)-qhat(1)*e1(3),qhat(1)*e1(2)-qhat(2)*e1(1)]
    do i=1,m,batch
      if (uniform_gl8_kernel(min(batch,m-i+1),sbdnp,tx(1,i),nq,sxbd,sxbd_deriv,wparam,rfc(1,i),e1,e2,qhat,ias(i))/=0) exit
    end do
    if (i<=m) call uniform(i)
    if (swap_gl8_kernel(m,sbdnp,tx,sxbd,sum(nq),sxbd_end,rfc,troot,e1,e2,qhat,tgl,legmat,weff1,ssq_w1,ias)==0) return
    ! It declines, or there is none: again in small groups. The routine above has the same formula, and takes the pairs
    ! with rfc = 4 of those groups that still decline.
    do i=1,m,group
      n=min(group,m-i+1)
      if (swap_gl8_kernel(n,sbdnp,tx(1,i),sxbd,sum(nq),sxbd_end,rfc(1,i),troot(1,i),e1,e2,qhat,tgl,legmat, &
           weff1(1,1,i),ssq_w1(1,1,i),ias(i))/=0) &
        call solidangle16_evaluate_solid_angle_integral_fast_r64(n,tx(1,i),8_int64,sbdnp,nq,sxbd,sxbd_deriv, &
             wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
             merge(rfc(:,i:i+n-1),-1_int64,rfc(:,i:i+n-1)==4),troot(1,i),ias(i))
    end do

  contains

    ! Adds the pairs with rfc = 0 to 3 of the targets from first on to ias.
    subroutine uniform(first)
      integer(int64), intent(in) :: first
      real(real64) :: x(3),d(3),r
      integer(int64) :: e,j,k
      do j=first,m
        do e=1,sbdnp
          if (rfc(e,j)>3) cycle
          do k=sum(nq(:rfc(e,j)))+1,sum(nq(:rfc(e,j)+1))
            x=sxbd(:,k,e)-tx(:,j)
            d=sxbd_deriv(:,k,e)
            r=norm2(x)
            ias(j)=ias(j)-wparam(k)*(dot_product(e1,x)*dot_product(e2,d)-dot_product(e2,x)*dot_product(e1,d)) &
                 /(r*(r-dot_product(qhat,x)))
          end do
        end do
      end do
    end subroutine
  end subroutine

  subroutine solidangle4_evaluate_solid_angle_integral_fast_r64(m,tx,sbdnp,sxbd,sxbd_deriv,sxbd_end,qhat,tgl,wgl, &
      legmat,transform_hi,transform_lo,rfc,troot,w1,ias,nq,uniform,moments,scale)
    ! solidangle8_evaluate_solid_angle_integral_fast_r64 for edges of 8 nodes, with rfc, troot (Im > 0) and the weights w1
    ! of 1/R, before the division by R, from linepot_build_ssq_weights_r64. troot and w1 hold the pairs with rfc = 4 alone, one
    ! after the other: edge by edge, each edge's targets in order. They take the singularity swap, in the tuned kernel swap_gl4.
    ! rfc = l < 4 takes the gauge integrand's sum on the nq(l+1) nodes, a multiple of 4, of one GL rule on the edge:
    ! uniform(i,:,k), i=1:2, holds the pair of nodes -t and t as t and w t**k, k=0:7.
    ! moments returns int t^k/R dt, k=0:3, of every pair, the edge at t in (-1,1), from the same R. Its first extent 10 adds
    ! int t^k/R^3 dt, k=0:5, 16 also int t^k/R^5 dt, k=0:5, and 20 both for k=0:7, for the pairs with rfc < 4 alone: the
    ! others need the remainders at their roots. R there is scale times as large, 1 by default, as in coordinates scaled so.
    integer(int64), intent(in) :: m,sbdnp,rfc(sbdnp,m),nq(4)
    real(real64), intent(in) :: tx(3,m),sxbd(3,8,sbdnp),sxbd_deriv(3,8,sbdnp),sxbd_end(3,2,sbdnp),qhat(3)
    real(real64), intent(in) :: tgl(8),wgl(8),legmat(8,8),transform_hi(8,8),transform_lo(8,8),w1(8,sbdnp*m)
    complex(real64), intent(in) :: troot(sbdnp*m)
    real(real64), intent(inout) :: ias(m)
    real(real64), intent(in) :: uniform(2,9,*)
    real(real64), intent(inout), contiguous :: moments(:,:,:)
    real(real64), intent(in), optional :: scale
    integer(int64), parameter :: group=16
    integer(int64) :: direction,first(sbdnp),at,e,i,j,n,nm
    real(real64) :: e1(3),e2(3),unit,r(8)
    complex(real64) :: z(sbdnp,group)
    integer :: k

    if (m<1) return
    direction=minloc(abs(qhat),dim=1,kind=int64)
    e1=0
    e1(direction)=1
    e1=e1-qhat(direction)*qhat
    e1=e1/norm2(e1)
    e2=[qhat(2)*e1(3)-qhat(3)*e1(2),qhat(3)*e1(1)-qhat(1)*e1(3),qhat(1)*e1(2)-qhat(2)*e1(1)]
    unit=1
    if (present(scale)) unit=scale
    nm=size(moments,1)
    first=[(count(rfc(:e-1,:)==4,kind=int64),e=1,sbdnp)]     ! the pairs before those of edge e
    if (swap_gl4(m,sbdnp,tx,sxbd,sxbd_end,rfc,first,troot,e1,e2,qhat,tgl,legmat,w1,nq,uniform,nm,unit,moments,ias)==0) return
    ! It declines, or there is none: again in small groups. Those that still decline take the plain code, for rfc = 4 that of
    ! order 16 above, which has the same formula.
    do i=1,m,group
      n=min(group,m-i+1)
      if (swap_gl4(n,sbdnp,tx(1,i),sxbd,sxbd_end,rfc(1,i),first,troot,e1,e2,qhat,tgl,legmat,w1,nq,uniform,nm,unit, &
           moments(:,:,i:i+n-1),ias(i))/=0) then
        do j=i,i+n-1
          do e=1,sbdnp
            if (rfc(e,j)<4) call uniform_level(j,e,sum(nq(:rfc(e,j)))/2,nq(rfc(e,j)+1)/2)
          end do
        end do
        z=0
        do e=1,sbdnp
          at=first(e)
          do j=1,n
            if (rfc(e,i+j-1)/=4) cycle
            at=at+1
            z(e,j)=troot(at)
            ! A target on a node counts as 1e-13 away.
            r=[(max(norm2(sxbd(:,k,e)-tx(:,i+j-1)),1.e-13_real64*norm2(sxbd_deriv(:,k,e))),k=1,8)]
            moments(:4,e,i+j-1)=[(sum(w1(:,at)/(unit*r)*tgl**k),k=0,3)]
          end do
        end do
        call solidangle16_evaluate_solid_angle_integral_fast_r64(n,tx(1,i),8_int64,sbdnp,[8_int64,0_int64,0_int64,0_int64],sxbd, &
             sxbd_deriv,wgl,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
             merge(rfc(:,i:i+n-1),-1_int64,rfc(:,i:i+n-1)==4),z,ias(i))
      end if
      first=first+count(rfc(:,i:i+n-1)==4,dim=2)
    end do
  contains
    ! Pairs first+1 to first+pairs of nodes in uniform for target j, edge e.
    subroutine uniform_level(j,e,first,pairs)
      integer(int64), intent(in) :: j,e,first,pairs
      real(real64) :: basis(8),x(3),dx(3),radius,t,s
      integer(int64) :: i,k2,lane
      integer :: side,k,n,i2

      n=merge(8,6,size(moments,1)==20)
      moments(:,e,j)=0
      do i=first+1,first+pairs
        k2=(i+1)/2
        lane=2-mod(i,2_int64)
        do side=1,2
          s=merge(-1,1,side==1)
          t=s*uniform(lane,1,k2)
          do k=1,8
            basis(k)=product((t-tgl)/(tgl(k)-tgl),mask=tgl/=tgl(k))
          end do
          x=matmul(sxbd(:,:,e),basis)-tx(:,j)
          dx=matmul(sxbd_deriv(:,:,e),basis)
          radius=norm2(x)
          ! -qhat.(x cross dx)
          ias(j)=ias(j)+uniform(lane,2,k2)*(x(1)*(qhat(2)*dx(3)-qhat(3)*dx(2))+x(2)*(qhat(3)*dx(1)-qhat(1)*dx(3)) &
              +x(3)*(qhat(1)*dx(2)-qhat(2)*dx(1)))/(radius*(radius-dot_product(qhat,x)))
          moments(:4,e,j)=moments(:4,e,j)+uniform(lane,2:5,k2)*[1._real64,s,1._real64,s]/(unit*radius)
          do k=1,(size(moments,1)-4)/n
            moments(n*(k-1)+5:n*k+4,e,j)=moments(n*(k-1)+5:n*k+4,e,j) &
                +uniform(lane,2:n+1,k2)*[(s**i2,i2=0,n-1)]/(unit*radius)**(2*k+1)
          end do
        end do
      end do
    end subroutine
  end subroutine

  ! Step 6: the solid angle of each patch at its near targets, with 2 pi for targets on the patch.
  ! omega comes in the order of rfc: the near targets of patch p, one after another from local_start(p) on.
  ! Keep all three nodal weights for reference. The solid angle uses only weff1, and step 7 forms the derivatives.
  ! At order 4, moments holds int t^k/R dt, k=0:3, for every near pair, in the original lengths.
  ! For rfc < 4 the higher powers follow as needed, see solidangle4_evaluate_solid_angle_integral_fast_r64.
  subroutine solidangle_evaluate_solid_angle_integral_fast_r64(ikernel,ref,device,npatches,local_start,m,tx,self,hself,group, &
      qhat,nr,edge,deriv,r_vert,rfc,troot,weff1,weff3,weff5,nmoment,moments,omega,info,tswap,wswap)
    integer, intent(in) :: ikernel
    type(solidangle_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    integer(int64), intent(in) :: local_start(npatches+1),m   ! targets local_start(p) to local_start(p+1)-1 of patch p
    real(real64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m),hself(m)                  ! on the patch, and on this piece of it
    integer, intent(in) :: group(m)                          ! 3 near the patch, 4 on it, the others are done
    real(real64), intent(in) :: qhat(3,npatches)
    integer, intent(in) :: nr
    real(real64), intent(in) :: edge(3,nr,3,npatches),deriv(3,nr,3,npatches),r_vert(3,3,npatches)
    integer(int64), intent(in) :: rfc(3,m)
    complex(real64), intent(in) :: troot(3,m)
    real(real64), intent(in) :: weff1(ref%ng,3,m),weff3(ref%ng,3,m),weff5(ref%ng,3,m)
    integer, intent(in) :: nmoment
    real(real64), intent(inout) :: moments(nmoment,3,m),omega(m)
    integer, intent(inout) :: info
    complex(real64), optional, intent(in) :: tswap(3,m)
    real(real64), optional, intent(in) :: wswap(8,3,m)
    integer(int64), parameter :: batch=256
    real(real64), parameter :: pi=acos(-1._real64)
    real(real64) :: txc(3,batch),ends(3,2,3),q(3),y(3),dy(3),area(3),r
    real(real64), allocatable :: w1(:,:,:)
    complex(real64) :: z(3*batch)
    integer(int64) :: at(batch+1),i,j,k,l,nt,g,e,n
    integer :: p,a

    if (device/=0) then                                      ! the GPU
      info=solidangle8_gpu_evaluate_solid_angle_integral_fast_r64(ref%nv,npatches,m,local_start,tx,group,edge,rfc,omega,ikernel, &
          ref%gpu,self,troot)
      return
    end if
    info=-1
    if (present(tswap).neqv.present(wswap)) return
    info=0
    g=size(ref%tgl); a=ref%swap
    if (ref%nv/=10) allocate(w1(g,3,batch))
    do p=1,npatches
      ends(:,1,:)=r_vert(:,[3,1,2],p)
      ends(:,2,:)=r_vert(:,:,p)
      ! The edges wind around the area vector int y x dy/2. Take qhat on its side.
      area=0
      do e=1,3
        do i=1,g
          y=edge(:,a+i,e,p)-r_vert(:,1,p)
          dy=deriv(:,a+i,e,p)
          area=area+ref%wgl(i)*[y(2)*dy(3)-y(3)*dy(2),y(3)*dy(1)-y(1)*dy(3),y(1)*dy(2)-y(2)*dy(1)]
        end do
      end do
      q=sign(1._real64,dot_product(area,qhat(:,p)))*qhat(:,p)
      j=local_start(p); k=j                                  ! k: where the next near target goes
      do
        nt=0
        do while (j<local_start(p+1).and.nt<batch)
          at(nt+1)=j                                         ! it stays if it is near
          nt=nt+merge(1,0,group(j)>=3)
          j=j+1
        end do
        if (nt==0) exit
        txc(:,:nt)=tx(:,at(:nt))
        ! Recover the weights only for orders 16 and 8. Order 4 takes its swaps edge by edge below.
        if (ref%nv/=10) then
          do e=1,3
            do i=1,nt
              if (rfc(e,k+i-1)/=4) cycle
              do n=1,g
                y=edge(:,a+n,e,p)-txc(:,i)
                r=max(1.e-60_real64,sqrt(y(1)**2+y(2)**2+y(3)**2))      ! norm2 is not vector code
                if (ref%nv==36) r=r/abs(ref%tgl(n)-troot(e,k+i-1))
                w1(n,e,i)=weff1(n,e,k+i-1)*r
              end do
            end do
          end do
        end if
        omega(k:k+nt-1)=0
        select case (ref%nv)
        case (136)
          call solidangle16_evaluate_solid_angle_integral_fast_r64(nt,txc,g,3_int64,ref%nq,edge(1,1,1,p),deriv(1,1,1,p),ref%wparam, &
              ends,q,ref%tgl,ref%wgl,ref%legmat,ref%transform_hi,ref%transform_lo,rfc(1,k),troot(1,k),omega(k),ssq_w1=w1)
        case (36)
          call solidangle8_evaluate_solid_angle_integral_fast_r64(nt,txc,g,3_int64,ref%nq,edge(1,1,1,p),deriv(1,1,1,p),ref%wparam, &
              ends,q,ref%tgl,ref%wgl,ref%legmat,ref%transform_hi,ref%transform_lo,rfc(1,k),troot(1,k),omega(k),w1,weff1(1,1,k))
        case default
          order4: block
            real(real64) :: x(3,8,3),dx(3,8,3),xt(8,3),w1(8,3*batch)

            do e=1,3
              do n=1,8
                x(:,n,e)=edge(:,a+n,e,p); dx(:,n,e)=deriv(:,a+n,e,p)
              end do
            end do
            ! Same batch and edge order as step 5, only rfc=4 pairs in the first slots.
            if (present(tswap)) then
              call solidangle4_evaluate_solid_angle_integral_fast_r64(nt,txc,3_int64,x,dx,ends,q,ref%tgl,ref%wgl,ref%legmat, &
                  ref%transform_hi,ref%transform_lo,rfc(1,k),tswap(1,k),wswap(1,1,k),omega(k),ref%nq,ref%uniform,moments(:,:,k:k+nt-1))
              exit order4
            end if
            l=0
            do e=1,3
              xt=transpose(x(:,:,e))
              do i=1,nt
                if (rfc(e,k+i-1)/=4) cycle
                l=l+1
                z(l)=troot(e,k+i-1)
                w1(:,l)=weff1(:,e,k+i-1)* &
                    (sqrt((xt(:,1)-txc(1,i))**2+(xt(:,2)-txc(2,i))**2+(xt(:,3)-txc(3,i))**2)+1.e-60_real64)
              end do
            end do
            call solidangle4_evaluate_solid_angle_integral_fast_r64(nt,txc,3_int64,x,dx,ends,q,ref%tgl,ref%wgl,ref%legmat, &
                ref%transform_hi,ref%transform_lo,rfc(1,k),z,w1,omega(k),ref%nq,ref%uniform,moments(:,:,k:k+nt-1))
          end block order4
        end select
        ! A target on the patch is on one of its pieces, where omega is near -2 pi, and near 0 on the others.
        do i=1,nt
          if (self(at(i)).and.(hself(at(i)).or.omega(k+i-1)<-pi)) omega(k+i-1)=omega(k+i-1)+2*pi
        end do
        k=k+nt
      end do
    end do
  end subroutine
end module solidangle
