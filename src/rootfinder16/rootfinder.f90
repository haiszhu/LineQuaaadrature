! The roots of the squared distance between a target x and an edge gamma(t), -1 <= t <= 1: the complex t with
!   (gamma(t)-x).(gamma(t)-x) = 0,
! which come in conjugate pairs. The one nearest to [-1,1] sets how hard the edge's line integrals are and which rule
! takes them. Three steps, for every order:
!   1. Guess   line_quad_root_initial_guess_r64: project x on the chord between its two nearest nodes. The root of that
!              straight line is t_projection + i distance/speed.
!   2. Screen  line_quad_l4_screen_r64: keep the pairs whose guess lies in the Bernstein ellipse of one of the edge's
!              16 panels at level 4. Only these need their root.
!   3. Refine  line_quad_l4_refine_r64: Newton on gamma's Legendre series, and Muller where Newton does not converge.
!              Order 16 refines the screened pairs. Orders 8 and 4 refine every pair, starting from the root of the edge's
!              linear part, so they need neither guess nor screen.
! An order's own arguments pick its version of line_quad_l4_refine_r64.
!
! The tuned kernels are tried first and return 0 when they did the work; the code here is what they compute, and runs
! where they decline. Based on adaptive_mod.f90. See LICENSE.
module rootfinder
  use iso_fortran_env, only: r64 => real64, int64
  use iso_c_binding, only: c_int, c_int8_t
  use ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use rootfinder16_kernels_mod, only: initial_guesses, refine_newton, refine_edge
  use rootfinder8_kernels_mod, only: refine_gl8
  use rootfinder4_kernels_mod, only: refine_gl4
  implicit none
  private
  public :: line_quad_root_initial_guess_r64, line_quad_root_refine_r64, line_quad_l4_screen_r64, &
            line_quad_l4_refine_r64
  interface line_quad_l4_refine_r64
    procedure line_quad_l4_refine16_r64, line_quad_l4_refine8_r64, line_quad_l4_refine4_r64
  end interface
contains
  subroutine line_quad_root_initial_guess_r64(tj, xj, yj, zj, n, x0, y0, z0, tinit)
    ! Find complex initial guess for the closest-point root-finder.
    ! Returns tinit = (t_proj + i*perp_dist) in parameter space near the
    ! closest point on the curve to (x0,y0,z0).
    ! Replaces legacy rootfinderinitialguess() from linequad.f.
    integer(8), intent(in) :: n
    real(r64), intent(in) :: tj(n), xj(n), yj(n), zj(n), x0, y0, z0
    complex(8), intent(inout) :: tinit
    real(r64) :: rsqvec(n), rsqmin1, rsqmin2, p(3), r(3)
    real(r64) :: pnorm2, pnorm2i, pnormi, rnormsq, rdotp, a, b
    integer(8) :: i, imin1, imin2
    ! Find two nearest GL nodes
    rsqvec  = (xj-x0)**2 + (yj-y0)**2 + (zj-z0)**2
    rsqmin1 = 1.0e16_r64;  rsqmin2 = 1.0e16_r64
    imin1 = 1;  imin2 = 1
    do i = 1, n
      if (rsqvec(i) < rsqmin1) then
        rsqmin2 = rsqmin1;  imin2 = imin1
        rsqmin1 = rsqvec(i);  imin1 = i
      else if (rsqvec(i) < rsqmin2) then
        rsqmin2 = rsqvec(i);  imin2 = i
      end if
    end do
    ! Complex initial guess via projection of r0 onto the chord i1→i2
    p(1) = xj(imin1) - xj(imin2)
    p(2) = yj(imin1) - yj(imin2)
    p(3) = zj(imin1) - zj(imin2)
    pnorm2  = p(1)**2 + p(2)**2 + p(3)**2
    pnorm2i = 1.0_r64 / pnorm2
    pnormi  = sqrt(pnorm2i)
    r(1) = x0 - xj(imin1)
    r(2) = y0 - yj(imin1)
    r(3) = z0 - zj(imin1)
    rnormsq = r(1)**2 + r(2)**2 + r(3)**2
    rdotp   = r(1)*p(1) + r(2)*p(2) + r(3)*p(3)
    a = (tj(imin1) - tj(imin2)) * rdotp * pnorm2i
    b = sqrt(max(0.0_r64, rnormsq - rdotp*rdotp*pnorm2i)) * (tj(imin1) - tj(imin2)) * pnormi
    tinit = cmplx(tj(imin1) + a, b, kind=8)
  end subroutine line_quad_root_initial_guess_r64

  subroutine line_quad_root_refine_r64(xhat, yhat, zhat, n, x0, y0, z0, tinit, troot, ifconv)
    ! Complex root refinement: find t* such that |r(t*) - r0|^2 = 0 in complex plane.
    ! Uses Newton (20 iter) then Muller (20 iter) with complex Legendre evaluations.
    ! A Newton step solves F + 2 r.r' dt + r'.r' dt^2 = 0, as order 8's does: where a
    ! target is in line with a straight edge the two roots of F meet, and the plain step
    ! only halves the error. t keeps the sign of Im tinit, and |Im t| >= 1e-15.
    !
    ! Implementation note (perf): the Newton/Muller hot loops use the FUSED
    ! scalar 3-term Legendre recurrence pattern from the legacy rootfinder()
    ! in linequad.f. The Legendre values P_k(t) and
    ! derivatives D_k(t) are streamed into the six scalar accumulators
    ! (cx, cy, cz, cxp, cyp, czp) on the fly via the pkm2/pkm1/dkm2/dkm1
    ! scalar history, so we never materialize a length-n P/D array and
    ! never pay six dot-product passes per iteration. This matches the
    ! legacy timing on n=16 problems; an earlier "fill array, then
    ! sum(xhat*P)" form was ~30-40% slower because of the extra array
    ! stores plus six xhat*P/D temporaries created by the array intrinsic.
    integer(8), intent(in) :: n
    real(r64), intent(in) :: xhat(n), yhat(n), zhat(n), x0, y0, z0
    complex(8), intent(in) :: tinit
    complex(8), intent(out) :: troot
    integer(8), intent(out) :: ifconv
    complex(8) :: t, tp, tpp, dt
    real(r64) :: dx0, dy0, dz0, bow
    complex(8) :: cx, cy, cz, cxp, cyp, czp
    complex(8) :: F, Fprime, Fp, Fpp
    complex(8) :: q, A, B, C, d1, d2
    complex(8) :: pkm2, pkm1, pk, dkm2, dkm1, dk
    ! logical, parameter :: use_r128_tail = .true.
    logical, parameter :: use_r128_tail = .false.
    real(r64), parameter :: tol = 1.0e-15_r64
    integer(8) :: iter, ell, i

    if (refine_newton(n, xhat, yhat, zhat, x0, y0, z0, tinit, troot) == 0) then
      ifconv = 1_8
      return
    end if

    ! P_0 = 1. Evaluate the displacement directly in both iterations.
    ! Rounding a short edge's global position before subtracting the
    ! target can leave the Newton step above tol even at the root.
    dx0 = xhat(1) - x0
    dy0 = yhat(1) - y0
    dz0 = zhat(1) - z0
    t      = cmplx(real(tinit,r64), sign(max(abs(aimag(tinit)),1.e-15_r64),aimag(tinit)), kind=8)
    troot  = tinit
    ifconv = 0_8
    Fp     = cmplx(0.0_r64, 0.0_r64, kind=8)
    tp     = t
    tpp    = t
    Fpp    = cmplx(0.0_r64, 0.0_r64, kind=8)

    ! bow bounds |r''|/(2|r'|) on |t| < 1. The quadratic leaves out bow |dt|^2 (1+2|dt|/|Im t|).
    ! The first step never ends the search: over a large dt it leaves rounding.
    bow = 0
    do ell = 2, n - 1
      bow = bow + (ell-1)*ell*(ell+1)*(ell+2)/16.0_r64*sqrt(xhat(ell+1)**2+yhat(ell+1)**2+zhat(ell+1)**2)
    end do
    bow = bow/sqrt(xhat(2)**2+yhat(2)**2+zhat(2)**2)

    ! ---------------- Newton ----------------
    do iter = 1, 20
      ! Fused 3-term recurrence with on-the-fly accumulation (no P/D arrays).
      pkm2 = cmplx(1.0_r64, 0.0_r64, kind=8)
      dkm2 = cmplx(0.0_r64, 0.0_r64, kind=8)
      cx   = dx0;  cy   = dy0;  cz   = dz0
      cxp  = dkm2;  cyp  = dkm2;  czp  = dkm2
      if (n > 1_8) then
        pkm1 = t
        dkm1 = cmplx(1.0_r64, 0.0_r64, kind=8)
        cx  = cx  + xhat(2)*pkm1;  cy  = cy  + yhat(2)*pkm1;  cz  = cz  + zhat(2)*pkm1
        cxp = cxp + xhat(2)*dkm1;  cyp = cyp + yhat(2)*dkm1;  czp = czp + zhat(2)*dkm1
        do ell = 1, n - 2
          i  = ell + 2
          pk = ((2*ell+1)*t*pkm1 - ell*pkm2) / real(ell+1, r64)
          dk = ((2*ell+1)*(pkm1 + t*dkm1) - ell*dkm2) / real(ell+1, r64)
          cx  = cx  + xhat(i)*pk;  cy  = cy  + yhat(i)*pk;  cz  = cz  + zhat(i)*pk
          cxp = cxp + xhat(i)*dk;  cyp = cyp + yhat(i)*dk;  czp = czp + zhat(i)*dk
          pkm2 = pkm1;  pkm1 = pk
          dkm2 = dkm1;  dkm1 = dk
        end do
      end if
      F      = cx*cx + cy*cy + cz*cz
      Fprime = cx*cxp + cy*cyp + cz*czp
      q      = sqrt(Fprime*Fprime - F*(cxp*cxp + cyp*cyp + czp*czp))
      q      = cmplx(real(q,r64), sign(max(abs(aimag(q)),1.e-30_r64),aimag(q)), kind=8)
      if (aimag(q)*aimag(t) < 0) q = -q
      dt     = -F / (Fprime + q)
      tpp = tp;  Fpp = Fp;  Fp = F;  tp = t
      t   = t + dt
      t   = cmplx(real(t,r64), sign(max(abs(aimag(t)),1.e-15_r64),aimag(tinit)), kind=8)
      if (abs(dt) < tol .or. (iter > 1 .and. bow*abs(dt)**2*(1+2*abs(dt)/abs(aimag(t))) < tol)) then
        ifconv = 1_8
        troot  = t
        return
      end if
    end do

    ! ---------------- Muller ----------------
    ! Each iteration computes F(t) at the *current* t using the fused
    ! recurrence (derivatives not needed). This matches legacy ordering;
    ! tp, tpp, Fp, Fpp already hold the last two Newton history points.
    ifconv = 0_8
    do iter = 1, 20
      pkm2 = cmplx(1.0_r64, 0.0_r64, kind=8)
      cx   = dx0;  cy   = dy0;  cz   = dz0
      if (n > 1_8) then
        pkm1 = t
        cx = cx + xhat(2)*pkm1;  cy = cy + yhat(2)*pkm1;  cz = cz + zhat(2)*pkm1
        do ell = 1, n - 2
          i  = ell + 2
          pk = ((2*ell+1)*t*pkm1 - ell*pkm2) / real(ell+1, r64)
          cx = cx + xhat(i)*pk;  cy = cy + yhat(i)*pk;  cz = cz + zhat(i)*pk
          pkm2 = pkm1;  pkm1 = pk
        end do
      end if
      F   = cx*cx + cy*cy + cz*cz
      ! Muller step on the parabola through (tpp,Fpp), (tp,Fp), (t,F).
      q  = (t-tp) / (tp-tpp)
      A  = q*F - q*(q+1.0_r64)*Fp + q*q*Fpp
      B  = (2.0_r64*q+1.0_r64)*F - (1.0_r64+q)**2*Fp + q*q*Fpp
      C  = (1.0_r64+q)*F
      d1 = B + sqrt(B*B - 4.0_r64*A*C)
      d2 = B - sqrt(B*B - 4.0_r64*A*C)
      if (abs(d1) > abs(d2)) then
        dt = -(t-tp)*2.0_r64*C/d1
      else
        dt = -(t-tp)*2.0_r64*C/d2
      end if
      tpp = tp;  Fpp = Fp;  Fp = F;  tp = t
      t   = t + dt
      if (abs(dt) < tol) then
        ifconv = 1_8
        troot  = t
        return
      end if
    end do
  end subroutine line_quad_root_refine_r64

  subroutine line_quad_l4_screen_r64(m, tx, n, edges, tgl, sxbd, tinit, needs_refine, all_seeds)
    ! Mark the target-edge pairs whose chord seed lies in an L4 Bernstein
    ! ellipse. A distance test first drops pairs that provably cannot be
    ! marked; their seeds are NaN. Every other seed is the chord initial guess
    ! of line_quad_root_initial_guess_r64, bit for bit. Callers refining all
    ! levels can request the distant seeds too, with the same screen flags.
    integer(int64), intent(in) :: m, n, edges
    real(r64), intent(in) :: tx(3,m), tgl(n), sxbd(n,3,edges)
    complex(r64), intent(out) :: tinit(edges,m)
    logical, intent(out) :: needs_refine(edges,m)
    logical, optional, intent(in) :: all_seeds
    logical :: keep
    integer(int64) :: edge, i
    real(r64) :: rho,inverse_major,inverse_minor,bounds(8,edges),nan
    integer(c_int8_t) :: marked(edges,m)
    keep=.false.
    if(present(all_seeds))keep=all_seeds

    rho=exp(20.0_r64/real(n,r64))
    inverse_major=2/(rho+1/rho)
    inverse_minor=2/(rho-1/rho)
    do edge=1,edges
      call screen_bounds(n,tgl,sxbd(:,:,edge),inverse_major,inverse_minor,bounds(:,edge))
    end do
    if (initial_guesses(m,tx,n,edges,tgl,sxbd,bounds,inverse_major,inverse_minor,tinit,marked, &
                        merge(1_c_int,0_c_int,keep)) == 0) then
      needs_refine=marked/=0
      return
    end if
    nan=ieee_value(nan,ieee_quiet_nan)
    do i=1,m
      do edge=1,edges
        if (.not.keep.and.beyond_reach(tx(:,i),bounds(:,edge))) then
          tinit(edge,i)=cmplx(nan,nan,kind=r64)
          needs_refine(edge,i)=.false.
          cycle
        end if
        tinit(edge,i)=(0.0_r64,0.0_r64)
        call line_quad_root_initial_guess_r64(tgl,sxbd(:,1,edge),sxbd(:,2,edge),sxbd(:,3,edge),n, &
             tx(1,i),tx(2,i),tx(3,i),tinit(edge,i))
        needs_refine(edge,i)=inside_ellipse(tinit(edge,i),inverse_major,inverse_minor)
      end do
    end do
  end subroutine line_quad_l4_screen_r64

  pure logical function inside_ellipse(z, inverse_major, inverse_minor)
    ! Map z to the nearest of the 16 L4 subpanel centers. At constant
    ! imaginary part that center minimizes the Bernstein radius.
    complex(r64), intent(in) :: z
    real(r64), intent(in) :: inverse_major, inverse_minor
    integer, parameter :: panels=16
    integer :: panel
    real(r64) :: position, x, y

    position=max(-1.0_r64,min(1.0_r64,real(z,r64)))
    panel=min(panels,1+floor((panels/2)*(position+1)))
    x=panels*(real(z,r64)+1)-(2*panel-1)
    y=panels*aimag(z)
    inside_ellipse=(x*inverse_major)**2+(y*inverse_minor)**2<1
  end function inside_ellipse

  pure subroutine screen_bounds(n, tgl, x, inverse_major, inverse_minor, bound)
    ! Reach of the L4 screen around one edge. A marked seed z = tau + i sigma
    ! has |sigma| < b and |tau| < c, with b = 1/(16 inverse_minor) and
    ! c = 15/16 + 1/(16 inverse_major). Its nearest node x_i then satisfies
    !   |x0 - x_i| <= (S sqrt(b^2+g^2) + 2 K g) / (1 - 2 K/s)
    ! where S and s bound every chord speed |x_i - x_j|/|t_i - t_j| from
    ! above and below, K bounds every second divided difference of the nodes,
    ! and g is the largest parameter distance from a point of [-c,c] to a node.
    ! A target farther than that reach plus
    ! the nodes' distance from the end-to-end segment cannot be marked.
    !
    ! bound = [segment start(3), segment w(3), 1/|w|^2, squared reach]. The
    ! reach is infinite when the bound does not apply.
    integer(int64), intent(in) :: n
    real(r64), intent(in) :: tgl(n), x(n,3), inverse_major, inverse_minor
    real(r64), intent(out) :: bound(8)
    real(r64) :: w(3), ww, iww, u(3), v(3), vprev(3), d(3), h, fast, slow, curve, gap, b, c, reach, cap, along
    integer(int64) :: l

    w=x(n,:)-x(1,:)
    ww=w(1)*w(1)+w(2)*w(2)+w(3)*w(3)
    bound(1:3)=x(1,:)
    bound(4:6)=w
    bound(7)=0
    bound(8)=huge(1.0_r64)
    if (n<3.or..not.(ww>0.and.ww<huge(1.0_r64))) return
    iww=1/ww
    bound(7)=iww
    u=w*sqrt(iww)
    ! Squared speeds and curvatures; one square root each at the end.
    fast=0
    slow=huge(1.0_r64)
    curve=0
    gap=0
    vprev=0
    do l=1,n-1
      h=tgl(l+1)-tgl(l)
      if (.not.(h>0)) return
      v=(x(l+1,:)-x(l,:))*(1/h)
      fast=max(fast,v(1)*v(1)+v(2)*v(2)+v(3)*v(3))
      slow=min(slow,v(1)*u(1)+v(2)*u(2)+v(3)*u(3))
      gap=max(gap,h)
      if (l>1) then
        d=(v-vprev)*(1/(tgl(l+1)-tgl(l-1)))
        curve=max(curve,d(1)*d(1)+d(2)*d(2)+d(3)*d(3))
      end if
      vprev=v
    end do
    fast=sqrt(fast)
    curve=sqrt(curve)
    b=1/(16*inverse_minor)
    c=15.0_r64/16+1/(16*inverse_major)
    gap=max(gap/2,c+tgl(1),c-tgl(n))
    if (.not.(slow>2*curve)) return
    reach=(fast*sqrt(b*b+gap*gap)+2*curve*gap)/(1-2*curve/slow)
    cap=0
    do l=2,n-1
      v=x(l,:)-x(1,:)
      along=max(0.0_r64,min(1.0_r64,(v(1)*w(1)+v(2)*w(2)+v(3)*w(3))*iww))
      d=v-along*w
      cap=max(cap,d(1)*d(1)+d(2)*d(2)+d(3)*d(3))
    end do
    ! The relative margin covers rounding in the seed, the nearest-node
    ! comparison and this bound.
    reach=(reach+sqrt(cap))*(1+1e-8_r64)
    if (reach<sqrt(huge(1.0_r64))) bound(8)=reach*reach
  end subroutine screen_bounds

  pure logical function beyond_reach(x0, bound)
    ! Same operations as the tuned kernels, so every build drops the same pairs.
    real(r64), intent(in) :: x0(3), bound(8)
    real(r64) :: v(3), d(3), along

    v=x0-bound(1:3)
    along=(v(1)*bound(4)+v(2)*bound(5)+v(3)*bound(6))*bound(7)
    along=max(0.0_r64,min(1.0_r64,along))
    d=v-along*bound(4:6)
    beyond_reach=d(1)*d(1)+d(2)*d(2)+d(3)*d(3)>bound(8)
  end function beyond_reach

  subroutine line_quad_l4_refine16_r64(m, tx, nc, edges, coeff, tinit, needs_refine, troot, ifconv)
    ! Refine every marked pair of an L4 screen. coeff(:,:,edge) holds the first
    ! nc Legendre coefficients of the edge's x, y and z samples. Roots and flags
    ! are written only for marked pairs, with the conventions of
    ! line_quad_root_refine_r64.
    !
    ! The tuned kernel runs Newton for four roots at a time, refills a lane as
    ! soon as its root is done, and stops a root once its predicted next step is
    ! below 1e-15. Pairs that it cannot finish, and every pair where it
    ! declines, run with line_quad_root_refine_r64 from tinit.
    integer(int64), intent(in) :: m, nc, edges
    real(r64), intent(in) :: tx(3,m), coeff(nc,3,edges)
    complex(r64), intent(in) :: tinit(edges,m)
    logical, intent(in) :: needs_refine(edges,m)
    complex(r64), intent(inout) :: troot(edges,m)
    integer(int64), intent(inout) :: ifconv(edges,m)
    integer(int64), parameter :: chunk=256
    integer(int64) :: pairs(chunk), count, edge, i, j, first
    logical :: tuned

    do edge=1,edges
      first=1
      do while (first<=m)
        count=0
        do j=first,m
          if (count==chunk) exit
          if (.not.needs_refine(edge,j)) cycle
          count=count+1
          pairs(count)=j-1
        end do
        first=j
        if (count==0) cycle
        tuned=refine_edge(nc,coeff(:,:,edge),count,pairs,tx,edges,edge-1,tinit,troot,ifconv)==0
        do i=1,count
          j=pairs(i)+1
          if (.not.(tuned.and.ifconv(edge,j)==1)) &
            call line_quad_root_refine_r64(coeff(:,1,edge),coeff(:,2,edge),coeff(:,3,edge),nc, &
               tx(1,j),tx(2,j),tx(3,j),tinit(edge,j),troot(edge,j),ifconv(edge,j))
          ! |Im(troot)| at 1e-15 or more, as at orders 8 and 4.
          troot(edge,j)=cmplx(real(troot(edge,j),r64),sign(max(abs(aimag(troot(edge,j))),1.e-15_r64), &
               aimag(troot(edge,j))),kind=r64)
        end do
      end do
    end do
  end subroutine line_quad_l4_refine16_r64

  subroutine line_quad_l4_refine8_r64(m,tx,edges,coeff,troot,ifconv)
    ! The root troot(e,j), Im > 0, of |edge_e(t)-tx(:,j)|^2 = 0 for every
    ! pair. coeff(:,k,e) holds the Legendre coefficients of coordinate k.
    ! No initial guess is needed: a step solves the linear part of the edge
    ! exactly,
    !   dt = -F/(G+S), S^2 = G^2-A*F, F = r.r, G = r.r', A = r'.r',
    ! so its error is the curvature times dt^2 however close the two conjugate
    ! roots are. The root carries rounding of |edge-x| only, and Im(troot) of a
    ! close target needs no polish. ifconv is 1 where the pair converged.
    integer(int64), intent(in) :: m,edges
    real(r64), intent(in) :: tx(3,m),coeff(8,3,edges)
    complex(r64), intent(out) :: troot(edges,m)
    integer(int64), intent(out) :: ifconv(edges,m)
    real(r64) :: offset(3),slope2,along,across
    integer(int64) :: e,j
    real(r64) :: c(0:7,3),bow2,step2
    complex(r64) :: z,dz,s
    integer :: it,k

    if (m<1 .or. edges<1) return
    if (refine_gl8(m,tx,edges,coeff,troot,ifconv)/=0) then
      do e=1,edges
        associate (l=>coeff(:,:,e))
          c(0,:)=l(1,:)-0.5_r64*l(3,:)+0.375_r64*l(5,:)-0.3125_r64*l(7,:)
          c(1,:)=l(2,:)-1.5_r64*l(4,:)+1.875_r64*l(6,:)-2.1875_r64*l(8,:)
          c(2,:)=1.5_r64*l(3,:)-3.75_r64*l(5,:)+6.5625_r64*l(7,:)
          c(3,:)=2.5_r64*l(4,:)-8.75_r64*l(6,:)+19.6875_r64*l(8,:)
          c(4,:)=4.375_r64*l(5,:)-19.6875_r64*l(7,:)
          c(5,:)=7.875_r64*l(6,:)-43.3125_r64*l(8,:)
          c(6,:)=14.4375_r64*l(7,:)
          c(7,:)=26.8125_r64*l(8,:)
          slope2=sum(l(2,:)**2)
        end associate
        ! A bound for the curvature on |t| < 1.
        bow2=0
        do k=2,7
          bow2=bow2+1.5_r64*(k*(k-1))**2*sum(c(k,:)**2)/slope2
        end do
        do j=1,m
          z=dot_product(tx(:,j)-coeff(1,:,e),coeff(2,:,e))/slope2
          ! Three steps with the terms up to t^3, t^5 and t^7. The last repeats.
          call step(3,z,dz,s)
          z=upper(z+dz)
          call step(5,z,dz,s)
          z=upper(z+dz)
          ifconv(e,j)=0
          do it=1,12
            call step(7,z,dz,s)
            z=upper(z+dz)
            step2=abs2(dz)
            ! One more value of r.r with the same slope squares the error again.
            dz=-square(z)/(2*s)
            z=upper(z+dz)
            if (4*bow2*step2*abs2(dz)<=1.e-24_r64*aimag(z)**2+1.e-60_r64) then
              ifconv(e,j)=1
              exit
            end if
          end do
          troot(e,j)=z
        end do
      end do
    end if
    do j=1,m
      do e=1,edges
        if (ifconv(e,j)==1) cycle
        offset=tx(:,j)-coeff(1,:,e)
        slope2=sum(coeff(2,:,e)**2)
        along=dot_product(offset,coeff(2,:,e))/slope2
        across=norm2(offset-along*coeff(2,:,e))/sqrt(slope2)
        call line_quad_root_refine_r64(coeff(:,1,e),coeff(:,2,e),coeff(:,3,e),8_int64, &
             tx(1,j),tx(2,j),tx(3,j),cmplx(along,across,kind=r64),troot(e,j),ifconv(e,j))
      end do
    end do

  contains

    subroutine step(n,z,dz,s)
      integer, intent(in) :: n
      complex(r64), intent(in) :: z
      complex(r64), intent(out) :: dz,s
      complex(r64) :: p,d,f,g,a
      integer :: i,k
      f=0
      g=0
      a=0
      do k=1,3
        p=c(n,k)
        d=0
        do i=n-1,1,-1
          d=d*z+p
          p=p*z+c(i,k)
        end do
        d=d*z+p
        p=p*z+(c(0,k)-tx(k,j))
        f=f+p*p
        g=g+p*d
        a=a+d*d
      end do
      s=sqrt(g*g-a*f)
      if (aimag(s)<0) s=-s
      if (aimag(s)<1.e-30_r64) s=cmplx(real(s,r64),1.e-30_r64,kind=r64)
      dz=-f/(g+s)
    end subroutine

    complex(r64) function square(z) result(f)
      complex(r64), intent(in) :: z
      complex(r64) :: p
      integer :: i,k
      f=0
      do k=1,3
        p=c(7,k)
        do i=6,1,-1
          p=p*z+c(i,k)
        end do
        p=p*z+(c(0,k)-tx(k,j))
        f=f+p*p
      end do
    end function

    complex(r64) function upper(z)
      complex(r64), intent(in) :: z
      upper=cmplx(real(z,r64),max(abs(aimag(z)),1.e-15_r64),kind=r64)
    end function

    real(r64) function abs2(z)
      complex(r64), intent(in) :: z
      abs2=real(z,r64)**2+aimag(z)**2
    end function
  end subroutine

  subroutine line_quad_l4_refine4_r64(m,tx,edges,coeff,tol,troot,ifconv)
    ! The root troot(e,j) of |edge_e(t)-tx(:,j)|^2 = 0 for every pair.
    ! coeff(:,k,e) holds the Legendre coefficients of coordinate k. Newton
    ! starts from the root of the edge's linear part, whose imaginary part is
    ! positive, and stops once a step is below tol. Next to an edge the tuned
    ! kernel makes the error small against Im(troot) too, and keeps
    ! |Im(troot)| at 1e-15 or more. ifconv is 1 where the pair converged.
    ! Where there is no kernel, line_quad_root_refine_r64 does every pair, with its 1e-15.
    integer(int64), intent(in) :: m,edges
    real(r64), intent(in) :: tx(3,m),coeff(8,3,edges),tol
    complex(r64), intent(out) :: troot(edges,m)
    integer(int64), intent(out) :: ifconv(edges,m)
    real(r64) :: offset(3),slope2,along
    integer(int64) :: e,j

    if (m<1 .or. edges<1) return
    if (refine_gl4(m,tx,edges,coeff,tol,troot,ifconv)==0) return
    do j=1,m
      do e=1,edges
        if (ifconv(e,j)==1) cycle
        offset=tx(:,j)-coeff(1,:,e)
        slope2=sum(coeff(2,:,e)**2)
        along=dot_product(offset,coeff(2,:,e))/slope2
        call line_quad_root_refine_r64(coeff(:,1,e),coeff(:,2,e),coeff(:,3,e),8_int64,tx(1,j),tx(2,j),tx(3,j), &
             cmplx(along,sqrt(max(0._r64,sum(offset**2)/slope2-along**2)),kind=r64),troot(e,j),ifconv(e,j))
      end do
    end do
  end subroutine
end module rootfinder
