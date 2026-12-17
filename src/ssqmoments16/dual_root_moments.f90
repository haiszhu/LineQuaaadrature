! Based on linequad/matlab/src/dual_rsqrt_pow_integrals.m, revision 54cc25e.
submodule (line_ssq_moments) dual_root_moments
  implicit none
  real(real128), parameter :: one=1.0_real128, series_tol=epsilon(1.0_real64)/2.0_real128

contains

  module procedure dual_rsqrt_pow_integrals_r64
    integer(int64) :: single_ier
#if defined(SSQMOMENTS16_APPLE_NEON) || defined(SSQMOMENTS16_LINUX_X86)
    integer(c_int) :: nearby
#endif

#if defined(SSQMOMENTS16_APPLE_NEON) || defined(SSQMOMENTS16_LINUX_X86)
#ifdef SSQMOMENTS16_LINUX_X86
    if (.not.compute_grad_moments .and. ssqmoments16_avx2_available() /= 0) then
#else
    if (.not.compute_grad_moments) then
#endif
      if (present(i1)) then
        nearby=dual_nearby_i1(n,real(z1,real64),aimag(z1),real(z2,real64),aimag(z2),i12,i1)
      else
        nearby=dual_nearby(n,real(z1,real64),aimag(z1),real(z2,real64),aimag(z2),i12)
      end if
      if(nearby/=0)then
        ier=0
        i32=ieee_value(0.0_real64,ieee_quiet_nan)
        i14=i32
        return
      end if
    end if
#endif
    call dual_rsqrt_pow_integrals_fallback_r64(z1,z2,n,i12,i32,i14,ier,compute_grad_moments)
    if (present(i1)) then
      call rsqrt_pow_integrals_i1_r64(z1,n,i1,single_ier)
      if (ier==0) ier=single_ier
    end if
  end procedure

  module procedure dual_rsqrt_pow_integrals_two_r64
    integer :: j
#ifdef SSQMOMENTS16_APPLE_NEON
    if (dual_nearby_two(n,z,w,i12)/=0) then
      ier=0
      return
    end if
#endif
    ! Apply the original domain tests and fallback independently per target.
    block
      real(real64) :: unused32(n),unused14(n)
      do j=1,2
        call dual_rsqrt_pow_integrals_r64(z(j),w(j),n,i12(:,j),unused32,unused14,ier,.false.)
        if (ier/=0) return
      end do
    end block
  end procedure

  ! Scratch arrays live here, outside the vector path.
  subroutine rsqrt_pow_integrals_i1_r64(z1,n,i1,ier)
    complex(real64), intent(in) :: z1
    integer(int64), intent(in) :: n
    real(real64), intent(out) :: i1(n)
    integer(int64), intent(out) :: ier
    real(real64) :: unused3(n), unused5(n)
    call rsqrt_pow_integrals_order_r64(z1,n,i1,unused3,unused5,ier,1)
  end subroutine

  subroutine dual_rsqrt_pow_integrals_fallback_r64(z1,z2,n,i12,i32,i14,ier,compute_grad_moments)
    complex(real64), intent(in) :: z1,z2
    integer(int64), intent(in) :: n
    real(real64), intent(out) :: i12(n),i32(n),i14(n)
    integer(int64), intent(out) :: ier
    logical, intent(in) :: compute_grad_moments
    complex(real128) :: distance_root, projected_root
    real(real128) :: value(n), gradient32(n), gradient14(n), unused(n)
    real(real128) :: distance_sq, projected_sq, separation_sq
    real(real128), parameter :: coincident_tol_sq=(100*epsilon(1.0_real64))**2
    logical :: projected_far
#if defined(SSQMOMENTS16_APPLE_NEON) || defined(SSQMOMENTS16_LINUX_X86)
    real(real128) :: seed1(2), unused3(2), unused5(2), bounds(2), initial(2,3)
    real(real64) :: initial_hi(2,3), i1(24)
#endif

    distance_root = cmplx(real(z1, real128), abs(real(aimag(z1), real128)), kind=real128)
    projected_root = cmplx(real(z2, real128), abs(real(aimag(z2), real128)), kind=real128)
    ier = 0
    distance_sq=real(distance_root,real128)**2+aimag(distance_root)**2
    projected_sq=real(projected_root,real128)**2+aimag(projected_root)**2
    separation_sq=(real(distance_root,real128)-real(projected_root,real128))**2+ &
         (aimag(distance_root)-aimag(projected_root))**2

    if (separation_sq < coincident_tol_sq*max(one,distance_sq,projected_sq)) then
      ! Coincident factors give the single-root powers 3 and 5.
      call single_root_moments_r128(distance_root,n,unused,value,gradient32,.true.,compute_grad_moments)
      if (compute_grad_moments) gradient14 = gradient32
    else if (min(distance_sq,projected_sq) >= 1.5_real128**2) then
      call taylor_moments(distance_root,projected_root,1,2,value)
      if (compute_grad_moments) then
        call taylor_moments(distance_root,projected_root,3,2,gradient32)
        call taylor_moments(distance_root,projected_root,1,4,gradient14)
      end if
    else
      projected_far = projected_sq > 1.25_real128**2 .and. distance_sq <= 0.9_real128**2*projected_sq
      ! The closed forms use division by Im(z2). This real-root limit is unavailable.
      if (aimag(projected_root)==0 .and. (.not. projected_far .or. compute_grad_moments)) then
        ier = 3
        i12 = ieee_value(0.0_real64,ieee_quiet_nan)
        i32 = i12
        i14 = i12
        return
      end if
      if (projected_far) then
        call far_projected_moments(distance_root,projected_root,value,gradient32,gradient14,compute_grad_moments)
#if defined(SSQMOMENTS16_APPLE_NEON) || defined(SSQMOMENTS16_LINUX_X86)
      else if (.not.compute_grad_moments .and. n>=2 .and. n<=24 &
#ifdef SSQMOMENTS16_LINUX_X86
          .and. ssqmoments16_avx2_available() /= 0 &
#endif
          .and. max(distance_sq,projected_sq)<=1.21_real128 &
          .and. min(aimag(distance_root),aimag(projected_root))>=0.001_real128) then
        call single_root_moments_r128(distance_root,2_int64,seed1,unused3,unused5,.false.,.false.,bounds)
        initial(1,1:2)=seed1
        call i12_first_two(real(distance_root,real128),aimag(distance_root),projected_root,n,initial(2,1),initial(2,2))
        initial(:,3)=bounds
        initial_hi=real(initial,real64)
        call pair_moments_vector(n,[real(distance_root,real64),real(aimag(distance_root),real64), &
             real(projected_root,real64),real(aimag(projected_root),real64)], &
             initial_hi,real(initial-real(initial_hi,real128),real64),i1(:n),i12)
        i32=ieee_value(0.0_real64,ieee_quiet_nan)
        i14=i32
        return
#endif
      else
        call closed_form_moments(distance_root,projected_root,value,gradient32,gradient14,compute_grad_moments)
      end if
    end if

    i12 = real(value,real64)
    if (compute_grad_moments) then
      i32 = real(gradient32,real64)
      i14 = real(gradient14,real64)
    else
      i32 = ieee_value(0.0_real64,ieee_quiet_nan)
      i14 = i32
    end if
  end subroutine

  subroutine closed_form_moments(z,w,i12,i32,i14,compute_gradient)
    complex(real128), intent(in) :: z,w
    real(real128), intent(out) :: i12(:),i32(:),i14(:)
    logical, intent(in) :: compute_gradient
    real(real128) :: i1(size(i12)), unused3(size(i12)), unused5(size(i12))
    real(real128) :: i12_0, i12_1, first_moments(4), a, b
    integer(int64) :: n

    n = size(i12,kind=int64)
    a = real(z,real128)
    b = aimag(z)
    call single_root_moments_r128(z,n,i1,unused3,unused5,.false.,.false.)
    call i12_first_two(a,b,w,n,i12_0,i12_1)
    call forward_moments(w,i12_0,i12_1,i1,i12)
    if (.not. compute_gradient) return

    call i32_i14_first_two(a,b,w,i1(1),first_moments,need_i14=.true.)
    call forward_moments(z,first_moments(1),first_moments(2),i12,i32)
    call forward_moments(w,first_moments(3),first_moments(4),i12,i14)
  end subroutine

  subroutine far_projected_moments(z,w,i12,i32,i14,compute_gradient)
    complex(real128), intent(in) :: z,w
    real(real128), intent(out) :: i12(:),i32(:),i14(:)
    logical, intent(in) :: compute_gradient
    real(real128), allocatable :: i1(:), unused3(:), unused5(:), inv_sq(:), inv_fourth(:)
    real(real128) :: radius, radius_sq, p, first_moments(4)
    integer(int64) :: n, nwork, order2, order4, k, j

    n = size(i12,kind=int64)
    radius = abs(w)
    radius_sq = radius**2
    p = real(w,real128)
    order2 = 1
    do while ((order2+2)*radius**(-order2-2)>series_tol)
      order2=order2+1
    end do
    order4 = order2
    if (compute_gradient) order4 = 6*order2/5+5

    ! Taylor coefficients of |t-w|^-2. Squaring this series gives |t-w|^-4.
    allocate(inv_sq(0:order4))
    inv_sq(0) = 1/radius_sq
    inv_sq(1) = 2*p/radius_sq**2
    do j=2,order4
      inv_sq(j) = (2*p*inv_sq(j-1)-inv_sq(j-2))/radius_sq
    end do
    nwork = max(2_int64,n)+order4+1
    allocate(i1(nwork),unused3(nwork),unused5(nwork))
    call single_root_moments_r128(z,nwork,i1,unused3,unused5,.false.,.false.)
    do k=1,n
      i12(k) = sum(inv_sq(:order2)*i1(k:k+order2))
    end do
    if (.not. compute_gradient) return

    call i32_i14_first_two(real(z,real128),aimag(z),w,i1(1),first_moments,need_i14=.false.)
    call forward_moments(z,first_moments(1),first_moments(2),i12,i32)
    allocate(inv_fourth(0:order4))
    do j=0,order4
      inv_fourth(j) = sum(inv_sq(:j)*inv_sq(j:0:-1))
    end do
    do k=1,n
      i14(k) = sum(inv_fourth*i1(k:k+order4))
    end do
  end subroutine

  subroutine forward_moments(z,first_moment,second_moment,forcing,moments)
    complex(real128), intent(in) :: z
    real(real128), intent(in) :: first_moment,second_moment,forcing(:)
    real(real128), intent(out) :: moments(:)
    real(real128) :: twice_real, radius_sq
    integer :: k

    moments(1) = first_moment
    if (size(moments) < 2) return
    moments(2) = second_moment
    twice_real = 2*real(z,real128)
    radius_sq = real(z,real128)**2+aimag(z)**2
    do k=1,size(moments)-2
      moments(k+2) = twice_real*moments(k+1)-radius_sq*moments(k)+forcing(k)
    end do
  end subroutine

  ! The first two I12 moments follow from J = integral ds/((s-c)*sqrt(s^2+b^2)).
  subroutine i12_first_two(a,b,w,n,i12_0,i12_1)
    real(real128), intent(in) :: a,b
    complex(real128), intent(in) :: w
    integer(int64), intent(in) :: n
    real(real128), intent(out) :: i12_0,i12_1
    real(real128) :: center,sl,sr,rl,rr,ul,ur
    complex(real128) :: c,delta,j,delta_minus_c,kap,x,log_ratio,term,vl,vr,delta_sq
    complex(real128) :: left_argument,right_argument
    complex(real64) :: xl,xr,fl,fr
    integer :: k
    real(real64), parameter :: reciprocal_odd(10)=[(1.0_real64/(2*k+1),k=1,10)]
    logical :: reflect

    c = w-a
    delta_sq=(c-cmplx(0.0_real128,b,real128))*(c+cmplx(0.0_real128,b,real128))
    ! For u=s/(sqrt(s*s+b*b)+b), J=2*integral dv/(v*v-delta_sq), v=b+c*u.
    ! Nearby roots make delta_sq small. Expanding in delta_sq/v**2 gives J
    ! for the first two moments without a complex square root or logarithm.
    ! Restrict the series to short recurrences and keep Im(w) away from zero.
    if (n<=24 .and. b>=0.001_real128*(1+abs(a)) .and. abs(a)<=1.1_real128 .and. &
        real(delta_sq,real128)**2+aimag(delta_sq)**2<(b*b/100)**2) then
      sl=-1-a
      sr=1-a
      ul=sl/(sqrt(sl*sl+b*b)+b)
      ur=sr/(sqrt(sr*sr+b*b)+b)
      vl=b+c*ul
      vr=b+c*ur
      vl=conjg(vl)*(one/(real(vl,real128)**2+aimag(vl)**2))
      vr=conjg(vr)*(one/(real(vr,real128)**2+aimag(vr)**2))
      left_argument=delta_sq*vl*vl
      right_argument=delta_sq*vr*vr
      xl=cmplx(left_argument,kind=real64)
      xr=cmplx(right_argument,kind=real64)
      ! The primitive uses sum(x**k/(2*k+1)), where |x| < 0.011 at both endpoints.
      ! Keep its constant and linear terms in binary128.
      fl=0
      fr=0
      do k=10,2,-1
        fl=xl*(reciprocal_odd(k)+fl)
        fr=xr*(reciprocal_odd(k)+fr)
      end do
      j=2*((vl-vr)+vl*((one/3)*left_argument+cmplx(xl*fl,kind=real128)) &
                 -vr*((one/3)*right_argument+cmplx(xr*fr,kind=real128)))
      i12_0=aimag(j)/aimag(w)
      i12_1=real(j,real128)+real(w,real128)*i12_0
      return
    end if

    center = a
    delta = sqrt(c*c+b*b)
    reflect = a > 1
    if (reflect) then
      center = -a
      c = -conjg(c)
      delta = conjg(delta)
    end if
    sl = -1-center
    sr = 1-center
    rl = hypot(sl,b)
    rr = hypot(sr,b)
    if (abs(center) <= 1) then
      x = j_log_argument(sr,rr,b,c,delta)/j_log_argument(sl,rl,b,c,delta)
      j = cmplx(log(real(x,real128)**2+aimag(x)**2)/2,atan2(aimag(x),real(x,real128)),kind=real128)/delta
    else
      ! Factor J as kap * log(1+x)/x to avoid subtracting endpoint logs.
      delta_minus_c = delta-c
      if (real(delta,real128)*real(c,real128)+aimag(delta)*aimag(c) >= 0) delta_minus_c = b*b/(delta+c)
      kap = (2+((sr*sr-sl*sl)/(sr*rl+sl*rr)-2*(1/(sl+rl)+1/(sr+rr))*c/(rl+rr))*delta_minus_c) &
           /((sr+(1+delta/(rr+sr))*delta_minus_c)*(sl-c))
      x = delta*kap
      if (real(x,real128)**2+aimag(x)**2 < 0.25_real128) then
        log_ratio = 0
        term = 1
        do k=1,60
          log_ratio = log_ratio+term/k
          term = -x*term
        end do
      else
        log_ratio = log(1+x)/x
      end if
      j = kap*log_ratio
    end if
    if (reflect) j = -conjg(j)

    i12_0 = aimag(j)/aimag(w)
    i12_1 = real(j,real128)+real(w,real128)*i12_0
  end subroutine

  ! Stable forms of (s-c)/(b^2+c*s+delta*r) in the endpoint primitive for J.
  complex(real128) function j_log_argument(s,r,b,c,delta) result(argument)
    real(real128), intent(in) :: s,r,b
    complex(real128), intent(in) :: c,delta
    complex(real128) :: common,offset
    common = b*b+c*s
    offset = delta*r
    if (real(common,real128)*real(offset,real128)+aimag(common)*aimag(offset) >= 0) then
      argument = (s-c)/(common+offset)
    else
      argument = -(common-offset)/(b*b*(s-c))
    end if
  end function

  ! J, K and L integrate 1/((s-c)r), 1/((s-c)r^3), 1/((s-c)^2 r) respectively.
  subroutine complex_pole_integrals(a,b,c,j,k,l)
    real(real128), intent(in) :: a,b
    complex(real128), intent(in) :: c
    complex(real128), intent(out) :: j,k,l
    complex(real128) :: delta,left_boundary,right_boundary
    real(real128) :: sr,sl,rr,rl

    delta = sqrt(c*c+b*b)
    sr = 1-a
    sl = -1-a
    rr = hypot(sr,b)
    rl = hypot(sl,b)
    j = (log(j_log_argument(sr,rr,b,c,delta))-log(j_log_argument(sl,rl,b,c,delta)))/delta
    k = (j+(1/rr-1/rl)-(c/b**2)*(sr/rr-sl/rl))/delta**2
    right_boundary = -1/(sr-c)-(sr+c*rr/delta)/(b*b+c*sr+delta*rr)
    left_boundary = -1/(sl-c)-(sl+c*rl/delta)/(b*b+c*sl+delta*rl)
    l = -(c/delta**2)*j+(right_boundary-left_boundary)/delta
  end subroutine

  subroutine i32_i14_first_two(a,b,w,i10,s,need_i14)
    real(real128), intent(in) :: a,b,i10
    complex(real128), intent(in) :: w
    real(real128), intent(out) :: s(4)
    logical, intent(in) :: need_i14
    complex(real128) :: c,j,k,l
    real(real128) :: p,q,d0,rr,rl
    c=w-a
    p=real(w,real128); q=aimag(w)
    d0=abs(p)-1
    if(abs(a)>1.and.max(abs(c),b)<=0.5_real128*(abs(a)-1))then
      call cone_series(a,b,1.5_real128,c,one,s(1),s(2))
      if(need_i14)call cone_series(a,b,0.5_real128,c,2*one,s(3),s(4))
      return
    end if
    if(d0>0.and.max(hypot(a-p,b),q)<=0.5_real128*d0)then
      call cone_series(p,q,one,cmplx(a-p,b,kind=real128),1.5_real128,s(1),s(2))
      if(need_i14)call cone_series(p,q,2*one,cmplx(a-p,b,kind=real128),0.5_real128,s(3),s(4))
      return
    end if
    call complex_pole_integrals(a,b,c,j,k,l)
    s(1)=aimag(k)/q
    s(2)=real(k,real128)+p*s(1)
    if(.not.need_i14)return
    if(d0>0.and.q<=0.25_real128*d0)then
      call qseries_i14(a,b,p,q,i10,s(3),s(4))
      return
    end if
    rr=hypot(1-a,b); rl=hypot(-1-a,b)
    s(3)=(aimag(j)/q-real(l,real128))/(2*q*q)
    s(4)=p*s(3)-(1/(abs(1-w)**2*rr)-1/(abs(-1-w)**2*rl))/2-(s(2)-a*s(1))/2
  end subroutine

  subroutine cone_series(gamma,h,m,w,lambda,s0,s1)
    real(real128), intent(in) :: gamma,h,m,lambda
    complex(real128), intent(in) :: w
    real(real128), intent(out) :: s0,s1
    real(real128) :: sg,d,r01,mu,rho,eta,c(0:400),binom,term,scale0,scale1
    integer :: nj,nn,j,k,exponent,total_power
    sg=-sign(one,gamma)
    d=abs(gamma)-1; r01=d/(d+2)
    mu=0
    if(abs(w)>0)mu=sg*real(w,real128)/abs(w)
    rho=abs(w)/d; eta=(h/d)**2
    nj=1
    do while((nj+1)**(2*lambda)*rho**nj>series_tol.and.nj<400)
      nj=nj+1
    end do
    nn=1
    do while((nn+1)**m*eta**nn>series_tol.and.nn<400)
      nn=nn+1
    end do
    c(0)=1; c(1)=2*lambda*mu
    do j=2,nj
      c(j)=(2*(j+lambda-1)*mu*c(j-1)-(j+2*lambda-2)*c(j-2))/j
    end do
    total_power=nint(2*lambda+2*m)
    scale0=d**(1-total_power)
    scale1=sg*d*scale0
    s0=0; s1=0; binom=1
    do k=0,nn
      do j=0,nj
        exponent=total_power+j+2*k
        term=binom*c(j)*eta**k*rho**j
        s0=s0+term*scale0*(1-r01**(exponent-1))/(exponent-1)
        s1=s1+term*scale1*(1-r01**(exponent-2))/(exponent-2)
      end do
      binom=-binom*(m+k)/(k+1)
    end do
    s1=s1+gamma*s0
  end subroutine

  subroutine qseries_i14(a,b,p,q,i10,s0,s1)
    real(real128), intent(in) :: a,b,p,q,i10
    real(real128), intent(out) :: s0,s1
    real(real128), allocatable :: g(:)
    real(real128) :: d0,c,e2,rr,rl,coef
    complex(real128) :: jv,kv,lv
    integer :: nq,j,k
    d0=abs(p)-1
    nq=1
    do while((nq+1)*(q/d0)**(2*nq)>series_tol)
      nq=nq+1
    end do
    c=p-a; e2=c*c+b*b
    rr=hypot(1-a,b); rl=hypot(-1-a,b)
    allocate(g(0:5+2*nq))
    call complex_pole_integrals(a,b,cmplx(c,0.0_real128,kind=real128),jv,kv,lv)
    g(0)=i10; g(1)=real(jv,real128)
    do j=2,5+2*nq
      g(j)=((2-j)*g(j-2)+(3-2*j)*c*g(j-1)-(rr/(1-p)**(j-1)-rl/(-1-p)**(j-1)))/((j-1)*e2)
    end do
    s0=0; s1=0
    do j=0,nq
      k=4+2*j
      coef=(j+1)*(-q*q)**j
      s0=s0+coef*g(k)
      s1=s1+coef*(g(k-1)+p*g(k))
    end do
  end subroutine

  subroutine taylor_moments(z,w,p0,p1,result)
    complex(real128), intent(in) :: z,w
    integer, intent(in) :: p0,p1
    real(real128), intent(out) :: result(:)
    real(real128) :: q0(0:2),q1(0:2),poly(0:4),rhs_poly(0:3),h(0:128),rhs,lhs,scale
    integer :: i,j,k,degree
    q0=[one,-2*real(z,real128)/abs(z)**2,one/abs(z)**2]
    q1=[one,-2*real(w,real128)/abs(w)**2,one/abs(w)**2]
    poly=0; rhs_poly=0
    do j=0,2
      do i=0,2
        poly(i+j)=poly(i+j)+q0(i)*q1(j)
      end do
      do i=0,1
        rhs_poly(i+j)=rhs_poly(i+j)-(p0*q0(i+1)*q1(j)+p1*q1(i+1)*q0(j))*(i+1)/2
      end do
    end do
    h(0)=1
    do degree=1,128
      rhs=0; lhs=0
      do j=0,min(3,degree-1)
        rhs=rhs+rhs_poly(j)*h(degree-j-1)
      end do
      do j=1,min(4,degree-1)
        lhs=lhs+poly(j)*(degree-j)*h(degree-j)
      end do
      h(degree)=(rhs-lhs)/degree
    end do
    scale=1/(abs(z)**p0*abs(w)**p1)
    do k=0,size(result)-1
      result(k+1)=0
      do j=mod(k,2),128,2
        result(k+1)=result(k+1)+2*h(j)/(j+k+1)
      end do
      result(k+1)=scale*result(k+1)
    end do
  end subroutine
end submodule dual_root_moments
