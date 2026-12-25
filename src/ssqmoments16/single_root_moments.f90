! The moments of an edge integral with its singularity taken out. An edge's integrand 1/|gamma(t)-x|^p is nearly
! singular at the complex root z of |gamma(t)-x|^2 (rootfinder16). It is written as a smooth factor times 1/|t-z|^p, the
! smooth factor is interpolated at the edge's Gauss nodes, and what is left are integrals over [-1,1] in closed form.
! Three steps, for every order:
!   1. Moments      I_p(k) = integral t^k/|t-z|^p dt, p = 1,3,5,7: rsqrt_pow_integrals_r64, here. Closed forms start the
!                   recurrences in k. With a second root w, the root of the edge seen along the gauge vector,
!                   I12(k) = integral t^k/(|t-z| |t-w|^2) dt: dual_rsqrt_pow_integrals_r64, in dual_root_moments.f90.
!   2. Weights      The nodal weights w with sum_i w_i t_i^k = I(k): rsqrt_pow_integrals_apply_gl_transform_r64, in
!                   gl_transform.f90, with a matrix prepared once for the nodes.
!   3. Remainders   rsqrt_pow_remainder_moments_r64, here: with the weights of p = 1 used for the higher powers as well,
!                   the part of the first Taylor term that these miss.
! Order 16 loses many digits in the recurrences and the transform, and takes both with twice the digits. Orders 8 and 4
! are short enough for FP64 and take steps 1 to 3 in one routine; an order's own arguments pick its version of
! rsqrt_pow_remainder_moments_r64.
!
! The tuned kernels are tried first and return 0 when they did the work; the code here is what they compute, and runs
! where they decline. Translated from linequad's MATLAB single-root odd-power moments.
module line_ssq_moments
  use iso_fortran_env, only: real64, real128, int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_quiet_nan, ieee_value
  use iso_c_binding, only: c_int
  use ssqmoments16_kernels_mod, only: single_nearby, i1_recurrence, pair_moments, dual_nearby, dual_weights, &
       apply_gl, apply_gl_one
  use ssqmoments8_kernels_mod, only: remainder_gl8
  use ssqmoments4_kernels_mod, only: remainder_gl4
  implicit none
  private
  public :: rsqrt_pow_remainder_moments_r64, rsqrt_pow_exterior_remainder_r64
  public :: rsqrt_pow_integrals_r64, dual_rsqrt_pow_integrals_r64, dual_rsqrt_pow_weights_r64
  public :: rsqrt_pow_integrals_prepare_gl_transform_r64, rsqrt_pow_integrals_apply_gl_transform_r64
  public :: rsqrt_pow_integrals_apply_gl_transform_one_r64
  ! Not for callers: GNU Fortran drops a private routine that only a submodule calls.
  public :: single_root_moments_r128

  ! max_power selects I1 (1), I1/I3 (3), I1/I3/I5 (5), or with i7 given
  ! I1/I3/I5/I7 (7).
  ! The logical overload preserves existing compute_i5 calls.
  interface rsqrt_pow_integrals_r64
    module procedure rsqrt_pow_integrals_r64, rsqrt_pow_integrals_order_r64
  end interface
  interface rsqrt_pow_remainder_moments_r64
    module procedure rsqrt_pow_remainder_moments16_r64, rsqrt_pow_remainder_moments8_r64, rsqrt_pow_remainder_moments4_r64
  end interface

  interface
    ! The optional i1 receives the single-root I1 moments of z1, bit for bit
    ! those of rsqrt_pow_integrals_r64(z1,n,...,max_power=1). A nonzero I1
    ! status replaces a zero dual status.
    module subroutine dual_rsqrt_pow_integrals_r64(z1,z2,n,i12,i32,i14,ier,compute_grad_moments,i1)
      complex(real64), intent(in) :: z1,z2
      integer(int64), intent(in) :: n
      real(real64), intent(out) :: i12(n),i32(n),i14(n)
      integer(int64), intent(out) :: ier
      logical, intent(in) :: compute_grad_moments
      real(real64), optional, intent(out) :: i1(n)
    end subroutine
    ! Prepare once for the Gauss-Legendre nodes t, as hi+lo parts of the
    ! inverse transposed Vandermonde matrix, computed in binary128.
    module subroutine rsqrt_pow_integrals_prepare_gl_transform_r64(n,t,hi,lo)
      integer(int64), intent(in) :: n
      real(real64), intent(in) :: t(n)
      real(real64), intent(out) :: hi(n,n),lo(n,n)
    end subroutine
    ! Replace two columns of moments by their nodal weights, in place.
    module subroutine rsqrt_pow_integrals_apply_gl_transform_r64(n,hi,lo,moments)
      integer(int64), intent(in) :: n
      real(real64), intent(in) :: hi(n,n),lo(n,n)
      real(real64), intent(inout) :: moments(n,2)
    end subroutine
    ! The nodal weights of I12 for count <= 4 targets. Column j belongs to the
    ! roots z(j), w(j).
    module subroutine dual_rsqrt_pow_weights_r64(count,z,w,n,hi,lo,weights,ier)
      integer(int64), intent(in) :: count,n
      complex(real64), intent(in) :: z(count),w(count)
      real(real64), intent(in) :: hi(n,n),lo(n,n)
      real(real64), intent(out) :: weights(n,count)
      integer(int64), intent(out) :: ier
    end subroutine
    ! One column, with the same compensation and ordering as the paired transform.
    module subroutine rsqrt_pow_integrals_apply_gl_transform_one_r64(n,hi,lo,moments)
      integer(int64), intent(in) :: n
      real(real64), intent(in) :: hi(n,n),lo(n,n)
      real(real64), intent(inout) :: moments(n)
    end subroutine
  end interface

contains

  ! Real exterior root a. For p=2*l+1 return the integral minus the w1
  ! sum of y**j / |t-a|**p, j=0..p-2, with y=(t-a)/delta. These are
  ! the Taylor terms left by l divisions by (t-a)**2. On the interval
  ! |y| runs from 1 to 1+2/delta and its sign is constant.
  subroutine rsqrt_pow_exterior_remainder_r64(a,n,tgl,w1,moments,ier)
    real(real64), intent(in) :: a
    integer(int64), intent(in) :: n
    real(real64), intent(in) :: tgl(n),w1(n)
    real(real64), intent(out) :: moments(0:,:)
    integer(int64), intent(out) :: ier
    real(real64) :: delta,sgn,yabs(n),term
    integer :: l,p,j,q,depth

    ier=1
    depth=size(moments,2)
    if(n<1.or.depth<1.or.size(moments,1)<2*depth.or..not.ieee_is_finite(a))return
    ier=2
    if(abs(a)<=1)return
    delta=abs(a)-1
    sgn=-sign(1._real64,a)
    yabs=abs((tgl-a)/delta)
    moments=0
    do l=1,depth
      p=2*l+1
      do j=0,p-2
        q=p-j-1
        term=(1-(delta/(2+delta))**q)/q
        term=term-sum(w1*yabs**(j-p))/delta
        moments(j,l)=sgn**j*delta**(1-p)*term
      end do
    end do
    ier=merge(0,3,all(ieee_is_finite(moments)))
  end subroutine rsqrt_pow_exterior_remainder_r64

  ! Single nonreal root z=a+i*b on the reference interval [-1,1].
  ! w1(k) = rho(tgl(k)) * integral ell_k(t)/rho(t) dt, rho(t)=abs(t-z).
  ! For f_j(t)=(t-conjg(z))/rho(t)**(2j+1), return
  ! correction(j) = K_(2j+1) = integral f_j(t) dt - sum_k w1(k)*f_j(tgl(k)).
  ! Request [K3], [K3,K5], ... by the length of correction. The caller applies
  ! aimag(K_p*v)/b to each affine coefficient v, retaining the sign of b.
  ! ier=1 invalid input, 2 real root, 3 range error.
  subroutine rsqrt_pow_remainder_moments16_r64(z,n,tgl,w1,correction,ier)
    complex(real64), intent(in) :: z
    integer(int64), intent(in) :: n
    real(real64), intent(in) :: tgl(n),w1(n)
    complex(real64), intent(out) :: correction(:)
    integer(int64), intent(out) :: ier
    real(real64) :: a,b,x(2),rho(2),power(2),invq(2),ratio(2),tail(2),poly(2)
    real(real64) :: re,im,d,inv,inv2,nan_value
    real(real64) :: weight,unit_re,unit_im
    integer(int64) :: k
    integer :: j,l,m
    logical :: outside

    nan_value=ieee_value(0.0_real64,ieee_quiet_nan)
    correction=cmplx(nan_value,nan_value,real64)
    m=size(correction)
    a=real(z,real64)
    b=aimag(z)
    ier=1
    if(n<1.or.m<1.or..not.ieee_is_finite(a).or..not.ieee_is_finite(b))return
    ier=2
    if(b==0)return

    x=[-1,1]-a
    rho=hypot(x,b)
    power=1/rho
    invq=0
    if(m>1)invq=power**2
    outside=abs(a)>1
    if(outside)then
      tail=b/(rho+abs(x))
      ratio=tail**2
    end if
    im=0
    do j=1,m
      ! power = rho**(1-2*j). Integrate x/rho**(2*j+1) directly.
      if(j>1)power=power*invq
      re=(power(1)-power(2))/(2*j-1)
      if(outside)then
        ! Same-sign endpoints. Integrate the tail from abs(x)/rho to 1
        ! of (1-y*y)**(j-1), cancelling the common constant analytically.
        ! After scaling, successive terms have ratio (j-l)/(j+l)*ratio.
        poly=1
        do l=j-1,1,-1
          poly=1+poly*ratio*real(j-l,real64)/(j+l)
        end do
        poly=poly*tail*power/j
        im=sign(1.0_real64,a)*(poly(2)-poly(1))
      else
        ! Reduction of b*integral rho**(-2*j-1) by parts. The endpoint
        ! difference and the lower power contribute with the same sign.
        im=((x(2)*power(2)-x(1)*power(1))+(2*j-2)*im/b)/b/(2*j-1)
      end if
      correction(j)=cmplx(re,im,real64)
    end do

    ! Subtract all nodal contributions in one pass, with one sqrt per node.
    ier=1
    do k=1,n
      if(.not.ieee_is_finite(tgl(k)).or..not.ieee_is_finite(w1(k)))then
        correction=cmplx(nan_value,nan_value,real64)
        return
      end if
      d=tgl(k)-a
      inv=1/sqrt(d*d+b*b)
      inv2=inv*inv
      unit_re=d*inv
      unit_im=b*inv
      weight=w1(k)
      do j=1,m
        weight=weight*inv2
        correction(j)=correction(j)-cmplx(unit_re*weight,unit_im*weight,real64)
      end do
    end do
    ier=3
    if(.not.all(ieee_is_finite(real(correction,real64))))return
    if(.not.all(ieee_is_finite(aimag(correction))))return
    ier=0
  end subroutine rsqrt_pow_remainder_moments16_r64

  subroutine rsqrt_pow_integrals_r64(z1,n,i1,i3,i5,ier,compute_i5)
    complex(real64), intent(in) :: z1
    integer(int64), intent(in) :: n
    real(real64), intent(out) :: i1(n),i3(n),i5(n)
    integer(int64), intent(out) :: ier
    logical, intent(in) :: compute_i5

    call rsqrt_pow_integrals_order_r64(z1,n,i1,i3,i5,ier,merge(5,3,compute_i5))
  end subroutine

  subroutine rsqrt_pow_integrals_order_r64(z1,n,i1,i3,i5,ier,max_power,i7)
    complex(real64), intent(in) :: z1
    integer(int64), intent(in) :: n
    real(real64), intent(out) :: i1(n),i3(n),i5(n)
    integer(int64), intent(out) :: ier
    integer, intent(in) :: max_power
    real(real64), intent(out), optional :: i7(n)
    logical :: compute_i3,compute_i5
    real(real64) :: zr,zi,nan_value
    real(real128) :: seed1(2), seed3(2), unused5(2), bounds(2), initial(2,3)
    real(real64) :: initial_hi(2,3)
    integer(c_int) :: declined

    nan_value=ieee_value(0.0_real64,ieee_quiet_nan)
    i1=nan_value; i3=nan_value; i5=nan_value
    if(present(i7))i7=nan_value
    ier=1
    if(max_power/=1.and.max_power/=3.and.max_power/=5.and.max_power/=7)return
    if(max_power==7.and..not.present(i7))return
    compute_i3=max_power>=3
    compute_i5=max_power>=5
    zr=real(z1,real64); zi=abs(aimag(z1))
    if(n<1.or..not.ieee_is_finite(zr).or..not.ieee_is_finite(zi))return
    ier=2
    if(zi==0.and.abs(zr)<=1)return

    if(single_nearby(n,zr,zi,i1,i3,i5,int(max_power,c_int),i7)==0)then
      ier=0
      return
    end if
    ! Where single_nearby declines a root near the symmetry axis, binary128
    ! seeds start the same recurrence for I1 and I3. I5 and I7 there keep the
    ! binary128 path.
    if (.not.compute_i5 .and. n>=2 .and. n<=24 .and. abs(zr)<=1.1_real64 &
        .and. zi>=0.001_real64 .and. zi<=0.5_real64) then
      call single_root_moments_r128(cmplx(z1,kind=real128),2_int64,seed1,seed3,unused5,compute_i3,.false.,bounds)
      initial=0
      initial(1,1:2)=seed1
      if(compute_i3)initial(2,1:2)=seed3
      initial(:,3)=bounds
      initial_hi=real(initial,real64)
      if(compute_i3)then
        declined=pair_moments(n,[zr,zi,zr,zi],initial_hi,real(initial-real(initial_hi,real128),real64),i1,i3)
      else
        declined=i1_recurrence(n,zr,zi,initial_hi,real(initial-real(initial_hi,real128),real64),i1)
      end if
      if(declined==0)then
        ier=0
        return
      end if
    end if
    if(max_power==7)then
      call rsqrt_pow_integrals_order_fallback_r64(z1,n,i1,i3,i5,ier,compute_i3,compute_i5,i7)
    else
      call rsqrt_pow_integrals_order_fallback_r64(z1,n,i1,i3,i5,ier,compute_i3,compute_i5)
    end if
  end subroutine

  ! The binary128 path, kept apart so the vector path allocates no
  ! automatic binary128 arrays.
  subroutine rsqrt_pow_integrals_order_fallback_r64(z1,n,i1,i3,i5,ier,compute_i3,compute_i5,i7)
    complex(real64), intent(in) :: z1
    integer(int64), intent(in) :: n
    real(real64), intent(inout) :: i1(n),i3(n),i5(n)
    integer(int64), intent(out) :: ier
    logical, intent(in) :: compute_i3,compute_i5
    real(real64), intent(inout), optional :: i7(n)
    real(real128) :: m1(n),m3(n),m5(n),m7(n)

    if(present(i7))then
      call single_root_moments_r128(cmplx(z1,kind=real128),n,m1,m3,m5,compute_i3,compute_i5,m7=m7)
    else
      call single_root_moments_r128(cmplx(z1,kind=real128),n,m1,m3,m5,compute_i3,compute_i5)
    end if
    i1=real(m1,real64)
    if(compute_i3)i3=real(m3,real64)
    ier=3
    if(.not.all(ieee_is_finite(i1)))return
    if(compute_i3)then
      if(.not.all(ieee_is_finite(i3)))return
    end if
    ier=0
    if(.not.compute_i5)return
    i5=real(m5,real64)
    if(.not.all(ieee_is_finite(i5)))ier=3
    if(.not.present(i7))return
    i7=real(m7,real64)
    if(.not.all(ieee_is_finite(i7)))ier=3
  end subroutine

  ! m7, given with compute_i5, receives I7.
  subroutine single_root_moments_r128(z1,n,m1,m3,m5,compute_i3,compute_i5,endpoint_terms,m7)
    complex(real128), intent(in) :: z1
    integer(int64), intent(in) :: n
    real(real128), intent(out) :: m1(n),m3(n),m5(n)
    logical, intent(in) :: compute_i3,compute_i5
    real(real128), optional, intent(out) :: endpoint_terms(2),m7(n)
    real(real128) :: zr,zi,b,c,d,u1,u2,arg1,arg2,w,x
    real(real128) :: endpoints(2),fs(2),bounds(0:1)
    integer :: degree
    ! Tabulate the monomial recurrence factors through degree 23.
    real(real128), parameter :: inverse_degree(23)=[(1.0_real128/degree,degree=1,23)]
    real(real128), parameter :: linear_factor(23)=[((2*degree-1)*inverse_degree(degree),degree=1,23)]
    real(real128), parameter :: quadratic_factor(23)=[((degree-1)*inverse_degree(degree),degree=1,23)]
    integer(int64) :: last_tabulated
    integer(int64) :: k
    logical :: outside_interval

    zr=real(z1,real128); zi=abs(aimag(z1))
    b=-2*zr
    d=zi*zi
    c=zr*zr+d
    u1=sqrt((1+zr)**2+d)
    u2=sqrt((1-zr)**2+d)

    arg2=1+abs(zr)+max(u1,u2)
    x=1-abs(zr)
    ! Rationalize the near endpoint to avoid subtracting two nearly equal values.
    if(x>0)then
      arg1=d/(min(u1,u2)+x)
    else
      arg1=min(u1,u2)-x
    end if
    m1(1)=log(arg2/arg1)
    bounds=[u2-u1,u2+u1]
    if(present(endpoint_terms)) endpoint_terms=bounds
    if(n>1)m1(2)=bounds(0)+zr*m1(1)
    last_tabulated=min(n-1,23_int64)
    do k=2,last_tabulated
      m1(k+1)=bounds(mod(k+1,2))*inverse_degree(k)+linear_factor(k)*zr*m1(k)-quadratic_factor(k)*c*m1(k-1)
    end do
    do k=max(2_int64,last_tabulated+1),n-1
      m1(k+1)=(bounds(mod(k+1,2))+(2*k-1)*zr*m1(k)-(k-1)*c*m1(k-1))/k
    end do

    if(.not.compute_i3)return

    w=min(abs(1+zr),abs(1-zr))
    outside_interval=abs(zr)>1
    if(outside_interval)then
      ! Beyond an end the two endpoint terms below cancel. Their sum is
      ! exactly this quotient, whose denominator adds terms of one sign; it
      ! replaces the MATLAB source's series.
      m3(1)=4*zr/(u1*u2*((1+zr)*u2-(1-zr)*u1))
    else
      m3(1)=(b+2)/(2*d*u2)-(b-2)/(2*d*u1)
    end if
    if(n>1)m3(2)=1/u1-1/u2-b/2*m3(1)
    do k=2,n-1
      m3(k+1)=m1(k-1)-b*m3(k)-c*m3(k-1)
    end do
    if(.not.compute_i5)return

    if(outside_interval)then
      ! Beyond an end the two endpoint terms below cancel, as for I3. From a
      ! point s beyond Re z1, with u its distance to z1, the tail integral of
      ! 1/|t-z1|^5 is (2u+s)/(3u^3(u+s)^2), all terms of one sign. I5(0) is
      ! the tail from the near end less the tail from the far end; it
      ! replaces the MATLAB source's series.
      endpoints=[w,w+2]
      fs=[min(u1,u2),max(u1,u2)]
      fs=(2*fs+endpoints)/(3*fs**3*(fs+endpoints)**2)
      m5(1)=fs(1)-fs(2)
    else
      m5(1)=(2+b)/(6*d*u2**3)-(-2+b)/(6*d*u1**3)+2/(3*d)*m3(1)
    end if
    if(n>1)m5(2)=1/(3*u1**3)-1/(3*u2**3)-b/2*m5(1)
    do k=2,n-1
      m5(k+1)=m3(k-1)-b*m5(k)-c*m5(k-1)
    end do
    if(.not.present(m7))return

    ! I7 follows I5 in every step: s/(5 zi^2 u^5) between the ends plus
    ! 4/(5 zi^2) I5(0) over the interval, and beyond an end the tails
    ! (3(u+s)^2+3u(u+s)+2u^2)/(15u^5(u+s)^3) of 1/|t-z1|^7.
    if(outside_interval)then
      fs=[min(u1,u2),max(u1,u2)]
      fs=(3*(fs+endpoints)**2+3*fs*(fs+endpoints)+2*fs**2)/(15*fs**5*(fs+endpoints)**3)
      m7(1)=fs(1)-fs(2)
    else
      m7(1)=(2+b)/(10*d*u2**5)-(-2+b)/(10*d*u1**5)+4/(5*d)*m5(1)
    end if
    if(n>1)m7(2)=1/(5*u1**5)-1/(5*u2**5)-b/2*m7(1)
    do k=2,n-1
      m7(k+1)=m5(k-1)-b*m7(k)-c*m7(k-1)
    end do
  end subroutine

  subroutine rsqrt_pow_remainder_moments8_r64(n,z,tgl,transform_hi,w1,correction,correction5,weights)
    ! For the roots z = a+ib, b > 0, w1(j,i) is |tgl(j)-z(i)| times the weight
    ! lambda_j of 1/|t-z(i)| at the Gauss nodes tgl, and correction(i) the
    ! first remainder of rsqrt_pow_remainder_moments_r64,
    !   int (t-conj(z))/|t-z|^3 dt - sum_j lambda_j (tgl_j-conj(z))/|tgl_j-z|^2.
    ! weights(:,i) are the lambda_j themselves.
    ! With correction, correction5(i) is the second, with |t-z|^5 and |tgl_j-z|^4.
    ! transform_hi comes from rsqrt_pow_integrals_prepare_gl_transform_r64.
    ! The moments of t^k/|t-z| run upward in k, which amplifies rounding like
    ! rho^k, rho the Bernstein ellipse of z. For order 8 and rho < 5 that leaves
    ! 1e-11 in the last moment, which only meets the seventh power.
    integer(int64), intent(in) :: n
    complex(real64), intent(in) :: z(n)
    real(real64), intent(in) :: tgl(8),transform_hi(8,8)
    real(real64), intent(out) :: w1(8,n)
    complex(real64), intent(out), optional :: correction(n),correction5(n)
    real(real64), intent(out), optional :: weights(8,n)
    real(real64) :: a,b,u(2),r(2),s(2),m(0:7),lambda(8),q(8),im,im5,tail(2)
    integer(int64) :: i
    integer :: k

    if (remainder_gl8(n,z,tgl,transform_hi,w1,correction,correction5,weights)==0) return
    do i=1,n
      a=real(z(i),real64)
      b=aimag(z(i))
      ! From the first end and to the second.
      u=[1+a,1-a]
      r=sqrt(u**2+b**2)
      s=r+abs(u)
      if (u(1)<0) then
        m(0)=log(s(2)/s(1))
      else if (u(2)<0) then
        m(0)=log(s(1)/s(2))
      else
        m(0)=log(s(1)*s(2)/b**2)
      end if
      m(1)=r(2)-r(1)+a*m(0)
      do k=2,7
        m(k)=(r(2)+(-1)**k*r(1)+(2*k-1)*a*m(k-1)-(k-1)*(a*a+b*b)*m(k-2))/k
      end do
      lambda=matmul(transform_hi,m)
      q=(tgl-a)**2+b**2
      w1(:,i)=lambda*sqrt(q)
      if (present(weights)) weights(:,i)=lambda
      if (.not.present(correction)) cycle
      if (minval(u)<0) then
        im=-4*a/(r(1)*r(2)*(u(2)*r(1)-u(1)*r(2)))
        ! From each end to infinity, away from the root.
        tail=(2*r+abs(u))/(3*r**3*s**2)
        im5=abs(tail(1)-tail(2))
      else
        im=(u(2)*r(1)+u(1)*r(2))/(r(1)*r(2)*b**2)
        im5=(sum(u/r**3)+2*im)/(3*b**2)
      end if
      correction(i)=cmplx((r(2)-r(1))/(r(1)*r(2))-sum(lambda*(tgl-a)/q),b*(im-sum(lambda/q)),real64)
      if (present(correction5)) correction5(i)=cmplx((1/r(1)**3-1/r(2)**3)/3-sum(lambda*(tgl-a)/q**2), &
           b*(im5-sum(lambda/q**2)),real64)
    end do
  end subroutine

  subroutine rsqrt_pow_remainder_moments4_r64(nquad,n,z,tgl,transform_hi,transform_lo,depth,w1,correction)
    ! For the nonreal roots z = a+ib, w1(j,i) is |tgl(j)-z(i)| times the weight
    ! lambda_j of 1/|t-z(i)| at the nquad = 4 or 5 Gauss nodes tgl, and
    ! correction(k,i), k <= depth, the remainder K_(2k+1) of
    ! rsqrt_pow_remainder_moments_r64,
    !   int (t-conj(z))/|t-z|^(2k+1) dt - sum_j lambda_j (tgl_j-conj(z))/|tgl_j-z|^(2k).
    ! The transform comes from rsqrt_pow_integrals_prepare_gl_transform_r64. The
    ! tuned kernel keeps about 1e-13 in FP64; if it leaves a root, all take the
    ! general routines.
    integer(int64), intent(in) :: nquad,n,depth
    complex(real64), intent(in) :: z(n)
    real(real64), intent(in) :: tgl(nquad),transform_hi(nquad,nquad),transform_lo(nquad,nquad)
    real(real64), intent(out) :: w1(nquad,n)
    complex(real64), intent(out) :: correction(depth,n)
    integer(int64) :: i,status

    if (n<1) return
    if (remainder_gl4(nquad,n,z,tgl,transform_hi,transform_lo,depth,w1,correction)==0) return
    do i=1,n
      call weights(nquad,tgl,transform_hi,transform_lo,w1(:,i))
      if (depth<1) cycle
      call rsqrt_pow_remainder_moments_r64(z(i),nquad,tgl,w1(:,i),correction(:,i),status)
      if (status/=0) error stop 'rsqrt_pow_remainder_moments4_r64: remainder'
    end do

  contains

    subroutine weights(k,t,hi,lo,w)
      integer(int64), intent(in) :: k
      real(real64), intent(in) :: t(k),hi(k,k),lo(k,k)
      real(real64), intent(out) :: w(k)
      real(real64) :: unused3(k),unused5(k)
      call rsqrt_pow_integrals_r64(z(i),k,w,unused3,unused5,status,1)
      if (status/=0) error stop 'rsqrt_pow_remainder_moments4_r64: moments'
      call rsqrt_pow_integrals_apply_gl_transform_one_r64(k,hi,lo,w)
      w=w*abs(t-z(i))
    end subroutine
  end subroutine
end module line_ssq_moments
