! Nodal weights of an edge for the integrals of a smooth f times the derivatives of 1/R, with r = y(t)-x and R = |r|. The
! derivatives of the layer potentials need, component by component,
!
!     int f r/R^3 dt ,   int f (3 r r^T/R^5 - I/R^3) dt ,
!
! and the Stokes layers also int f r r^T/R^3, int f r (r.a)/R^3 and int f r r^T (r.a)/R^5, a the target's normal. The
! steps, for every order:
!   1. Nodal      weff_3 and weff_5 of line3_weights.f90 times the components of r at the nodes. Near a target the edge
!                 has weights of 1/R only (rfc = 4), and they stand in for the higher powers.
!   2. Remainder  What those miss there comes from the root z of R^2 = 0 beside the edge. The numerator, r and its
!                 tangent are interpolated to z from the nodes, and line3_weights.f90's correction holds the integrals
!                 of (t-conj(z))/|t-z|^3 and, for 1/R^5, of (t-conj(z))/|t-z|^5 that go with them.
! Order 16 has its versions here, with the solid angle's derivatives from the same edges. Order 8's are the vector C of
! portable/edge_weights8.c, on every platform. An order's own arguments pick its version.
module linepot_lap3d_edge_weights_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int
  use linepot16_kernels_mod, only: linepot16_line_nodal_r64
  use linepot8_kernels_mod, only: linepot8_lap3ddlpn_edge_weights_r64, &
       linepot_lap3ddlpnn_edge_weights_r64 => linepot8_lap3ddlpnn_edge_weights_r64, &
       linepot_sto3ddlp_edge_weights_r64 => linepot8_sto3ddlp_edge_weights_r64, &
       linepot_sto3dslpn_edge_weights_r64 => linepot8_sto3dslpn_edge_weights_r64, &
       linepot_sto3ddlpn_edge_weights_r64 => linepot8_sto3ddlpn_edge_weights_r64
  implicit none
  private
  public :: linepot_lap3ddlpn_edge_weights_r64, linepot_lap3ddlpnn_edge_weights_r64, linepot_lap3ddlp_line_weights_r64
  public :: linepot8_lap3ddlpn_edge_weights_r64  ! for a caller with flat arrays, which the shared name cannot match
  public :: linepot_sto3ddlp_edge_weights_r64, linepot_sto3dslpn_edge_weights_r64, linepot_sto3ddlpn_edge_weights_r64

  integer(int64), parameter :: gl=16
  integer, parameter :: hrow(6)=[1,1,1,2,2,3], hcol(6)=[1,2,3,2,3,3]

  interface linepot_lap3ddlpn_edge_weights_r64
    procedure linepot16_lap3ddlpn_edge_weights_r64, linepot8_lap3ddlpn_edge_weights_r64
  end interface

contains

  ! Weights for the derivatives of the DLP line integral of R/|r|, where R is
  ! a harmonic polynomial in the target (qa_lap3ddlp_line_derivatives_r64).
  ! order=1 gives columns 1/|r| and its gradient, order=2 also the Hessian.
  ! r is in the local frame. swap marks the edges whose w1 integrates every
  ! power, as in linepot16_lap3ddlpn_edge_weights_r64. Their remainders use
  ! the same affine divisions, one power lower for each order. With order=2,
  ! swap must include the real roots beyond an endpoint.
  subroutine linepot_lap3ddlp_line_weights_r64(m,order,tx,edge,local_deriv,rot,alpha,t,lambda,swap,root,correction, &
                                                 w1,w3,w5,w,gradomega,hessomega,info)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer(int64), intent(in) :: m
    integer, intent(in) :: order
    real(r64), intent(in) :: tx(3,m), local_deriv(3,3*gl), rot(3,3), alpha, t(gl), lambda(gl)
    real(r64), contiguous, intent(in) :: edge(:,:,:)
    logical, intent(in) :: swap(3,m)
    complex(r64), intent(in) :: root(3,m), correction(order,3,m)
    real(r64), intent(in) :: w1(gl,3,m), w3(gl,3,m), w5(gl,3,m)
    real(r64), intent(out) :: w(3*gl,6*order-2,m), gradomega(3,m), hessomega(6,m)
    integer, intent(out) :: info
    integer(int64) :: j
    integer :: e, h, k, l, c, u, v, anchor
    ! The 1/|r|^5 division loses roundoff/beta as the conjugate roots meet beyond
    ! an endpoint. The real expansion there errs by (beta/distance)**2.
    real(r64), parameter :: real_limit=3.e-6_r64
    real(r64) :: x(3,gl), a(3), b(3), aa, bb, beta
    complex(r64) :: z, iz(gl), ell(gl), de(gl), rz(3), dz(3), rp(3), dp(3), hz, hp
    complex(r64) :: cross(3), dcross(3), k3, k5(0:1), p0, p1

    gradomega=0
    hessomega=0
    do j=1,m
      do e=1,3
        h=(e-1)*int(gl)
        info=linepot16_line_nodal_r64(tx(:,j),edge(:,:gl,e),local_deriv(:,h+1:h+gl),rot,alpha,int(order,c_int), &
             merge(1_c_int,0_c_int,swap(e,j)),w1(:,e,j),w3(:,e,j),w5(:,e,j),3*gl,w(h+1,1,j),gradomega(:,j),hessomega(:,j))
        if (info/=0) return
        if (.not.swap(e,j)) cycle

        ! Interpolate r, its tangent and H=R^2/|t-z|^2 separately at the root.
        info=-1
        z=root(e,j)
        beta=aimag(z)
        x=edge(:,:gl,e)-spread(tx(:,j),2,int(gl))
        if (order==2.and.abs(beta)<=real_limit*(abs(real(z,r64))-1)) then
          call line_exterior_remainder(real(z,r64),t,w1(:,e,j),alpha*matmul(rot,x),local_deriv(:,h+1:h+gl), &
               w(h+1:h+gl,2:10,j),gradomega(:,j),hessomega(:,j),info)
          if (info/=0) return
          cycle
        end if
        iz=(conjg(z)-t)/((real(z,r64)-t)**2+beta**2)
        ell=lambda*iz
        anchor=maxloc(abs(ell),dim=1)
        ell=ell/sum(ell)
        rz=0
        dz=0
        hz=0
        do k=1,gl
          rz=rz+ell(k)*x(:,k)
          dz=dz+ell(k)*local_deriv(:,h+k)
          hz=hz+ell(k)*(sum(x(:,k)**2)/((real(z,r64)-t(k))**2+beta**2))
        end do
        ! Restore r(z).r(z)=0 before forming products.
        a=real(rz,r64)
        b=aimag(rz)
        bb=sum(b*b)
        if (.not.(bb>0.and.real(hz,r64)>0)) return
        a=a-b*(sum(a*b)/bb)
        aa=sum(a*a)
        if (.not.(aa>0.and.ieee_is_finite(aa))) return
        info=0
        hz=hz*alpha**2
        rz=alpha*matmul(rot,cmplx(a*sqrt(bb/aa),b,r64))
        cross=wedge(rz,dz)
        k3=correction(1,e,j)/(beta*hz*sqrt(hz))
        gradomega(:,j)=gradomega(:,j)+aimag(k3*cross)
        do c=1,3
          w(h+1:h+gl,1+c,j)=w(h+1:h+gl,1+c,j)+aimag((k3*rz(c))*ell)
        end do
        if (order==1) cycle

        ! The 1/|r|^5 remainder also needs one derivative along the edge.
        ! Sum ell'_k = 0. Anchor all derivatives near z to avoid cancellation.
        de=ell*(sum(ell*iz)-iz)
        de(anchor)=0
        de(anchor)=-sum(de)
        rp=0
        dp=0
        hp=0
        aa=sum(x(:,anchor)**2)/((real(z,r64)-t(anchor))**2+beta**2)
        do k=1,gl
          rp=rp+de(k)*(x(:,k)-x(:,anchor))
          dp=dp+de(k)*(local_deriv(:,h+k)-local_deriv(:,h+anchor))
          hp=hp+de(k)*(sum(x(:,k)**2)/((real(z,r64)-t(k))**2+beta**2)-aa)
        end do
        rp=alpha*matmul(rot,rp)
        hp=hp*alpha**2
        dcross=wedge(rp,dz)+wedge(rz,dp)
        k5(1)=correction(1,e,j)/cmplx(0._r64,2*beta,r64)
        k5(0)=correction(2,e,j)-aimag(k5(1))/beta-2.5_r64*(hp/hz)*k5(1)
        k5=3*k5/(beta*hz**2*sqrt(hz))
        do l=1,6
          u=hrow(l)
          v=hcol(l)
          p0=rz(u)*rz(v)
          p1=rp(u)*rz(v)+rz(u)*rp(v)
          hessomega(l,j)=hessomega(l,j)+aimag(k5(0)*(rz(u)*cross(v)+rz(v)*cross(u)) &
               +k5(1)*(rp(u)*cross(v)+rp(v)*cross(u)+rz(u)*dcross(v)+rz(v)*dcross(u)))/2
          p1=k5(0)*p0+k5(1)*p1
          if (u==v) p1=p1-k3
          p0=k5(1)*p0
          w(h+1:h+gl,4+l,j)=w(h+1:h+gl,4+l,j)+aimag(p1*ell+p0*de)
        end do
      end do
    end do
    info=0
  contains
    pure function wedge(u,v) result(w)
      complex(r64), intent(in) :: u(3),v(3)
      complex(r64) :: w(3)
      w=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
    end function wedge
  end subroutine linepot_lap3ddlp_line_weights_r64

  ! Exterior root a, taken as real. Expand about a in y=(t-a)/delta and integrate
  ! the terms that remain above 1/|t-a| after one or two divisions by (t-a)^2.
  ! w1 integrates the rest, so only these terms enter. H=R^2/(t-a)^2 holds at
  ! the nodes also when the root has a small imaginary part.
  subroutine line_exterior_remainder(a,t,w1,r,d,w,gradomega,hessomega,info)
    use line_ssq_moments, only: rsqrt_pow_exterior_remainder_r64
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    real(r64), intent(in) :: a,t(gl),w1(gl),r(3,gl),d(3,gl)
    real(r64), intent(inout) :: w(gl,9),gradomega(3),hessomega(6)
    integer, intent(out) :: info
    integer, parameter :: top=3
    real(r64) :: delta,c0,c1,ell(0:top,gl),hk(gl),h(0:top),exponent,invh(0:top),moments(0:top,2),weight(0:top,2)
    real(r64) :: x(3,0:top),v(3,0:top),c(3,0:top)
    integer(int64) :: ier
    integer :: anchor,j,k,l,n,q,p,u

    info=-1
    call rsqrt_pow_exterior_remainder_r64(a,gl,t,w1,moments,ier)
    if (ier/=0) return

    ! Expand each GL cardinal polynomial in y. Recover the nearest one by
    ! partition of unity.
    delta=abs(a)-1
    anchor=minloc(abs(t-a),dim=1)
    ell=0
    ell(0,anchor)=1
    do k=1,gl
      if (k==anchor) cycle
      ell(0,k)=1
      do j=1,gl
        if (j==k) cycle
        c0=(a-t(j))/(t(k)-t(j))
        c1=delta/(t(k)-t(j))
        ell(1:top,k)=c0*ell(1:top,k)+c1*ell(0:top-1,k)
        ell(0,k)=c0*ell(0,k)
      end do
      ell(:,anchor)=ell(:,anchor)-ell(:,k)
    end do
    hk=sum(r*r,dim=1)/(t-a)**2
    h=0
    h(0)=hk(anchor)
    x=0
    v=0
    v(:,0)=d(:,anchor)
    do k=1,gl
      h=h+(hk(k)-hk(anchor))*ell(:,k)
      do n=0,top
        x(:,n)=x(:,n)+r(:,k)*ell(n,k)
        v(:,n)=v(:,n)+(d(:,k)-d(:,anchor))*ell(n,k)
      end do
    end do
    if (.not.(h(0)>0.and.ieee_is_finite(h(0)))) return

    ! The series of H^(-p/2), convolved with the moments for p=3 and 5.
    weight=0
    do l=1,2
      p=2*l+1
      exponent=-0.5_r64*p
      invh(0)=h(0)**exponent
      do n=1,p-2
        invh(n)=0
        do j=1,n
          invh(n)=invh(n)+((exponent+1)*j-n)*h(j)*invh(n-j)
        end do
        invh(n)=invh(n)/(n*h(0))
      end do
      do j=0,p-2
        do k=0,j
          weight(k,l)=weight(k,l)+moments(j,l)*invh(j-k)
        end do
      end do
    end do
    if (.not.all(ieee_is_finite(weight))) return

    c=0
    do n=0,top
      do q=0,n
        c(:,n)=c(:,n)+[x(2,q)*v(3,n-q)-x(3,q)*v(2,n-q),x(3,q)*v(1,n-q)-x(1,q)*v(3,n-q),x(1,q)*v(2,n-q)-x(2,q)*v(1,n-q)]
      end do
    end do
    gradomega=gradomega+matmul(c,weight(:,1))
    do u=1,3
      w(:,u)=w(:,u)+nodes(x(u,:),weight(:,1))
    end do
    do l=1,6
      j=hrow(l)
      k=hcol(l)
      hessomega(l)=hessomega(l)+1.5_r64*sum((times(x(j,:),c(k,:))+times(x(k,:),c(j,:)))*weight(:,2))
      w(:,3+l)=w(:,3+l)+3*nodes(times(x(j,:),x(k,:)),weight(:,2))
      if (j==k) w(:,3+l)=w(:,3+l)-matmul(weight(:,1),ell)
    end do
    info=0
  contains
    pure function times(f,g) result(fg)
      real(r64), intent(in) :: f(0:top),g(0:top)
      real(r64) :: fg(0:top)
      integer :: i
      do i=0,top
        fg(i)=sum(f(0:i)*g(i:0:-1))
      end do
    end function times

    ! Weights at the GL nodes of a field multiplied by the series f.
    pure function nodes(f,weight) result(row)
      real(r64), intent(in) :: f(0:top),weight(0:top)
      real(r64) :: row(gl)
      integer :: i
      do i=1,int(gl)
        row(i)=sum(times(f,ell(:,i))*weight)
      end do
    end function nodes
  end subroutine line_exterior_remainder

  ! Both directions use the same DLPn affine remainders.
  ! On a nonreal SSQ edge w1 integrates the nodal terms of all three powers.
  ! Pack only the corrections: T for the differentiated field, D for the base
  ! field, U for its linear part. J contributes to gradomega in physical axes.
  ! t holds the nodes of one edge, GL16 or GL24.
  subroutine linepot16_lap3ddlpn_edge_weights_r64(m,tx,edge,deriv,rot,alpha,t,lambda,swap,root,correction, &
                                                 w1,w3,w5,gradomega,ssq_id,ssq_weights,ssq_linear,info)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer(int64), intent(in) :: m
    real(r64), intent(in) :: tx(3,m), rot(3,3), alpha, t(:), lambda(size(t))
    real(r64), contiguous, intent(in) :: edge(:,:,:), deriv(:,:,:)
    logical, intent(in) :: swap(3,m)
    complex(r64), intent(in) :: root(3,m), correction(2,3,m)
    real(r64), intent(in) :: w1(size(t),3,m)
    real(r64), intent(inout) :: w3(size(t),3,m), w5(size(t),3,m)
    real(r64), allocatable, intent(out) :: gradomega(:,:), ssq_weights(:,:,:,:), ssq_linear(:,:,:)
    integer(int64), allocatable, intent(out) :: ssq_id(:,:)
    integer, intent(out) :: info
    integer(int64) :: j, slot
    integer :: n, e, k, c, u, v, anchor
    real(r64) :: r(3,size(t)), d(3,size(t)), r2(size(t)), q(size(t)), h(size(t)), a(3), b(3), aa, bb, beta, scale
    complex(r64) :: z, iz(size(t)), ell(size(t)), de(size(t)), rz(3), dz(3), rp(3), dp(3), hz, hp
    complex(r64) :: cross(3), dcross(3), bz(3), db(3), rd, c3, f5, eta, k5, p(3), s(3)

    n=size(t)
    allocate(gradomega(3,m),ssq_id(3,m),ssq_weights(n,3,0:3,count(swap,kind=int64)), &
             ssq_linear(3,3,m),stat=info)
    if (info/=0) return
    gradomega=0
    ssq_linear=0
    ssq_id=0
    slot=0
    do j=1,m
      do e=1,3
        if (swap(e,j)) then
          w3(:,e,j)=w1(:,e,j)
          w5(:,e,j)=w1(:,e,j)
        end if
        do k=1,n
          r(:,k)=edge(:,k,e)-tx(:,j)
          d(:,k)=deriv(:,k,e)
          r2(k)=sum(r(:,k)**2)
          scale=w3(k,e,j)/(r2(k)*sqrt(r2(k)))
          gradomega(:,j)=gradomega(:,j)+scale*[r(2,k)*d(3,k)-r(3,k)*d(2,k), &
               r(3,k)*d(1,k)-r(1,k)*d(3,k),r(1,k)*d(2,k)-r(2,k)*d(1,k)]
        end do
        if (.not.swap(e,j)) cycle
        slot=slot+1
        ssq_id(e,j)=slot
        z=root(e,j)
        beta=aimag(z)
        q=(real(z,r64)-t)**2+beta**2
        h=r2/q
        iz=(conjg(z)-t)/q
        ell=lambda*iz
        anchor=maxloc(abs(ell),dim=1)
        ell=ell/sum(ell)
        de=ell*(sum(ell*iz)-iz)
        ! Sum ell'_k = 0. Anchor all derivatives near z to avoid cancellation.
        de(anchor)=0
        de(anchor)=-sum(de)
        rz=0
        dz=0
        rp=0
        dp=0
        do k=1,n
          rz=rz+ell(k)*r(:,k)
          dz=dz+ell(k)*d(:,k)
          rp=rp+de(k)*(r(:,k)-r(:,anchor))
          dp=dp+de(k)*(d(:,k)-d(:,anchor))
        end do
        hz=sum(ell*h)*alpha**2
        hp=sum(de*(h-h(anchor)))*alpha**2

        ! Restore r(z).r(z)=0 before forming products, as in rrq16_close.cu.
        a=real(rz,r64)
        b=aimag(rz)
        bb=sum(b*b)
        info=-1
        if (.not.(bb>0.and.real(hz,r64)>0)) return
        a=a-b*(sum(a*b)/bb)
        aa=sum(a*a)
        if (.not.(aa>0.and.ieee_is_finite(aa))) return
        info=0
        rz=alpha*matmul(rot,cmplx(a*sqrt(bb/aa),b,r64))
        dz=alpha*matmul(rot,dz)
        rp=alpha*matmul(rot,rp)
        dp=alpha*matmul(rot,dp)
        rd=sum(rz*dz)
        do c=1,3
          u=mod(c,3)+1
          v=mod(u,3)+1
          cross(c)=rz(u)*dz(v)-rz(v)*dz(u)
          dcross(c)=rp(u)*dz(v)-rp(v)*dz(u)+rz(u)*dp(v)-rz(v)*dp(u)
        end do
        ! b=r x (r x d). Include the derivative of H^(-5/2) in db.
        do c=1,3
          u=mod(c,3)+1
          v=mod(u,3)+1
          bz(c)=rz(u)*cross(v)-rz(v)*cross(u)
          db(c)=rp(u)*cross(v)-rp(v)*cross(u)+rz(u)*dcross(v)-rz(v)*dcross(u)-2.5_r64*bz(c)*hp/hz
        end do
        c3=correction(1,e,j)/(hz*sqrt(hz))
        k5=correction(2,e,j)
        eta=correction(1,e,j)/cmplx(0._r64,2*beta,r64)
        f5=3/(hz*hz*sqrt(hz))
        gradomega(:,j)=gradomega(:,j)+alpha*matmul(aimag(c3*cross)/beta,rot)
        do c=1,3
          ssq_weights(:,c,0,slot)=aimag(ell*(c3*bz(c)))/beta
          ssq_linear(:,c,j)=ssq_linear(:,c,j)+aimag((c3*rz(c))*dz)/beta
          ! P F(z) + Q F'(z) includes both affine moments. The prime is
          ! along the edge, so transpose it onto the GL cardinal derivatives.
          p=2*rz(c)*dz-dz(c)*rz
          p(c)=p(c)-rd
          p=c3*p+f5*((k5-aimag(eta)/beta)*rz(c)*bz+eta*(rp(c)*bz+rz(c)*db))
          s=eta*f5*rz(c)*bz
          do v=1,3
            ssq_weights(:,v,c,slot)=aimag(ell*p(v)+de*s(v))/beta
          end do
        end do
      end do
    end do
  end subroutine linepot16_lap3ddlpn_edge_weights_r64

end module linepot_lap3d_edge_weights_mod
