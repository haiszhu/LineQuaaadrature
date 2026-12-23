module linepot16_lap3d_edge_weights_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
#if defined(LINEPOT16_EDGE_NEON) || defined(LINEPOT16_LINUX_X86)
  use, intrinsic :: iso_c_binding, only: c_int, c_double, c_double_complex
#endif
  implicit none
  private
  public :: linepot16_lap3ddlpn_edge_weights_r64, linepot16_lap3ddlpnn_edge_weights_r64

  integer(int64), parameter :: gl=16
  integer, parameter :: hrow(6)=[1,1,1,2,2,3], hcol(6)=[1,2,3,2,3,3]

#if defined(LINEPOT16_EDGE_NEON) || defined(LINEPOT16_LINUX_X86)
  interface
    ! One oriented GL16 edge in the local patch frame.
    subroutine linepot16_dlpnn_nodal_r64(r,d,r2,swap,w1,w3,w5,w7,la,mu,gradomega,hessomega) &
        bind(C,name='linepot16_dlpnn_nodal_r64')
      import :: c_int, c_double
      real(c_double), intent(in) :: r(3,16),d(3,16),r2(16),w1(16),w3(16),w5(16),w7(16)
      integer(c_int), value :: swap
      real(c_double), intent(inout) :: la(3,0:9),gradomega(3),hessomega(3,3)
      real(c_double), intent(out) :: mu(3,0:9,16)
    end subroutine
    subroutine linepot16_dlpnn_derivatives_r64(dgl,ell,de,d2e) bind(C,name='linepot16_dlpnn_derivatives_r64')
      import :: c_double, c_double_complex
      real(c_double), intent(in) :: dgl(16,16)
      complex(c_double_complex), intent(in) :: ell(16)
      complex(c_double_complex), intent(out) :: de(16),d2e(16)
    end subroutine
    subroutine linepot16_dlpnn_hessian_r64(coeff,ell,de,d2e,mu) bind(C,name='linepot16_dlpnn_hessian_r64')
      import :: c_double, c_double_complex
      complex(c_double_complex), intent(in) :: coeff(3,6,3),ell(16),de(16),d2e(16)
      real(c_double), intent(inout) :: mu(3,0:9,16)
    end subroutine
  end interface
#endif

contains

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

        ! Restore r(z).r(z)=0 before forming products.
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

  ! Physical edge positions start with GL16 samples on each edge. The local
  ! tangents are packed consecutively, with the same orientation as the samples.
  subroutine linepot16_lap3ddlpnn_edge_weights_r64(m,tx,edge,local_deriv,rot,alpha,t,dgl,lambda,rfc,root, &
                                                  correction,w1,w3,w5,w7,la,mu,gradomega,hessomega,info)
    integer(int64), intent(in) :: m, rfc(3,m)
    real(r64), intent(in) :: tx(3,m), local_deriv(3,3*gl), rot(3,3), alpha, t(gl), dgl(gl,gl), lambda(gl)
    real(r64), contiguous, intent(in) :: edge(:,:,:)
    complex(r64), intent(in) :: root(3,m), correction(3,3,m)
    real(r64), intent(in) :: w1(gl,3,m), w3(gl,3,m), w5(gl,3,m), w7(gl,3,m)
    real(r64), allocatable, intent(out) :: la(:,:,:), mu(:,:,:,:), gradomega(:,:), hessomega(:,:,:)
    integer, intent(out) :: info
    integer(int64) :: j
    integer :: e, h
    logical :: swap

    allocate(la(3,0:9,m),mu(3,0:9,3*gl,m),gradomega(3,m),hessomega(3,3,m),stat=info)
    if (info/=0) return
    la=0
    gradomega=0
    hessomega=0
    do j=1,m
      do e=1,3
        h=(e-1)*int(gl)
        ! Only DLPnn also uses w1 for real exterior SSQ roots.
        swap=rfc(e,j)==4.and.(aimag(root(e,j))/=0.or.abs(real(root(e,j),r64))>1)
        call dlpnn_edge_weights(tx(:,j),edge(:,:gl,e),local_deriv(:,h+1:h+gl),rot,alpha, &
             t,dgl,lambda,swap,root(e,j),correction(:,e,j),w1(:,e,j),w3(:,e,j),w5(:,e,j),w7(:,e,j), &
             la(:,:,j),mu(:,:,h+1:h+gl,j),gradomega(:,j),hessomega(:,:,j),info)
        if (info/=0) return
      end do
    end do
  end subroutine linepot16_lap3ddlpnn_edge_weights_r64

  ! When the conjugate roots coalesce outside the edge, divide by (t-a)^2
  ! three times using real Taylor coefficients. The nodal w1 sum is already
  ! in la, mu and the two solid-angle derivatives. Add only its remainders.
  subroutine dlpnn_exterior_remainder(a,t,w1,r,d,la,mu,gradomega,hessomega,info)
    use line_ssq_moments, only: rsqrt_pow_exterior_remainder_r64
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    real(r64), intent(in) :: a,t(gl),w1(gl),r(3,gl),d(3,gl)
    real(r64), intent(inout) :: la(3,0:9),mu(3,0:9,gl),gradomega(3),hessomega(3,3)
    integer, intent(out) :: info
    real(r64), parameter :: eye(3,3)=reshape([1,0,0,0,1,0,0,0,1],[3,3])
    real(r64) :: delta,c0,c1,ell(0:5,gl),hk(gl),h(0:5),exponent,invh(0:5)
    real(r64) :: moments(0:5,3),weight(0:5,3),rd(0:5)
    real(r64) :: x(3,0:5),v(3,0:5),c(3,0:5),b(3,0:5),bi(3,0:5,3)
    real(r64) :: ev(3,0:5),bij(3,0:5),m5(3,0:5),m7(3,0:5)
    integer(int64) :: ier
    integer :: anchor,i,j,k,l,n,p,q,s

    info=-1
    call rsqrt_pow_exterior_remainder_r64(a,gl,t,w1,moments,ier)
    if (ier/=0) return

    ! Expand each GL cardinal polynomial in y=(t-a)/delta through degree 5.
    ! Recover the nearest cardinal by partition of unity.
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
        ell(1:5,k)=c0*ell(1:5,k)+c1*ell(0:4,k)
        ell(0,k)=c0*ell(0,k)
      end do
      ell(:,anchor)=ell(:,anchor)-ell(:,k)
    end do

    ! Interpolate r, its tangent and H=R^2/(t-a)^2 separately.
    hk=sum(r*r,dim=1)/(t-a)**2
    h=0
    h(0)=hk(anchor)
    x=0
    v=0
    v(:,0)=d(:,anchor)
    do k=1,gl
      h=h+(hk(k)-hk(anchor))*ell(:,k)
      do n=0,5
        x(:,n)=x(:,n)+r(:,k)*ell(n,k)
        v(:,n)=v(:,n)+(d(:,k)-d(:,anchor))*ell(n,k)
      end do
    end do
    if (.not.(h(0)>0.and.ieee_is_finite(h(0)))) return

    ! For each p, H*(H^e)'=e*H'*H^e gives the series for e=-p/2.
    ! Transpose its convolution onto the moments once for all numerators.
    weight=0
    do l=1,3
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

    ! The same geometry numerators as in dlpnn_edge_weights, now as series.
    rd=0
    c=0
    b=0
    do n=0,5
      do q=0,n
        rd(n)=rd(n)+dot_product(x(:,q),v(:,n-q))
        c(:,n)=c(:,n)+cross(x(:,q),v(:,n-q))
      end do
      do q=0,n
        b(:,n)=b(:,n)+cross(x(:,q),c(:,n-q))
      end do
    end do
    gradomega=gradomega+correction(3,c)
    do i=1,3
      do n=0,5
        bi(:,n,i)=-eye(:,i)*rd(n)
        ev(:,n)=cross(eye(:,i),v(:,n))
      end do
      bi(:,:,i)=bi(:,:,i)-times(v(i,:),x)+2*times(x(i,:),v)
      la(:,i)=la(:,i)+correction(3,times(x(i,:),v))
      hessomega(:,i)=hessomega(:,i)+(3*correction(5,times(x(i,:),c))-correction(3,ev))
    end do
    do k=1,gl
      mu(:,0,k)=mu(:,0,k)+correction(3,b,k)
      do i=1,3
        mu(:,i,k)=mu(:,i,k)+(correction(3,bi(:,:,i),k)+3*correction(5,times(x(i,:),b),k))
      end do
    end do
    do l=1,6
      i=hrow(l)
      j=hcol(l)
      s=l+3
      la(:,s)=la(:,s)+(3*correction(5,times(x(i,:),times(x(j,:),v)))-eye(i,j)*correction(3,v))
      do n=0,5
        bij(:,n)=eye(:,i)*v(j,n)+eye(:,j)*v(i,n)-2*eye(i,j)*v(:,n)
      end do
      m5=3*(times(x(i,:),bi(:,:,j))+times(x(j,:),bi(:,:,i))-eye(i,j)*b)
      m7=15*times(x(i,:),times(x(j,:),b))
      do k=1,gl
        mu(:,s,k)=mu(:,s,k)+(correction(3,bij,k)+correction(5,m5,k)+correction(7,m7,k))
      end do
    end do
    info=0
  contains
    pure function cross(u,v) result(w)
      real(r64), intent(in) :: u(3),v(3)
      real(r64) :: w(3)
      w=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
    end function cross

    ! Truncated product of a scalar series and a vector series.
    pure function times(f,g) result(fg)
      real(r64), intent(in) :: f(0:5),g(3,0:5)
      real(r64) :: fg(3,0:5)
      integer :: j
      fg=0
      do j=0,5
        fg(:,j:)=fg(:,j:)+f(j)*g(:,0:5-j)
      end do
    end function times

    ! For a sampled field include the cardinal polynomial of its GL node.
    function correction(p,num,node) result(value)
      integer, intent(in) :: p
      real(r64), intent(in) :: num(3,0:5)
      integer, intent(in), optional :: node
      real(r64) :: value(3)
      if (present(node)) then
        value=matmul(times(ell(:,node),num),weight(:,(p-1)/2))
      else
        value=matmul(num,weight(:,(p-1)/2))
      end if
    end function correction
  end subroutine dlpnn_exterior_remainder

  ! One oriented GL16 edge, entirely in the local patch frame. la and mu
  ! weight the linear and higher fields in the DLP contour formula. Slots
  ! 0:9 differentiate only the geometry, holding the translated fields fixed.
  subroutine dlpnn_edge_weights(tx,edge,d,rot,alpha,t,dgl,lambda,swap,z,correction,w1,w3,w5,w7, &
                                la,mu,gradomega,hessomega,info)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    real(r64), intent(in) :: tx(3),edge(3,gl),d(3,gl),rot(3,3),alpha,t(gl),dgl(gl,gl),lambda(gl)
    logical, intent(in) :: swap
    complex(r64), intent(in) :: z,correction(3)
    real(r64), intent(in) :: w1(gl),w3(gl),w5(gl),w7(gl)
    real(r64), intent(inout) :: la(3,0:9),gradomega(3),hessomega(3,3)
    real(r64), intent(out) :: mu(3,0:9,gl)
    integer, intent(out) :: info
    real(r64), parameter :: eye(3,3)=reshape([1,0,0,0,1,0,0,0,1],[3,3])
    real(r64) :: r(3,gl),r2(gl),h(gl),beta,aa,bb,x(3),v(3)
#if defined(LINEPOT16_EDGE_NEON) || defined(LINEPOT16_LINUX_X86)
    complex(r64) :: coeff(3,6,3)
#else
    real(r64) :: inv,c1,c3,c5,c7,rd,cross(3),b(3),bi(3,3),bij(3)
#endif
    complex(r64) :: ell(gl),de(gl),d2e(gl),hz,h1,h2,q1,k3,k5(0:1),k7(0:2),f5(0:1)
    complex(r64) :: rz(3),rp(3),rpp(3),dz(3),dp(3),dpp(3),cz(3),cp(3),cpp(3),bz(3),bp(3),bpp(3)
    complex(r64) :: biz(3,3),bip(3,3),bijz(3),dotz,dotp,a0(3),a1(3),a2(3),p0,p1,p2
    complex(r64) :: m5(3),dm5(3),m7(3),dm7(3),d2m7(3)
    integer :: k,i,j,l,s,anchor

    info=-1
    ! Step 5.6 already rotated d. Subtract the target before rotating the positions.
    r=alpha*matmul(rot,edge-spread(tx,2,int(gl)))
    r2=sum(r*r,dim=1)
    if (.not.all(r2>0.and.ieee_is_finite(r2))) return
#if defined(LINEPOT16_EDGE_NEON) || defined(LINEPOT16_LINUX_X86)
    call linepot16_dlpnn_nodal_r64(r,d,r2,merge(1_c_int,0_c_int,swap),w1,w3,w5,w7,la,mu,gradomega,hessomega)
#else
    do k=1,gl
      x=r(:,k)
      v=d(:,k)
      inv=1/r2(k)
      c1=w1(k)*sqrt(inv)
      if (swap) then
        ! Both the complex and real-limit remainders use only w1.
        c3=c1*inv
        c5=c3*inv
        c7=c5*inv
      else
        c3=w3(k)*sqrt(inv)*inv
        c5=w5(k)*sqrt(inv)*inv**2
        c7=w7(k)*sqrt(inv)*inv**3
      end if
      rd=dot_product(x,v)
      cross=[x(2)*v(3)-x(3)*v(2),x(3)*v(1)-x(1)*v(3),x(1)*v(2)-x(2)*v(1)]
      b=[x(2)*cross(3)-x(3)*cross(2),x(3)*cross(1)-x(1)*cross(3),x(1)*cross(2)-x(2)*cross(1)]
      la(:,0)=la(:,0)+c1*v
      mu(:,0,k)=c3*b
      gradomega=gradomega+c3*cross
      do i=1,3
        bi(:,i)=-eye(:,i)*rd-x*v(i)+2*x(i)*v
        la(:,i)=la(:,i)+c3*x(i)*v
        mu(:,i,k)=c3*bi(:,i)+3*c5*x(i)*b
        hessomega(:,i)=hessomega(:,i)+3*c5*x(i)*cross-c3* &
             [eye(2,i)*v(3)-eye(3,i)*v(2),eye(3,i)*v(1)-eye(1,i)*v(3),eye(1,i)*v(2)-eye(2,i)*v(1)]
      end do
      do l=1,6
        i=hrow(l)
        j=hcol(l)
        s=l+3
        bij=eye(:,i)*v(j)+eye(:,j)*v(i)-2*eye(i,j)*v
        la(:,s)=la(:,s)+(3*c5*x(i)*x(j)-eye(i,j)*c3)*v
        mu(:,s,k)=c3*bij+3*c5*(x(i)*bi(:,j)+x(j)*bi(:,i)-eye(i,j)*b)+15*c7*x(i)*x(j)*b
      end do
    end do
#endif
    info=0
    if (.not.swap) return

    if (aimag(z)==0) then
      call dlpnn_exterior_remainder(real(z,r64),t,w1,r,d,la,mu,gradomega,hessomega,info)
      return
    end if

    ! Taylor coefficients at z in the edge parameter. The second coefficient
    ! includes 1/2. Evaluate derivatives via the GL differentiation matrix
    ! to avoid subtracting two nearly equal poles at a nearby GL node.
    beta=aimag(z)
    h=r2/((t-real(z,r64))**2+beta**2)
    ell=lambda/(z-t)
    anchor=maxloc(abs(ell),dim=1)
    ell=ell/sum(ell)
#if defined(LINEPOT16_EDGE_NEON) || defined(LINEPOT16_LINUX_X86)
    call linepot16_dlpnn_derivatives_r64(dgl,ell,de,d2e)
#else
    de=matmul(ell,dgl)
    d2e=matmul(de,dgl)/2
#endif
    de(anchor)=0
    de(anchor)=-sum(de)
    d2e(anchor)=0
    d2e(anchor)=-sum(d2e)
    hz=sum(ell*h)
    info=-1
    if (.not.(real(hz,r64)>0.and.ieee_is_finite(abs(hz)))) return
    h1=sum(de*(h-h(anchor)))/hz
    h2=sum(d2e*(h-h(anchor)))/hz
    rz=matmul(r,ell)
    dz=matmul(d,ell)
    rp=matmul(r-spread(r(:,anchor),2,int(gl)),de)
    dp=matmul(d-spread(d(:,anchor),2,int(gl)),de)
    rpp=matmul(r-spread(r(:,anchor),2,int(gl)),d2e)
    dpp=matmul(d-spread(d(:,anchor),2,int(gl)),d2e)

    ! Restore the bilinear null condition at the root, as for DLPn.
    x=real(rz,r64)
    v=aimag(rz)
    bb=dot_product(v,v)
    if (.not.(bb>0)) return
    x=x-v*(dot_product(x,v)/bb)
    aa=dot_product(x,x)
    if (.not.(aa>0.and.ieee_is_finite(aa))) return
    rz=cmplx(x*sqrt(bb/aa),v,r64)
    info=0
    cz=wedge(rz,dz)
    cp=wedge(rp,dz)+wedge(rz,dp)
    cpp=wedge(rpp,dz)+wedge(rp,dp)+wedge(rz,dpp)
    bz=wedge(rz,cz)
    bp=wedge(rp,cz)+wedge(rz,cp)
    bpp=wedge(rpp,cz)+wedge(rp,cp)+wedge(rz,cpp)
    dotz=sum(rz*dz)
    dotp=sum(rp*dz+rz*dp)

    ! Transpose the affine divisions onto
    ! the Taylor coefficients of N_p. For G=N_p H^(-p/2), the first quotient
    ! at z is (G_1-Im(G_0)/beta)/q1 and its derivative is (G_2-quotient)/q1.
    ! k7 acts on N_7, N_7' and N_7''/2. Keep the signed beta throughout.
    q1=cmplx(0._r64,2*beta,r64)
    k3=correction(1)
    k5(1)=k3/q1
    k5(0)=correction(2)-aimag(k5(1))/beta
    k7(2)=k5(1)/q1
    k7(1)=(k5(0)-k7(2))/q1
    k7(0)=correction(3)-aimag(k7(1))/beta
    k3=k3/(beta*hz*sqrt(hz))
    k5(0)=k5(0)-2.5_r64*h1*k5(1)
    k5=k5/(beta*hz**2*sqrt(hz))
    k7(0)=k7(0)-3.5_r64*h1*k7(1)+(7.875_r64*h1**2-3.5_r64*h2)*k7(2)
    k7(1)=k7(1)-3.5_r64*h1*k7(2)
    k7=k7/(beta*hz**3*sqrt(hz))

    gradomega=gradomega+aimag(k3*cz)
    do i=1,3
      biz(:,i)=-eye(:,i)*dotz-rz*dz(i)+2*rz(i)*dz
      bip(:,i)=-eye(:,i)*dotp-rp*dz(i)-rz*dp(i)+2*(rp(i)*dz+rz(i)*dp)
      la(:,i)=la(:,i)+aimag(k3*rz(i)*dz)
      hessomega(:,i)=hessomega(:,i)+aimag(-k3*wedge(cmplx(eye(:,i),0._r64,r64),dz) &
                   +3*(k5(0)*rz(i)*cz+k5(1)*(rp(i)*cz+rz(i)*cp)))
    end do
    ! Interpolate the field separately from geometry. These coefficients
    ! act directly on the base GL samples of each translated field.
    do k=1,gl
      f5(0)=k5(0)*ell(k)+k5(1)*de(k)
      f5(1)=k5(1)*ell(k)
      mu(:,0,k)=mu(:,0,k)+aimag(k3*ell(k)*bz)
      do i=1,3
        mu(:,i,k)=mu(:,i,k)+aimag(k3*ell(k)*biz(:,i) &
                  +3*(f5(0)*rz(i)*bz+f5(1)*(rp(i)*bz+rz(i)*bp)))
      end do
    end do
    do l=1,6
      i=hrow(l)
      j=hcol(l)
      s=l+3
      p0=rz(i)*rz(j)
      p1=rp(i)*rz(j)+rz(i)*rp(j)
      p2=rpp(i)*rz(j)+rp(i)*rp(j)+rz(i)*rpp(j)
      la(:,s)=la(:,s)+aimag(-k3*eye(i,j)*dz+3*(k5(0)*p0*dz+k5(1)*(p1*dz+p0*dp)))
      bijz=eye(:,i)*dz(j)+eye(:,j)*dz(i)-2*eye(i,j)*dz
      m5=3*(rz(i)*biz(:,j)+rz(j)*biz(:,i)-eye(i,j)*bz)
      dm5=3*(rp(i)*biz(:,j)+rp(j)*biz(:,i)+rz(i)*bip(:,j)+rz(j)*bip(:,i)-eye(i,j)*bp)
      m7=15*p0*bz
      dm7=15*(p1*bz+p0*bp)
      d2m7=15*(p2*bz+p1*bp+p0*bpp)
      ! Coefficients of the field value, first derivative and half second derivative at z.
      a0=k3*bijz+k5(0)*m5+k5(1)*dm5+k7(0)*m7+k7(1)*dm7+k7(2)*d2m7
      a1=k5(1)*m5+k7(1)*m7+k7(2)*dm7
      a2=k7(2)*m7
#if defined(LINEPOT16_EDGE_NEON) || defined(LINEPOT16_LINUX_X86)
      coeff(:,l,1)=a0
      coeff(:,l,2)=a1
      coeff(:,l,3)=a2
#else
      do k=1,gl
        mu(:,s,k)=mu(:,s,k)+aimag(ell(k)*a0+de(k)*a1+d2e(k)*a2)
      end do
#endif
    end do
#if defined(LINEPOT16_EDGE_NEON) || defined(LINEPOT16_LINUX_X86)
    call linepot16_dlpnn_hessian_r64(coeff,ell,de,d2e,mu)
#endif
  contains
    pure function wedge(u,v) result(w)
      complex(r64), intent(in) :: u(3),v(3)
      complex(r64) :: w(3)
      w=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
    end function wedge
  end subroutine dlpnn_edge_weights

end module linepot16_lap3d_edge_weights_mod
