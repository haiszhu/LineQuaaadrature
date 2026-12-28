! The tuned order-8 kernels, for asvestas_solid_angle.f90, in the form of orders/vr16.f90: both in swap_gl8.c in every
! platform folder. They return 0 when they did the work, and otherwise leave ias unchanged.
module solidangle8_kernels_mod
  implicit none
  public

  interface
    ! Step 6 on a GPU, where each array is an address on the device: linux_cuda/angle_vr8.cu in FP64, and
    ! apple_metal/solidangle_vr8.m in FP32. They return -3 where there is no code yet, as at order 4. Of the
    ! arguments from ikernel on, CUDA reads self. It has the others in edge, rfc and group. linux_cuda/angle_vr16.cu and
    ! apple_metal/solidangle_vr16.m have order 16.
    integer(c_int) function solidangle8_gpu_evaluate_solid_angle_integral_fast_r64(nv,npatches,m,local_start,tx,group,edge, &
         rfc,omega,ikernel,tables,self,troot) bind(C)
      use iso_c_binding, only: c_int,c_int64_t,c_double,c_double_complex,c_ptr
      integer(c_int), intent(in) :: nv,npatches,group(*)
      integer(c_int64_t), intent(in) :: m,local_start(*),rfc(*)
      real(c_double), intent(in) :: tx(*),edge(*)
      real(c_double), intent(inout) :: omega(*)
      integer(c_int), intent(in) :: ikernel
      type(c_ptr), value :: tables
      type(*), intent(in) :: self(*)
      complex(c_double_complex), intent(in) :: troot(*)
    end function
    integer(c_int) function swap_gl8_kernel(m,edges,tx,sx,stride,ends,route,seed,e1,e2,qhat,tgl,leg,weff1,lambda,ias) &
         bind(C,name='solidangle16_swap_gl8_r64')
      use iso_c_binding, only: c_int,c_int64_t,c_double,c_double_complex
      integer(c_int64_t), value :: m,edges,stride
      real(c_double), intent(in) :: tx(*),sx(*),ends(*),e1(*),e2(*),qhat(*),tgl(*),leg(*),weff1(*),lambda(*)
      integer(c_int64_t), intent(in) :: route(*)
      complex(c_double_complex), intent(in) :: seed(*)
      real(c_double), intent(inout) :: ias(*)
    end function
    integer(c_int) function uniform_gl8_kernel(m,edges,tx,nq,sx,dx,wparam,route,e1,e2,qhat,ias) &
         bind(C,name='solidangle16_uniform_gl8_r64')
      use iso_c_binding, only: c_int,c_int64_t,c_double
      integer(c_int64_t), value :: m,edges
      integer(c_int64_t), intent(in) :: nq(4),route(*)
      real(c_double), intent(in) :: tx(*),sx(*),dx(*),wparam(*),e1(*),e2(*),qhat(*)
      real(c_double), intent(inout) :: ias(*)
    end function
  end interface
end module
