module sa16_cuda
  use iso_c_binding, only: c_int, c_ptr
  implicit none
  private
  public :: sa16_cuda_angle_r64, sa16_cuda_angle_r32
  interface
    integer(c_int) function sa16_cuda_angle_r64(patches,order,offsets,tx,sxbd,deriv,weights,ends,gauge, &
         gl,wgl,leg,hi,lo,levels,roots,ias,info,stream) bind(C)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,tx,sxbd,deriv,weights,ends,gauge,gl,wgl,leg,hi,lo,levels,roots,ias,info,stream
    end function
    integer(c_int) function sa16_cuda_angle_r32(patches,order,offsets,tx,sxbd,deriv,weights,ends,gauge, &
         gl,wgl,leg,levels,roots,ias,info,stream) bind(C)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,tx,sxbd,deriv,weights,ends,gauge,gl,wgl,leg,levels,roots,ias,info,stream
    end function
  end interface
end module
