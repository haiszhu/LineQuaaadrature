module ssq16_cuda
  use iso_c_binding, only: c_int,c_ptr
  implicit none
  private
  public :: ssq16_cuda_moments_r64, ssq16_cuda_weights_r64
  public :: ssq16_cuda_moments_r32, ssq16_cuda_weights_r32
  public :: ssq16_cuda_moments5_r64
  public :: ssq16_cuda_moments5_r32
  public :: ssq16_cuda_weights5_r64
  public :: ssq16_cuda_weights5_r32
  public :: ssq16_cuda_remainder_r64
  public :: ssq16_cuda_remainder_r32
  interface
    function ssq16_cuda_remainder_r32(patches,order,offsets,levels,roots,gl,leg,w1,w3, &
        w5,correction,info,stream) bind(C) result(status)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,levels,roots,gl,leg,w1,w3,w5,correction,info,stream
      integer(c_int) :: status
    end function
    function ssq16_cuda_remainder_r64(patches,order,offsets,levels,roots,gl,hi,lo,w1,w3, &
        w5,correction,info,stream) bind(C) result(status)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,levels,roots,gl,hi,lo,w1,w3,w5,correction,info,stream
      integer(c_int) :: status
    end function
    function ssq16_cuda_moments_r64(patches,order,offsets,levels,roots,i1,i3,info,stream) bind(C) result(status)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,levels,roots,i1,i3,info,stream
      integer(c_int) :: status
    end function
    function ssq16_cuda_moments5_r64(patches,order,offsets,levels,roots,i1,i3, i5,info,stream) bind(C) result(status)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,levels,roots,i1,i3, i5,info,stream
      integer(c_int) :: status
    end function
    function ssq16_cuda_weights_r64(patches,order,offsets,levels,roots,gl,hi,lo,w1,w3,info,stream) bind(C) result(status)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,levels,roots,gl,hi,lo,w1,w3,info,stream
      integer(c_int) :: status
    end function
    function ssq16_cuda_weights5_r64(patches,order,offsets,levels,roots,gl,hi,lo,w1,w3, w5,info,stream) bind(C) result(status)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,levels,roots,gl,hi,lo,w1,w3, w5,info,stream
      integer(c_int) :: status
    end function
    function ssq16_cuda_moments_r32(patches,order,offsets,levels,roots,i1,i3,info,stream) bind(C) result(status)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,levels,roots,i1,i3,info,stream
      integer(c_int) :: status
    end function
    function ssq16_cuda_moments5_r32(patches,order,offsets,levels,roots,i1,i3, i5,info,stream) bind(C) result(status)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,levels,roots,i1,i3, i5,info,stream
      integer(c_int) :: status
    end function
    function ssq16_cuda_weights_r32(patches,order,offsets,levels,roots,gl,leg,w1,w3,info,stream) bind(C) result(status)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,levels,roots,gl,leg,w1,w3,info,stream
      integer(c_int) :: status
    end function
    function ssq16_cuda_weights5_r32(patches,order,offsets,levels,roots,gl,leg,w1,w3, w5,info,stream) bind(C) result(status)
      import c_int,c_ptr
      integer(c_int),value :: patches,order
      type(c_ptr),value :: offsets,levels,roots,gl,leg,w1,w3, w5,info,stream
      integer(c_int) :: status
    end function
  end interface
end module
