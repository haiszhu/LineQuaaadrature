module linepot16_cuda
  use iso_c_binding, only: c_int, c_ptr
  implicit none
  private
  public :: linepot16_cuda_uniform_r64, linepot16_cuda_uniform_r32
  public :: linepot16_cuda_uniform5_r64
  public :: linepot16_cuda_uniform5_r32
  interface
    function linepot16_cuda_uniform_r64(patches, order, offsets, tx, sxbd, wparam, p, &
        levels, w1, w3, stream) bind(C) result(status)
      import c_int, c_ptr
      integer(c_int), value :: patches, order
      type(c_ptr), value :: offsets, tx, sxbd, wparam, p, levels, w1, w3, stream
      integer(c_int) :: status
    end function
    function linepot16_cuda_uniform5_r64(patches, order, offsets, tx, sxbd, wparam, p, &
        levels, w1, w3, w5, stream) bind(C) result(status)
      import c_int, c_ptr
      integer(c_int), value :: patches, order
      type(c_ptr), value :: offsets, tx, sxbd, wparam, p, levels, w1, w3, w5, stream
      integer(c_int) :: status
    end function
    function linepot16_cuda_uniform_r32(patches, order, offsets, tx, sxbd, wparam, pt, &
        levels, w1, w3, stream) bind(C) result(status)
      import c_int, c_ptr
      integer(c_int), value :: patches, order
      type(c_ptr), value :: offsets, tx, sxbd, wparam, pt, levels, w1, w3, stream
      integer(c_int) :: status
    end function
    function linepot16_cuda_uniform5_r32(patches, order, offsets, tx, sxbd, wparam, pt, &
        levels, w1, w3, w5, stream) bind(C) result(status)
      import c_int, c_ptr
      integer(c_int), value :: patches, order
      type(c_ptr), value :: offsets, tx, sxbd, wparam, pt, levels, w1, w3, w5, stream
      integer(c_int) :: status
    end function
  end interface
end module
