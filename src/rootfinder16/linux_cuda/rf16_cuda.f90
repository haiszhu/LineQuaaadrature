module rf16_cuda
  use iso_c_binding, only: c_int, c_ptr
  implicit none
  private
  public :: rf16_cuda_roots_r64, rf16_cuda_roots_progressive_r64, rf16_cuda_roots_ssq_r64
  public :: rf16_cuda_roots_r32, rf16_cuda_roots_ssq_r32
  interface
    function rf16_cuda_roots_r64(patches, order, offsets, tx, gl, sx, coeff, roots, steps, &
        levels, seeds, marked, stream) bind(C) result(status)
      import c_int, c_ptr
      integer(c_int), value :: patches, order
      type(c_ptr), value :: offsets, tx, gl, sx, coeff, roots, steps, levels, seeds, marked, stream
      integer(c_int) :: status
    end function
    function rf16_cuda_roots_progressive_r64(patches, order, offsets, tx, gl, sx, coeff, roots, steps, &
        levels, seeds, marked, accepted, stream) bind(C) result(status)
      import c_int, c_ptr
      integer(c_int), value :: patches, order
      type(c_ptr), value :: offsets, tx, gl, sx, coeff, roots, steps, levels, seeds, marked, accepted, stream
      integer(c_int) :: status
    end function
    function rf16_cuda_roots_r32(patches, order, offsets, tx, gl, sx, coeff, roots, steps, &
        levels, seeds, marked, stream) bind(C) result(status)
      import c_int, c_ptr
      integer(c_int), value :: patches, order
      type(c_ptr), value :: offsets, tx, gl, sx, coeff, roots, steps, levels, seeds, marked, stream
      integer(c_int) :: status
    end function
    function rf16_cuda_roots_ssq_r64(patches, order, offsets, tx, gl, sx, coeff, roots, steps, &
        levels, seeds, marked, polish_steps, stream) bind(C) result(status)
      import c_int, c_ptr
      integer(c_int), value :: patches, order
      type(c_ptr), value :: offsets, tx, gl, sx, coeff, roots, steps, levels, seeds, marked, polish_steps, stream
      integer(c_int) :: status
    end function
    function rf16_cuda_roots_ssq_r32(patches, order, offsets, tx, gl, sx, coeff, roots, steps, &
        levels, seeds, marked, polish_steps, stream) bind(C) result(status)
      import c_int, c_ptr
      integer(c_int), value :: patches, order
      type(c_ptr), value :: offsets, tx, gl, sx, coeff, roots, steps, levels, seeds, marked, polish_steps, stream
      integer(c_int) :: status
    end function
  end interface
end module
