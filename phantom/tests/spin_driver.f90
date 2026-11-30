! Rule 2 check of the nebula spin forces in the patched extern_gnewton.f90 (DECISIONS 2026-11-29).
! Built alone with stub units/io modules (phantom/tests/spin_check.sh): reads states x v from
! stdin (one per line, G = c = M = 1), writes per state: total GN + spin acceleration (spatial +
! velocity-dependent parts, as Phantom applies them), the Lense-Thirring and quadrupole parts,
! the GN momentum p, the spin axis and the torque x cross M a_spin. Spin a = 0.9, tilt 30 deg, azimuth 40 deg.
module units
 implicit none
contains
 real function get_c_code()
  get_c_code = 1.
 end function get_c_code
end module units
module io
 implicit none
contains
 subroutine fatal(a,b)
  character(len=*), intent(in) :: a,b
  print*,a,b
  stop 1
 end subroutine fatal
end module io
program spin_driver
 use extern_gnewton
 implicit none
 real :: x(3),v(3),fs(3),fv(3),phi,alt(3),aq(3),p(3),tq(3)
 integer :: ios
 nebula_spin_a = 0.9
 nebula_spin_tilt = 30.
 nebula_spin_phi = 40.
 do
    read(*,*,iostat=ios) x,v
    if (ios /= 0) exit
    fs = 0.
    call get_gnewton_spatial_force(x(1),x(2),x(3),1.,fs(1),fs(2),fs(3),phi)
    call get_gnewton_vdependent_force(x,v,1.,fv)
    call nebula_spin_lt(x,v,1.,1.,alt)
    call nebula_spin_quad(x,1.,1.,aq)
    p = nebula_gn_p(x,v,1.)
    tq = nebula_gn_torque(x,alt+aq,1.)
    write(*,'(18es25.16e3)') fs+fv,alt,aq,p,nebula_spin_dir(),tq
 enddo
end program spin_driver
