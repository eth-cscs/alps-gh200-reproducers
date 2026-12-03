! SD-71990 reproducer: nvfortran silently corrupts unformatted direct-access
! records larger than 2 GiB (every iostat is 0).
!
! Writes NREC records of N real64 words, reads them back and checks every word.
! Word i of record k holds k*1e9 + i, so a wrong word can be classified as
! zero, data from another record, or garbage.
!
! Usage: ./sd71990 [N] [direct|stream|both] [dir]
!   N     real64 words per record (default 285000000 = 2.28 GB per record)
!   mode  access mode to test (default both)
!   dir   directory for the scratch file (default .)
! Exit status: 0 if all data is correct, 1 if any word is wrong, 2 on I/O error.
!
! Needs N*8 bytes of memory and NREC*N*8 bytes of disk (6.8 GB by default).
program sd71990
  use iso_fortran_env, only: int64, real64, file_storage_size
  implicit none
  ! Number of records written to the file. Three are needed to see both failure
  ! patterns: record 1 shows the truncation at 2^31 - 8 bytes (nvfortran <= 25.7),
  ! records 2 and 3 start beyond 2 GiB and 4 GiB and show the 32-bit file-offset
  ! wraparound (nvfortran 26.5).
  integer, parameter :: nrec = 3
  ! Words per record. int64 because the byte count of one record (n*8) is the
  ! quantity that must exceed 2^31.
  integer(int64) :: n
  character(256) :: arg, mode, dir
  real(real64), allocatable :: a(:)
  logical :: ok

  ! Defaults; overridden by the positional command-line arguments.
  n = 285000000_int64
  mode = 'both'
  dir = '.'
  if (command_argument_count() >= 1) then
     call get_command_argument(1, arg); read(arg, *) n
  end if
  if (command_argument_count() >= 2) call get_command_argument(2, mode)
  if (command_argument_count() >= 3) call get_command_argument(3, dir)

  ! One record's worth of data, reused for every write and read.
  allocate(a(n))
  print '(a,i0,a,f0.3,a,l1,a)', 'words per record: ', n, '  (', &
       real(n, real64) * 8 / 1e9_real64, ' GB, > 2 GiB: ', n * 8 > 2_int64**31, ')'

  ok = .true.
  select case (trim(mode))
  case ('direct')
     ok = run('direct')
  case ('stream')
     ok = run('stream')
  case ('both')
     ! run() is called before .and. so stream runs even if direct failed.
     ok = run('direct')
     ok = run('stream') .and. ok
  case default
     print '(a)', 'mode must be direct, stream or both'
     stop 2
  end select

  if (ok) then
     print '(a)', 'RESULT: PASS'
  else
     print '(a)', 'RESULT: FAIL (data corrupted, but every iostat was 0)'
     error stop 1
  end if

contains

  ! Write nrec records with the given access mode ('direct' or 'stream'), read
  ! them back, check every word, and delete the file. Returns .true. if all
  ! records came back intact. Any nonzero iostat stops the program (exit 2).
  logical function run(acc) result(pass)
    character(*), intent(in) :: acc
    character(512) :: fname
    character(256) :: msg
    integer :: k, ios, iol
    integer(int64) :: recl, pos, bytes_per_word

    fname = trim(dir) // '/sd71990_' // acc // '.dat'
    ! Size of one real64 in file storage units (the unit of POS=). Both
    ! storage_size and file_storage_size are in bits, so this is 64/8 = 8 on
    ! any compiler with byte-addressed files.
    bytes_per_word = storage_size(a(1)) / file_storage_size
    print '(/,a,a,a,a)', '== access=', acc, '  file=', trim(fname)

    if (acc == 'direct') then
       ! RECL= is in processor-dependent units (bytes on nvfortran and gfortran,
       ! 4-byte words on Intel without -assume byterecl). INQUIRE(IOLENGTH=)
       ! gives the length of one word in those units, so recl is portable.
       ! recl is int64: n*iol exceeds huge(0) for the records under test.
       inquire(iolength=iol) a(1)
       recl = int(iol, int64) * n
       print '(a,i0)', 'recl = ', recl
       open(10, file=fname, access='direct', form='unformatted', recl=recl, &
            status='replace', iostat=ios, iomsg=msg)
    else
       ! Stream access has no record length; the file is a flat byte sequence
       ! addressed with POS= (see the write/read loops below).
       open(10, file=fname, access='stream', form='unformatted', &
            status='replace', iostat=ios, iomsg=msg)
    end if
    call check_ios('open', 0, ios, msg)

    ! Write phase: record k is filled with its own signature before writing.
    do k = 1, nrec
       call fill(k)
       if (acc == 'direct') then
          ! The runtime computes the file offset (k-1)*recl itself; this is
          ! where nvfortran goes wrong.
          write(10, rec=k, iostat=ios, iomsg=msg) a
       else
          ! Same layout as direct access, but the offset is computed here in
          ! int64 (POS= is 1-based). This is the workaround.
          pos = (k - 1) * n * bytes_per_word + 1
          write(10, pos=pos, iostat=ios, iomsg=msg) a
       end if
       call check_ios('write', k, ios, msg)
    end do

    ! Read phase. All records are written before any is read back, so a read
    ! that lands at the wrong offset returns another record's data, which
    ! check_record can recognise.
    pass = .true.
    do k = 1, nrec
       ! Poison the buffer: -1 never matches any signature, so words the read
       ! did not touch are reported as garbage instead of passing.
       a = -1
       if (acc == 'direct') then
          read(10, rec=k, iostat=ios, iomsg=msg) a
       else
          pos = (k - 1) * n * bytes_per_word + 1
          read(10, pos=pos, iostat=ios, iomsg=msg) a
       end if
       call check_ios('read', k, ios, msg)
       ! check_record first so every record is checked and reported.
       pass = check_record(k) .and. pass
    end do

    close(10, status='delete')
  end function run

  ! Stop with exit status 2 if an I/O statement failed. k is the record number
  ! (0 for open). If nvfortran reported the problem, this is where it would show.
  subroutine check_ios(what, k, ios, msg)
    character(*), intent(in) :: what, msg
    integer, intent(in) :: k, ios
    if (ios /= 0) then
       print '(a,a,i0,a,i0,a,a)', what, ' rec ', k, ': iostat=', ios, ' ', trim(msg)
       stop 2
    end if
  end subroutine check_ios

  ! Fill the buffer with the signature of record k.
  subroutine fill(k)
    integer, intent(in) :: k
    integer(int64) :: i
    do i = 1, n
       a(i) = expected(k, i)
    end do
  end subroutine fill

  ! Expected value of word i in record k: k*1e9 + i. Exact in real64 (all
  ! values are integers well below 2^53), so == comparison is safe. The
  ! record number is recoverable as nint(value/1e9) as long as i < 5e8,
  ! i.e. n < 5e8 (4 GB per record).
  pure real(real64) function expected(k, i)
    integer, intent(in) :: k
    integer(int64), intent(in) :: i
    expected = real(k, real64) * 1e9_real64 + real(i, real64)
  end function expected

  ! Compare the buffer with record k's signature and print a one-line summary.
  ! Wrong words are classified as
  !   zeros         - 0.0: read past the end of what was actually written
  !                   (e.g. truncated record, hole in the file)
  !   other-record  - a valid signature of a different record: the read (or
  !                   write) used the wrong file offset
  !   garbage       - anything else, including the -1 poison (word not read)
  ! Returns .true. if every word matches.
  logical function check_record(k) result(good)
    integer, intent(in) :: k
    integer(int64) :: i, nzero, nother, ngarb, first
    integer :: j
    nzero = 0; nother = 0; ngarb = 0; first = 0
    do i = 1, n
       if (a(i) == expected(k, i)) cycle
       if (first == 0) first = i   ! index of the first wrong word
       if (a(i) == 0) then
          nzero = nzero + 1
       else
          ! Record number this word appears to come from.
          j = nint(a(i) / 1e9_real64)
          if (j >= 1 .and. j <= nrec .and. j /= k) then
             nother = nother + 1
          else
             ngarb = ngarb + 1
          end if
       end if
    end do
    good = first == 0
    ! The byte offset of the first bad word locates the bug: 2^31 - 8 for the
    ! truncation, or the point where the absolute file offset crosses 4 GiB
    ! for the wraparound.
    if (good) then
       print '(a,i0,a)', 'rec ', k, ': OK'
    else
       print '(a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a)', 'rec ', k, ': BAD  wrong=', &
            nzero + nother + ngarb, ' (zeros=', nzero, ' other-record=', nother, &
            ' garbage=', ngarb, ')  first bad word=', first, &
            ' (byte offset in record ', (first - 1) * 8, ')'
    end if
  end function check_record

end program sd71990
