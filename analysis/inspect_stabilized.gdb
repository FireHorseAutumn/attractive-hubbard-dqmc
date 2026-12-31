set pagination off
set confirm off
break dqmc.cpp:340
commands 1
  silent
  set $solver = this
  set $stab = &stabilized
  disable 1
  continue
end
break dqmc.cpp:362
commands 2
  silent
  print *$stab
  print $solver->green_
  quit
end
run
