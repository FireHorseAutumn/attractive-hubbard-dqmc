set pagination off
set confirm off
break dqmc::Solver::sweep()
commands 1
  silent
  set $solver = this
  set this->params_.green_rebuild_interval = 1
  disable 1
  continue
end
break include/dqmc/ldr.hpp:60
commands 2
  silent
  set $index = $solver->green_rebuilds_ % 67
  set $slice = $index + 1
  if $slice >= 67
    set $slice = 0
  end
  if $slice == 2
    info locals
    quit
  end
  continue
end
run
