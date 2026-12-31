set pagination off
set confirm off
break dqmc::Solver::sweep()
commands 1
  silent
  set this->params_.green_rebuild_interval = 1
  disable 1
  continue
end
run
