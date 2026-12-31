set pagination off
set confirm off
break dqmc::Solver::rebuild_green(int)
commands 1
  silent
  set $solver = this
  disable 1
  continue
end
break dqmc.cpp:362
commands 2
  silent
  set $index = $solver->green_rebuilds_ % 34
  set $slice = ($index == 33) ? 0 : ($index + 1) * 2
  printf "DRIFT slice=%d max_frobenius=%.17g max_diagonal=%.17g\n", $slice, $solver->max_green_frobenius_drift_, $solver->max_green_diagonal_drift_
  continue
end
run
