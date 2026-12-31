set pagination off
set confirm off
set $reported = 0
break dqmc::Solver::sweep()
commands 1
  silent
  set this->params_.green_rebuild_interval = 1
  disable 1
  continue
end
break dqmc.cpp:340
commands 2
  silent
  set $solver = this
  set $stab = &stabilized
  disable 2
  continue
end
break dqmc.cpp:362
commands 3
  silent
  set $interval = $solver->params_.green_rebuild_interval
  set $slices = $solver->params_.slices
  set $count = ($slices + $interval - 1) / $interval
  set $index = $solver->green_rebuilds_ % $count
  set $slice = ($index + 1) * $interval
  if $slice >= $slices
    set $slice = 0
  end
  printf "DRIFT slice=%d max_frobenius=%.17g max_diagonal=%.17g\n", $slice, $solver->max_green_frobenius_drift_, $solver->max_green_diagonal_drift_
  if $solver->max_green_diagonal_drift_ > $trace_bound && $reported == 0
    set $i = 0
    set $besterr = 0.0
    set $besti = -1
    set $besta = 0.0
    set $bestb = 0.0
    while $i < $solver->nsites_
      set $a = $solver->green_.m_storage.m_data[$i*$solver->nsites_+$i]
      set $b = $stab->m_storage.m_data[$i*$solver->nsites_+$i]
      set $err = $a - $b
      if $err < 0
        set $err = -$err
      end
      if $err > $besterr
        set $besterr = $err
        set $besti = $i
        set $besta = $a
        set $bestb = $b
      end
      set $i = $i + 1
    end
    printf "DIAG site=%d error=%.17g propagated=%.17g stabilized=%.17g\n", $besti, $besterr, $besta, $bestb
    set $reported = 1
  end
  continue
end
run
