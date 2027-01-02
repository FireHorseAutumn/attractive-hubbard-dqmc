#pragma once

#include "dqmc/dqmc.hpp"

#include <Eigen/LU>
#include <Eigen/QR>
#include <cmath>

#ifdef DQMC_LU_TRACE
#include "dqmc/lu_trace.hpp"
#endif

#ifdef DQMC_TRACE_CONDITION
#include <iostream>
#endif

namespace dqmc::detail {

enum class LuCallSite {
  IdentityRight,
  IdentityMiddle,
  PairRight,
  PairMiddle,
};

struct Ldr {
  WideMatrix left;
  WideVector diagonal;
  WideMatrix right;
};

inline Ldr identity_ldr(int n) {
  return {WideMatrix::Identity(n, n), WideVector::Ones(n),
          WideMatrix::Identity(n, n)};
}

inline Ldr make_ldr(const Matrix& matrix) {
  const WideMatrix wide = matrix.cast<long double>();
  const Eigen::FullPivHouseholderQR<WideMatrix> qr(wide);
  WideMatrix r = qr.matrixQR().triangularView<Eigen::Upper>();
  const WideVector diagonal = r.diagonal().cwiseAbs();
  r = diagonal.cwiseInverse().asDiagonal() * r;
  r = r * qr.colsPermutation().inverse();
  return {qr.matrixQ(), diagonal, r};
}

inline Ldr prepend_ldr(const Ldr& previous, const Matrix& b) {
  const WideMatrix w =
      b.cast<long double>() * previous.left * previous.diagonal.asDiagonal();
  const Eigen::HouseholderQR<WideMatrix> qr(w);
  WideMatrix r = qr.matrixQR().triangularView<Eigen::Upper>();
  const WideVector diagonal = r.diagonal().cwiseAbs();
  r = diagonal.cwiseInverse().asDiagonal() * r * previous.right;
  return {qr.householderQ(), diagonal, r};
}

inline WideMatrix pivoted_inverse(const WideMatrix& matrix,
                                  LuCallSite call_site) {
#ifdef DQMC_LU_TRACE
  const Eigen::FullPivLU<WideMatrix> lu(matrix);
  const WideMatrix inverse = lu.inverse();
  const char* name = "unknown";
  switch (call_site) {
    case LuCallSite::IdentityRight: name = "identity_right"; break;
    case LuCallSite::IdentityMiddle: name = "identity_middle"; break;
    case LuCallSite::PairRight: name = "pair_right"; break;
    case LuCallSite::PairMiddle: name = "pair_middle"; break;
  }
  trace_lu_inverse(matrix, lu, inverse, name);
  return inverse;
#else
  (void)call_site;
  return Eigen::FullPivLU<WideMatrix>(matrix).inverse();
#endif
}

inline WideMatrix inverse_inverse_plus(const Ldr& u, const Ldr& v) {
  const WideVector du_min = u.diagonal.cwiseMin(1.0);
  const WideVector du_max = u.diagonal.cwiseMax(1.0);
  const WideVector dv_min = v.diagonal.cwiseMin(1.0);
  const WideVector dv_max = v.diagonal.cwiseMax(1.0);
  const WideMatrix rv_dv_max =
      pivoted_inverse(v.right, LuCallSite::PairRight) *
      dv_max.cwiseInverse().cast<long double>().asDiagonal();
  const WideMatrix middle =
      du_max.cwiseInverse().cast<long double>().asDiagonal() * u.left.transpose() *
          rv_dv_max +
      du_min.cast<long double>().asDiagonal() * u.right * v.left *
          dv_min.cast<long double>().asDiagonal();
  return rv_dv_max * pivoted_inverse(middle, LuCallSite::PairMiddle) *
         du_min.cast<long double>().asDiagonal() * u.right;
}

inline WideMatrix inverse_identity_plus(const Ldr& a) {
  const WideVector d_min = a.diagonal.cwiseMin(1.0);
  const WideVector d_max = a.diagonal.cwiseMax(1.0);
  const WideMatrix r_d_max =
      pivoted_inverse(a.right, LuCallSite::IdentityRight) *
      d_max.cwiseInverse().cast<long double>().asDiagonal();
  const WideMatrix middle = r_d_max + a.left * d_min.cast<long double>().asDiagonal();
#ifdef DQMC_TRACE_CONDITION
  std::cerr << "middle_rcond=" << Eigen::FullPivLU<WideMatrix>(middle).rcond() << '\n';
#endif
  return r_d_max * pivoted_inverse(middle, LuCallSite::IdentityMiddle);
}

}  // namespace dqmc::detail
