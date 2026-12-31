#pragma once

#include "dqmc/dqmc.hpp"

#include <Eigen/LU>
#include <Eigen/QR>
#include <cmath>

#ifdef DQMC_TRACE_CONDITION
#include <iostream>
#endif

namespace dqmc::detail {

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

inline WideMatrix pivoted_inverse(const WideMatrix& matrix) {
  return Eigen::FullPivLU<WideMatrix>(matrix).inverse();
}

inline WideMatrix inverse_inverse_plus(const Ldr& u, const Ldr& v) {
  const WideVector du_min = u.diagonal.cwiseMin(1.0);
  const WideVector du_max = u.diagonal.cwiseMax(1.0);
  const WideVector dv_min = v.diagonal.cwiseMin(1.0);
  const WideVector dv_max = v.diagonal.cwiseMax(1.0);
  const WideMatrix rv_dv_max =
      pivoted_inverse(v.right) * dv_max.cwiseInverse().cast<long double>().asDiagonal();
  const WideMatrix middle =
      du_max.cwiseInverse().cast<long double>().asDiagonal() * u.left.transpose() *
          rv_dv_max +
      du_min.cast<long double>().asDiagonal() * u.right * v.left *
          dv_min.cast<long double>().asDiagonal();
  return rv_dv_max * pivoted_inverse(middle) *
         du_min.cast<long double>().asDiagonal() * u.right;
}

inline WideMatrix inverse_identity_plus(const Ldr& a) {
  const WideVector d_min = a.diagonal.cwiseMin(1.0);
  const WideVector d_max = a.diagonal.cwiseMax(1.0);
  const WideMatrix r_d_max =
      pivoted_inverse(a.right) * d_max.cwiseInverse().cast<long double>().asDiagonal();
  const WideMatrix middle = r_d_max + a.left * d_min.cast<long double>().asDiagonal();
#ifdef DQMC_TRACE_CONDITION
  std::cerr << "middle_rcond=" << Eigen::FullPivLU<WideMatrix>(middle).rcond() << '\n';
#endif
  return r_d_max * pivoted_inverse(middle);
}

}  // namespace dqmc::detail
