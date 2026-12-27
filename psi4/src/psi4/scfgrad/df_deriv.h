/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
 *
 * The copyrights for code used from other parties are included in
 * the corresponding files.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Psi4 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with Psi4; if not, write to the Free Software Foundation, Inc.,
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * @END LICENSE
 */

#ifndef SCFGRAD_DF_DERIV_H
#define SCFGRAD_DF_DERIV_H

#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "psi4/libmints/typedefs.h"

namespace psi {

class BasisSet;
class Matrix;
class TwoBodyAOInt;

namespace scfgrad {

/**
 * Density-fitted intermediates shared by the second-derivative integral
 * (DFJKGrad::compute_hessian) and the orbital-response (RSCFDeriv, USCFDeriv)
 * parts of the analytic SCF Hessian.
 *
 * With b[P][ij] = Minv[P][Q] (Q|ij), d[P] = Minv[P][Q] (Q|mn) Dt[m][n], the first-derivative
 * intermediates of the fitted Coulomb and exchange energies are
 *
 *      f^x[P]     = (P|mn)^x Dt[m][n]        - (P|Q)^x d[Q]
 *      F^x[P][ij] = (P|mn)^x C[m][i] C[n][j] - (P|Q)^x b[Q][ij]
 *
 * Three-index derivative integrals are only evaluated for unique primary shell pairs, and only
 * derivatives with respect to primary centers are contracted explicitly: exchanging m and n
 * supplies the derivative of the other primary function, and translational invariance supplies
 * the derivative with respect to the auxiliary center.
 *
 * All two-index occupied quantities are symmetric in ij. They can be stored in packed form, with
 * off-diagonal elements scaled by sqrt(2), so that dot products over packed ij equal
 * dot products over full ij.
 */
class DFDerivHelper {
   public:
    /// A block of coefficients, C[m][i], stored contiguously by rows
    struct Orbitals {
        double* C;
        int ncol;
    };
    /// Contiguous basis functions sharing a center
    struct AtomBlock {
        int atom;
        int start;
        int size;
    };
    /// Called once per auxiliary shell with (thread, P shell, h), where
    /// h[xyz][p][m][n] = (p|m^xyz n), i.e. only the function m is differentiated.
    using Deriv1Callback = std::function<void(int, int, const double*)>;

    DFDerivHelper(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, double condition,
                  int nthread);

    int naux() const { return naux_; }
    int nthread() const { return nthread_; }
    const std::vector<AtomBlock>& primary_blocks() const { return primary_blocks_; }
    const std::vector<AtomBlock>& auxiliary_blocks() const { return auxiliary_blocks_; }
    /// The (pseudo-)inverse of the fitting metric
    double** Minv() const;

    /// Dimension of the occupied pair index
    static size_t npair(int nocc, bool packed) {
        return packed ? nocc * (static_cast<size_t>(nocc) + 1) / 2 : nocc * static_cast<size_t>(nocc);
    }
    /// target[ij] += scale * source[i][j], where source is a full symmetric matrix
    static void add_pairs(int nocc, bool packed, double scale, const double* source, double* target);
    /// Expand target[i][j] = source[ij]
    static void expand_pairs(int nocc, bool packed, const double* source, double* target);

    /// Loop over auxiliary shells, giving h[p][m][n] = (p|mn) to the callback
    void for_each_ints(const Deriv1Callback& callback) const;
    /// Loop over auxiliary shells, giving h[xyz][p][m][n] = (p|m^xyz n) to the callback. Integrals not
    /// needed for the derivatives of any active atom are skipped, and appear as zeros in h.
    void for_each_deriv1(const std::vector<bool>& active, const Deriv1Callback& callback) const;

    /// d[P] = Minv[P][Q] (Q|mn) Dt[m][n]
    std::vector<double> fit_density(const std::vector<double>& c) const;

    /**
     * Add the three-index derivative contributions of auxiliary shell P to f^x[P] and F^x[P][ij]
     * @param h      derivative integrals provided by for_each_deriv1
     * @param Dt     total density, nso x nso
     * @param slot   position of each atom in f and F, or -1 if that atom is not wanted
     * @param f      f[3 * slot + xyz][p], as naux-long rows
     * @param occ    occupied orbitals of each spin case for which F is wanted
     * @param F      F[spin][3 * slot + xyz][p][ij]
     * @param work   scratch, resized as needed
     */
    void add_deriv1(int P, const double* h, const double* Dt, const std::vector<int>& slot, double* f,
                    const std::vector<Orbitals>& occ, bool packed, const std::vector<double*>& F,
                    std::vector<double>& work) const;

    /// Add the metric derivative contributions to f^x[P] and F^x[P][ij], for all P. b[spin] is b[P][ij].
    void add_metric_deriv1(const std::vector<double>& d, const std::vector<int>& slot, double* f,
                           const std::vector<int>& nocc, bool packed, const std::vector<const double*>& b,
                           const std::vector<double*>& F) const;

    /// One spin case of fock_derivatives. nocc columns of the nso x nmo coefficients C are occupied, and come first.
    struct SpinCase {
        double* C;
        int nmo;
        int nocc;
    };
    /// Called with (spin, perturbation, Gpi), where Gpi has nmo x nocc elements
    using FockDerivWriter = std::function<void(int, int, const double*)>;

    /**
     * Two-electron contributions to the derivatives of the Fock matrix at fixed orbitals, J^x[p][i] - Kscale K^x[p][i],
     * with p any and i an occupied MO.
     * @param Dt      total density, nso x nso
     * @param memory  memory limit, in doubles. Perturbations are batched to meet it.
     * @param writer  receives the results, in order of perturbation for each spin
     */
    void fock_derivatives(double** Dt, const std::vector<SpinCase>& spins, double Kscale, size_t memory,
                          const FockDerivWriter& writer) const;

   private:
    std::shared_ptr<BasisSet> primary_;
    std::shared_ptr<BasisSet> auxiliary_;
    std::shared_ptr<Matrix> Minv_;
    int nthread_;
    int nso_;
    int naux_;
    std::vector<AtomBlock> primary_blocks_;
    std::vector<AtomBlock> auxiliary_blocks_;
    std::vector<std::shared_ptr<TwoBodyAOInt>> Pmn_ints_;
    std::vector<std::shared_ptr<TwoBodyAOInt>> PQ_ints_;
    /// Significant primary shell pairs, M >= N
    std::vector<std::pair<int, int>> shell_pairs_;
};

}  // namespace scfgrad
}  // namespace psi

#endif
