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

#include "df_deriv.h"

#include <algorithm>
#include <cmath>
#include <mutex>

#include "psi4/lib3index/3index.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/integral.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/twobody.h"
#include "psi4/libqt/qt.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace scfgrad {

namespace {

std::vector<DFDerivHelper::AtomBlock> find_atom_blocks(const BasisSet& basis) {
    std::vector<DFDerivHelper::AtomBlock> blocks;
    for (int M = 0; M < basis.nshell(); ++M) {
        const auto& shell = basis.shell(M);
        if (blocks.empty() || blocks.back().atom != shell.ncenter()) {
            blocks.push_back({shell.ncenter(), shell.function_index(), 0});
        }
        blocks.back().size += shell.nfunction();
    }
    return blocks;
}

int current_thread() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

}  // namespace

DFDerivHelper::DFDerivHelper(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, double condition,
                             int nthread)
    : primary_(primary), auxiliary_(auxiliary), nthread_(nthread), nso_(primary->nbf()), naux_(auxiliary->nbf()) {
    FittingMetric metric(auxiliary_, true);
    metric.form_full_eig_inverse(condition);
    Minv_ = metric.get_metric();

    primary_blocks_ = find_atom_blocks(*primary_);
    auxiliary_blocks_ = find_atom_blocks(*auxiliary_);

    auto zero = BasisSet::zero_ao_basis_set();
    IntegralFactory Pmnfactory(auxiliary_, zero, primary_, primary_);
    IntegralFactory PQfactory(auxiliary_, zero, auxiliary_, zero);
    Pmn_ints_.push_back(std::shared_ptr<TwoBodyAOInt>(Pmnfactory.eri(1)));
    PQ_ints_.push_back(std::shared_ptr<TwoBodyAOInt>(PQfactory.eri(1)));
    for (int t = 1; t < nthread_; ++t) {
        Pmn_ints_.push_back(std::shared_ptr<TwoBodyAOInt>(Pmn_ints_[0]->clone()));
        PQ_ints_.push_back(std::shared_ptr<TwoBodyAOInt>(PQ_ints_[0]->clone()));
    }
    shell_pairs_ = Pmn_ints_[0]->shell_pairs();
}

double** DFDerivHelper::Minv() const { return Minv_->pointer(); }

void DFDerivHelper::add_pairs(int nocc, bool packed, double scale, const double* source, double* target) {
    if (!packed) {
        const size_t size = npair(nocc, false);
        for (size_t ij = 0; ij < size; ++ij) target[ij] += scale * source[ij];
        return;
    }
    const double offdiag = scale * std::sqrt(2.0);
    for (int i = 0; i < nocc; ++i) {
        const double* row = source + i * static_cast<size_t>(nocc);
        for (int j = 0; j < i; ++j) target[j] += offdiag * row[j];
        target[i] += scale * row[i];
        target += i + 1;
    }
}

void DFDerivHelper::expand_pairs(int nocc, bool packed, const double* source, double* target) {
    if (!packed) {
        std::copy_n(source, npair(nocc, false), target);
        return;
    }
    const double offdiag = std::sqrt(0.5);
    for (size_t i = 0; i < nocc; ++i) {
        for (size_t j = 0; j < i; ++j) target[i * nocc + j] = target[j * nocc + i] = offdiag * source[j];
        target[i * nocc + i] = source[i];
        source += i + 1;
    }
}

void DFDerivHelper::for_each_ints(const Deriv1Callback& callback) const {
    const size_t nso = nso_;
    const size_t maxP = auxiliary_->max_function_per_shell();

#pragma omp parallel num_threads(nthread_)
    {
        const int thread = current_thread();
        std::vector<double> h(maxP * nso * nso);

#pragma omp for schedule(dynamic)
        for (int P = 0; P < auxiliary_->nshell(); ++P) {
            const size_t nP = auxiliary_->shell(P).nfunction();
            std::fill_n(h.begin(), nP * nso * nso, 0.0);
            for (const auto& MN : shell_pairs_) {
                const auto& shellM = primary_->shell(MN.first);
                const auto& shellN = primary_->shell(MN.second);
                const size_t nM = shellM.nfunction(), oM = shellM.function_index();
                const size_t nN = shellN.nfunction(), oN = shellN.function_index();
                if (!Pmn_ints_[thread]->compute_shell(P, 0, MN.first, MN.second)) continue;
                const double* buffer = Pmn_ints_[thread]->buffer();
                for (size_t p = 0; p < nP; ++p) {
                    double* hp = h.data() + p * nso * nso;
                    for (size_t m = oM; m < oM + nM; ++m) {
                        for (size_t n = oN; n < oN + nN; ++n) {
                            hp[m * nso + n] = hp[n * nso + m] = *buffer++;
                        }
                    }
                }
            }
            callback(thread, P, h.data());
        }
    }
}

void DFDerivHelper::for_each_deriv1(const std::vector<bool>& active, const Deriv1Callback& callback) const {
    const size_t nso = nso_;
    const size_t maxP = auxiliary_->max_function_per_shell();

#pragma omp parallel num_threads(nthread_)
    {
        const int thread = current_thread();
        std::vector<double> h(3 * maxP * nso * nso);

#pragma omp for schedule(dynamic)
        for (int P = 0; P < auxiliary_->nshell(); ++P) {
            const size_t nP = auxiliary_->shell(P).nfunction();
            const bool activeP = active[auxiliary_->shell(P).ncenter()];
            std::fill_n(h.begin(), 3 * nP * nso * nso, 0.0);
            for (const auto& MN : shell_pairs_) {
                const auto& shellM = primary_->shell(MN.first);
                const auto& shellN = primary_->shell(MN.second);
                if (!activeP && !active[shellM.ncenter()] && !active[shellN.ncenter()]) continue;
                const size_t nM = shellM.nfunction(), oM = shellM.function_index();
                const size_t nN = shellN.nfunction(), oN = shellN.function_index();
                if (!Pmn_ints_[thread]->compute_shell_deriv1(P, 0, MN.first, MN.second)) continue;
                const auto& buffers = Pmn_ints_[thread]->buffers();
                for (int xyz = 0; xyz < 3; ++xyz) {
                    // The first three buffers are derivatives with respect to P
                    const double* bufferM = buffers[3 + xyz];
                    const double* bufferN = buffers[6 + xyz];
                    for (size_t p = 0; p < nP; ++p) {
                        double* hp = h.data() + (xyz * nP + p) * nso * nso;
                        for (size_t m = oM; m < oM + nM; ++m) {
                            for (size_t n = oN; n < oN + nN; ++n) {
                                hp[m * nso + n] = *bufferM++;
                            }
                        }
                        if (MN.first == MN.second) {
                            // Already complete: (p|m^x n) with m and n running over the whole shell
                            bufferN += nM * nN;
                            continue;
                        }
                        for (size_t m = oM; m < oM + nM; ++m) {
                            for (size_t n = oN; n < oN + nN; ++n) {
                                hp[n * nso + m] = *bufferN++;
                            }
                        }
                    }
                }
            }
            callback(thread, P, h.data());
        }
    }
}

std::vector<double> DFDerivHelper::fit_density(const std::vector<double>& c) const {
    std::vector<double> d(naux_);
    C_DGEMV('N', naux_, naux_, 1.0, Minv()[0], naux_, const_cast<double*>(c.data()), 1, 0.0, d.data(), 1);
    return d;
}

void DFDerivHelper::add_deriv1(int P, const double* h, const double* Dt, const std::vector<int>& slot, double* f,
                               const std::vector<Orbitals>& occ, bool packed, const std::vector<double*>& F,
                               std::vector<double>& work) const {
    const size_t nso = nso_;
    const size_t naux = naux_;
    const size_t nP = auxiliary_->shell(P).nfunction();
    const size_t oP = auxiliary_->shell(P).function_index();
    const int slotP = slot[auxiliary_->shell(P).ncenter()];

    for (size_t xyz = 0; xyz < 3; ++xyz) {
        for (size_t p = 0; p < nP; ++p) {
            double* hp = const_cast<double*>(h) + (xyz * nP + p) * nso * nso;

            // The factor of 2 includes the derivative of the other primary function
            for (const auto& block : primary_blocks_) {
                const int slotM = slot[block.atom];
                if (slotM < 0 && slotP < 0) continue;
                const double value = 2.0 * C_DDOT(block.size * nso, const_cast<double*>(Dt) + block.start * nso, 1,
                                                  hp + block.start * nso, 1);
                if (slotM >= 0) f[(3 * slotM + xyz) * naux + oP + p] += value;
                if (slotP >= 0) f[(3 * slotP + xyz) * naux + oP + p] -= value;
            }

            for (size_t s = 0; s < F.size(); ++s) {
                const size_t nocc = occ[s].ncol;
                if (nocc == 0) continue;
                const size_t nij = npair(nocc, packed);
                work.resize(std::max(work.size(), nso * nocc + 2 * nocc * nocc));
                double* half = work.data();
                double* full = half + nso * nocc;
                double* sym = full + nocc * nocc;

                // half[m][j] = (p|m^x n) C[n][j]
                C_DGEMM('N', 'N', nso, nocc, nso, 1.0, hp, nso, occ[s].C, nocc, 0.0, half, nocc);
                for (const auto& block : primary_blocks_) {
                    const int slotM = slot[block.atom];
                    if (slotM < 0 && slotP < 0) continue;
                    C_DGEMM('T', 'N', nocc, nocc, block.size, 1.0, occ[s].C + block.start * nocc, nocc,
                            half + block.start * nocc, nocc, 0.0, full, nocc);
                    for (size_t i = 0; i < nocc; ++i) {
                        for (size_t j = 0; j < nocc; ++j) sym[i * nocc + j] = full[i * nocc + j] + full[j * nocc + i];
                    }
                    if (slotM >= 0) {
                        add_pairs(nocc, packed, 1.0, sym, F[s] + ((3 * slotM + xyz) * naux + oP + p) * nij);
                    }
                    if (slotP >= 0) {
                        add_pairs(nocc, packed, -1.0, sym, F[s] + ((3 * slotP + xyz) * naux + oP + p) * nij);
                    }
                }
            }
        }
    }
}

void DFDerivHelper::add_metric_deriv1(const std::vector<double>& d, const std::vector<int>& slot, double* f,
                                      const std::vector<int>& nocc, bool packed, const std::vector<const double*>& b,
                                      const std::vector<double*>& F) const {
    const size_t naux = naux_;
    const size_t maxP = auxiliary_->max_function_per_shell();

#pragma omp parallel num_threads(nthread_)
    {
        const int thread = current_thread();
        std::vector<double> g(3 * maxP * naux);

#pragma omp for schedule(dynamic)
        for (int P = 0; P < auxiliary_->nshell(); ++P) {
            const size_t nP = auxiliary_->shell(P).nfunction();
            const size_t oP = auxiliary_->shell(P).function_index();
            const int atomP = auxiliary_->shell(P).ncenter();

            // g[xyz][p][q] = (p^xyz|q). This is minus the derivative with respect to the center of q, so
            // contributions with p and q on the same center vanish.
            std::fill(g.begin(), g.end(), 0.0);
            for (int Q = 0; Q < auxiliary_->nshell(); ++Q) {
                const int atomQ = auxiliary_->shell(Q).ncenter();
                if (atomQ == atomP || (slot[atomP] < 0 && slot[atomQ] < 0)) continue;
                const size_t nQ = auxiliary_->shell(Q).nfunction();
                const size_t oQ = auxiliary_->shell(Q).function_index();
                if (!PQ_ints_[thread]->compute_shell_deriv1(P, 0, Q, 0)) continue;
                for (int xyz = 0; xyz < 3; ++xyz) {
                    const double* buffer = PQ_ints_[thread]->buffers()[xyz];
                    for (size_t p = 0; p < nP; ++p) {
                        std::copy_n(buffer + p * nQ, nQ, g.data() + (xyz * nP + p) * naux + oQ);
                    }
                }
            }

            for (size_t xyz = 0; xyz < 3; ++xyz) {
                double* gx = g.data() + xyz * nP * naux;
                for (const auto& block : auxiliary_blocks_) {
                    // The derivative with respect to P needs all q, that with respect to Q just this block
                    for (const auto& target : {std::make_pair(slot[atomP], -1.0), std::make_pair(slot[block.atom], 1.0)}) {
                        if (target.first < 0 || block.atom == atomP) continue;
                        const size_t row = (3 * target.first + xyz) * naux + oP;
                        C_DGEMV('N', nP, block.size, target.second, gx + block.start, naux,
                                const_cast<double*>(d.data()) + block.start, 1, 1.0, f + row, 1);
                        for (size_t s = 0; s < F.size(); ++s) {
                            const size_t nij = npair(nocc[s], packed);
                            if (nij == 0) continue;
                            C_DGEMM('N', 'N', nP, nij, block.size, target.second, gx + block.start, naux,
                                    const_cast<double*>(b[s]) + block.start * nij, nij, 1.0, F[s] + row * nij, nij);
                        }
                    }
                }
            }
        }
    }
}

void DFDerivHelper::fock_derivatives(double** Dt, const std::vector<SpinCase>& spins, double Kscale, size_t memory,
                                     const FockDerivWriter& writer) const {
    const size_t nso = nso_;
    const size_t naux = naux_;
    const size_t natom = primary_->molecule()->natom();
    const size_t nspin = spins.size();
    const bool do_K = Kscale != 0.0;
    double* Dtp = Dt[0];

    // Occupied orbitals, in contiguous storage
    std::vector<std::vector<double>> Cocc(nspin);
    std::vector<Orbitals> occ;
    std::vector<int> noccs;
    for (size_t s = 0; s < nspin; ++s) {
        const size_t nocc = spins[s].nocc;
        Cocc[s].resize(nso * nocc);
        for (size_t m = 0; m < nso; ++m) std::copy_n(spins[s].C + m * spins[s].nmo, nocc, Cocc[s].data() + m * nocc);
        occ.push_back({Cocc[s].data(), spins[s].nocc});
        noccs.push_back(spins[s].nocc);
    }

    // => Fitted intermediates <= //

    // b[p][P][j] = Minv[P][Q] (Q|pj), and the packed occupied block boo[P][ij]
    std::vector<std::vector<double>> b(nspin), boo(nspin);
    for (size_t s = 0; s < nspin; ++s) b[s].resize(spins[s].nmo * naux * spins[s].nocc);
    std::vector<double> c(naux, 0.0);
    std::vector<std::vector<double>> work(nthread_);

    for_each_ints([&](int thread, int P, const double* h) {
        const size_t nP = auxiliary_->shell(P).nfunction();
        const size_t oP = auxiliary_->shell(P).function_index();
        for (size_t p = 0; p < nP; ++p) {
            double* hp = const_cast<double*>(h) + p * nso * nso;
            c[oP + p] = C_DDOT(nso * nso, Dtp, 1, hp, 1);
            for (size_t s = 0; s < nspin; ++s) {
                const size_t nmo = spins[s].nmo, nocc = spins[s].nocc;
                if (nocc == 0) continue;
                work[thread].resize(std::max(work[thread].size(), (nso + nmo) * nocc));
                double* half = work[thread].data();
                double* full = half + nso * nocc;
                C_DGEMM('N', 'N', nso, nocc, nso, 1.0, hp, nso, occ[s].C, nocc, 0.0, half, nocc);
                C_DGEMM('T', 'N', nmo, nocc, nso, 1.0, spins[s].C, nmo, half, nocc, 0.0, full, nocc);
                for (size_t q = 0; q < nmo; ++q) {
                    std::copy_n(full + q * nocc, nocc, b[s].data() + (q * naux + oP + p) * nocc);
                }
            }
        }
    });

    const std::vector<double> d = fit_density(c);

    for (size_t s = 0; s < nspin; ++s) {
        const size_t nmo = spins[s].nmo, nocc = spins[s].nocc;
        if (nocc == 0) continue;
#pragma omp parallel num_threads(nthread_)
        {
            std::vector<double> fitted(naux * nocc);
#pragma omp for
            for (size_t q = 0; q < nmo; ++q) {
                double* bq = b[s].data() + q * naux * nocc;
                C_DGEMM('N', 'N', naux, nocc, naux, 1.0, Minv()[0], naux, bq, nocc, 0.0, fitted.data(), nocc);
                std::copy(fitted.begin(), fitted.end(), bq);
            }
        }
        if (!do_K) continue;
        const size_t nij = npair(nocc, true);
        boo[s].assign(naux * nij, 0.0);
#pragma omp parallel num_threads(nthread_)
        {
            std::vector<double> full(nocc * nocc);
#pragma omp for
            for (size_t P = 0; P < naux; ++P) {
                for (size_t i = 0; i < nocc; ++i) {
                    std::copy_n(b[s].data() + (i * naux + P) * nocc, nocc, full.data() + i * nocc);
                }
                add_pairs(nocc, true, 1.0, full.data(), boo[s].data() + P * nij);
            }
        }
    }

    // => Batches of perturbed atoms <= //

    size_t fixed = nthread_ * 3 * auxiliary_->max_function_per_shell() * nso * nso;
    size_t per_atom = 3 * naux;
    for (size_t s = 0; s < nspin; ++s) {
        const size_t nmo = spins[s].nmo, nocc = spins[s].nocc;
        fixed += nmo * naux * nocc + boo[s].size() + nthread_ * 2 * naux * nocc;
        per_atom += 3 * (boo[s].size() + (nso + nmo) * nocc);
    }
    const size_t available = memory > fixed ? memory - fixed : 0;
    const size_t max_atoms = std::min(natom, std::max<size_t>(1, available / per_atom));

    for (size_t start = 0; start < natom; start += max_atoms) {
        const size_t nbatch = std::min(max_atoms, natom - start);
        const size_t npert = 3 * nbatch;
        std::vector<int> slot(natom, -1);
        std::vector<bool> active(natom, false);
        for (size_t a = 0; a < nbatch; ++a) {
            slot[start + a] = a;
            active[start + a] = true;
        }

        std::vector<double> f(npert * naux, 0.0);
        std::vector<std::vector<double>> F(nspin), X(nspin);
        std::vector<double*> Fp;
        std::vector<const double*> boop;
        for (size_t s = 0; s < nspin; ++s) {
            X[s].assign(npert * nso * spins[s].nocc, 0.0);
            if (do_K) {
                F[s].assign(npert * boo[s].size(), 0.0);
                Fp.push_back(F[s].data());
                boop.push_back(boo[s].data());
            }
        }
        std::vector<std::mutex> mutexes(nbatch);

        for_each_deriv1(active, [&](int thread, int P, const double* h) {
            add_deriv1(P, h, Dtp, slot, f.data(), occ, true, Fp, work[thread]);

            // X^x[m][i] = (P|mn)^x Z[P][n][i], with Z[P][n][i] = d[P] C[n][i] - Kscale C[n][j] b[P][ji]
            const size_t nP = auxiliary_->shell(P).nfunction();
            const size_t oP = auxiliary_->shell(P).function_index();
            const int slotP = slot[auxiliary_->shell(P).ncenter()];
            for (size_t s = 0; s < nspin; ++s) {
                const size_t nocc = spins[s].nocc;
                if (nocc == 0) continue;
                const size_t nsi = nso * nocc;
                work[thread].resize(std::max(work[thread].size(), (nP + 3) * nsi + nocc * nocc));
                double* Z = work[thread].data();
                double* Xm = Z + nP * nsi;
                double* Xn = Xm + nsi;
                double* XP = Xn + nsi;
                double* full = XP + nsi;
                for (size_t p = 0; p < nP; ++p) {
                    double* Zp = Z + p * nsi;
                    for (size_t mi = 0; mi < nsi; ++mi) Zp[mi] = d[oP + p] * occ[s].C[mi];
                    if (do_K) {
                        expand_pairs(nocc, true, boo[s].data() + (oP + p) * npair(nocc, true), full);
                        C_DGEMM('N', 'N', nso, nocc, nocc, -Kscale, occ[s].C, nocc, full, nocc, 1.0, Zp, nocc);
                    }
                }
                auto accumulate = [&](int target, size_t xyz, double scale, const double* source, size_t row, size_t nrow) {
                    double* Xx = X[s].data() + ((3 * target + xyz) * nso + row) * nocc;
                    std::lock_guard<std::mutex> lock(mutexes[target]);
                    for (size_t mi = 0; mi < nrow * nocc; ++mi) Xx[mi] += scale * source[mi];
                };
                for (size_t xyz = 0; xyz < 3; ++xyz) {
                    double* hx = const_cast<double*>(h) + xyz * nP * nso * nso;
                    // Derivatives of m: only rows m on the perturbed atom contribute
                    std::fill_n(Xm, nsi, 0.0);
                    for (size_t p = 0; p < nP; ++p) {
                        C_DGEMM('N', 'N', nso, nocc, nso, 1.0, hx + p * nso * nso, nso, Z + p * nsi, nocc, 1.0, Xm, nocc);
                    }
                    std::copy_n(Xm, nsi, XP);
                    for (const auto& block : primary_blocks_) {
                        const int target = slot[block.atom];
                        if (target >= 0) accumulate(target, xyz, 1.0, Xm + block.start * nocc, block.start, block.size);
                        // Derivatives of n: only n on the perturbed atom contribute
                        if (target < 0 && slotP < 0) continue;
                        std::fill_n(Xn, nsi, 0.0);
                        for (size_t p = 0; p < nP; ++p) {
                            C_DGEMM('T', 'N', nso, nocc, block.size, 1.0, hx + (p * nso + block.start) * nso, nso,
                                    Z + p * nsi + block.start * nocc, nocc, 1.0, Xn, nocc);
                        }
                        if (target >= 0) accumulate(target, xyz, 1.0, Xn, 0, nso);
                        for (size_t mi = 0; mi < nsi; ++mi) XP[mi] += Xn[mi];
                    }
                    // Derivatives of P, from translational invariance
                    if (slotP >= 0) accumulate(slotP, xyz, -1.0, XP, 0, nso);
                }
            }
        });

        add_metric_deriv1(d, slot, f.data(), noccs, true, boop, Fp);

        // Gpi^x = C[m][p] X^x[m][i] + b[p][P][i] f^x[P] - Kscale b[p][P][j] F^x[P][ij]
        for (size_t s = 0; s < nspin; ++s) {
            const size_t nmo = spins[s].nmo, nocc = spins[s].nocc;
            std::vector<double> G(npert * nmo * nocc, 0.0);
            if (nocc > 0) {
#pragma omp parallel for num_threads(nthread_)
                for (size_t q = 0; q < nmo; ++q) {
                    std::vector<double> Gq(npert * nocc);
                    C_DGEMM('N', 'N', npert, nocc, naux, 1.0, f.data(), naux, b[s].data() + q * naux * nocc, nocc, 0.0,
                            Gq.data(), nocc);
                    for (size_t x = 0; x < npert; ++x) std::copy_n(Gq.data() + x * nocc, nocc, G.data() + (x * nmo + q) * nocc);
                }
                std::vector<double> full(do_K ? naux * nocc * nocc : 0);
                for (size_t x = 0; x < npert; ++x) {
                    double* Gx = G.data() + x * nmo * nocc;
                    C_DGEMM('T', 'N', nmo, nocc, nso, 1.0, spins[s].C, nmo, X[s].data() + x * nso * nocc, nocc, 1.0, Gx,
                            nocc);
                    if (!do_K) continue;
                    const size_t nij = npair(nocc, true);
#pragma omp parallel for num_threads(nthread_)
                    for (size_t P = 0; P < naux; ++P) {
                        expand_pairs(nocc, true, F[s].data() + (x * naux + P) * nij, full.data() + P * nocc * nocc);
                    }
                    C_DGEMM('N', 'N', nmo, nocc, naux * nocc, -Kscale, b[s].data(), naux * nocc, full.data(), nocc, 1.0, Gx,
                            nocc);
                }
            }
            for (size_t x = 0; x < npert; ++x) writer(s, 3 * start + x, G.data() + x * nmo * nocc);
        }
    }
}

}  // namespace scfgrad
}  // namespace psi
