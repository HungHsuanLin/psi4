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

#include "jk_grad.h"
#include "df_deriv.h"

#include <numeric>

#include "psi4/libqt/qt.h"
#include "psi4/lib3index/3index.h"
#include "psi4/libpsio/psio.hpp"
#include "psi4/libpsio/psio.h"
#include "psi4/psifiles.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/wavefunction.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/integral.h"
#include "psi4/libmints/mintshelper.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/vector.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/process.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USING_BrianQC

#include <use_brian_wrapper.h>
#include <brian_macros.h>
#include <brian_common.h>
#include <brian_geom_opt.h>

extern void checkBrian();
extern BrianCookie brianCookie;
extern bool brianEnable;
extern brianInt brianRestrictionType;

#endif

using namespace psi;

namespace psi {
namespace scfgrad {

JKGrad::JKGrad(int deriv, std::shared_ptr<BasisSet> primary) :
    deriv_(deriv), primary_(primary)
{
    common_init();
}
JKGrad::~JKGrad()
{
}
std::shared_ptr<JKGrad> JKGrad::build_JKGrad(int deriv, std::shared_ptr<MintsHelper> mints)
{
    Options& options = Process::environment.options;

    if (options.get_str("SCF_TYPE").find("DF") != std::string::npos) {
        DFJKGrad* jk = new DFJKGrad(deriv, mints);

        if (options["INTS_TOLERANCE"].has_changed())
            jk->set_cutoff(options.get_double("INTS_TOLERANCE"));
        if (options["PRINT"].has_changed())
            jk->set_print(options.get_int("PRINT"));
        if (options["DEBUG"].has_changed())
            jk->set_debug(options.get_int("DEBUG"));
        if (options["BENCH"].has_changed())
            jk->set_bench(options.get_int("BENCH"));
        jk->set_condition(options.get_double("DF_FITTING_CONDITION"));
        if (options["DF_INTS_NUM_THREADS"].has_changed())
            jk->set_df_ints_num_threads(options.get_int("DF_INTS_NUM_THREADS"));

        return std::shared_ptr<JKGrad>(jk);
    } else if (options.get_str("SCF_TYPE") == "DIRECT" || options.get_str("SCF_TYPE") == "PK" || options.get_str("SCF_TYPE") == "OUT_OF_CORE") {

        DirectJKGrad* jk = new DirectJKGrad(deriv, mints->get_basisset("ORBITAL"));

        if (options["INTS_TOLERANCE"].has_changed())
            jk->set_cutoff(options.get_double("INTS_TOLERANCE"));
        if (options["PRINT"].has_changed())
            jk->set_print(options.get_int("PRINT"));
        if (options["DEBUG"].has_changed())
            jk->set_debug(options.get_int("DEBUG"));
        if (options["BENCH"].has_changed())
            jk->set_bench(options.get_int("BENCH"));
        // TODO: rename every DF case
        if (options["DF_INTS_NUM_THREADS"].has_changed())
            jk->set_ints_num_threads(options.get_int("DF_INTS_NUM_THREADS"));

        return std::shared_ptr<JKGrad>(jk);

    } else {
        throw PSIEXCEPTION("JKGrad::build_JKGrad: Unknown SCF Type");
    }
}
void JKGrad::common_init() {
    print_ = 1;
    debug_ = 0;
    bench_ = 0;

    memory_ = 32000000L;
    omp_num_threads_ = 1;
#ifdef _OPENMP
    omp_num_threads_ = Process::environment.get_n_threads();
#endif

    cutoff_ = Process::environment.options.get_double("INTS_TOLERANCE");

    do_J_ = true;
    do_K_ = true;
    do_wK_ = false;
    omega_ = 0.0;
}
DFJKGrad::DFJKGrad(int deriv, std::shared_ptr<MintsHelper> mints) :
    JKGrad(deriv,mints->get_basisset("ORBITAL")), auxiliary_(mints->get_basisset("DF_BASIS_SCF")), mints_(mints)
{
    common_init();
}
DFJKGrad::~DFJKGrad() {}
void DFJKGrad::common_init() {
    df_ints_num_threads_ = 1;
#ifdef _OPENMP
    df_ints_num_threads_ = Process::environment.get_n_threads();
#endif
    condition_ = 1.0E-12;
    unit_a_ = 105;
    unit_b_ = 106;
    unit_c_ = 107;
    psio_ = PSIO::shared_object();
}
void DFJKGrad::print_header() const {
    if (print_) {
        outfile->Printf("  ==> DFJKGrad: Density-Fitted SCF Gradients <==\n\n");

        outfile->Printf("    Gradient:          %11d\n", deriv_);
        outfile->Printf("    J tasked:          %11s\n", (do_J_ ? "Yes" : "No"));
        outfile->Printf("    K tasked:          %11s\n", (do_K_ ? "Yes" : "No"));
        outfile->Printf("    wK tasked:         %11s\n", (do_wK_ ? "Yes" : "No"));
        if (do_wK_) outfile->Printf("    Omega:             %11.3E\n", omega_);
        outfile->Printf("    OpenMP threads:    %11d\n", omp_num_threads_);
        outfile->Printf("    Integrals threads: %11d\n", df_ints_num_threads_);
        outfile->Printf("    Memory [MiB]:      %11ld\n", (memory_ * 8L) / (1024L * 1024L));
        outfile->Printf("    Schwarz Cutoff:    %11.0E\n", cutoff_);
        outfile->Printf("    Fitting Condition: %11.0E\n\n", condition_);

        outfile->Printf("   => Auxiliary Basis Set <=\n\n");
        auxiliary_->print_by_level("outfile", print_);
    }
}
void DFJKGrad::compute_gradient() {
    if (!do_J_ && !do_K_ && !do_wK_) return;

    if (!(Ca_ && Cb_ && Da_ && Db_ && Dt_)) throw PSIEXCEPTION("Occupation/Density not set");

    // => Set up gradients <= //
    int natom = primary_->molecule()->natom();
    gradients_.clear();
    if (do_J_) {
        gradients_["Coulomb"] = std::make_shared<Matrix>("Coulomb Gradient", natom, 3);
    }
    if (do_K_) {
        gradients_["Exchange"] = std::make_shared<Matrix>("Exchange Gradient", natom, 3);
    }
    if (do_wK_) {
        // throw PSIEXCEPTION("Exchange,LR gradients are not currently available with DF.");
        gradients_["Exchange,LR"] = std::make_shared<Matrix>("Exchange,LR Gradient", natom, 3);
    }

#ifdef USING_BrianQC
    if (brianEnable) {
        double threshold = cutoff_ * 1e-2;
        brianCOMSetPrecisionThresholds(&brianCookie, &threshold);
        checkBrian();
    }
#endif

    // => Open temp files <= //
    psio_->open(unit_a_, PSIO_OPEN_NEW);
    psio_->open(unit_b_, PSIO_OPEN_NEW);
    psio_->open(unit_c_, PSIO_OPEN_NEW);

    // => Gradient Construction: Get in there and kill 'em all! <= //

    // Using

    // d Minv          d M
    // ------ = -Minv ----- Minv
    //   dx             dx

    // we get

    // d (mn|w|A) Minv[A][B] (B|rs)
    // ---------------------------- =
    //             dx
    //                              x
    //                      (mn|w|A)  Minv[A][B] (B|rs)

    //                                            x
    //                   -  (mn|w|A) Minv[A][B] M[B][C] Minv[C][D] (D|rs)

    //                                                 x
    //                   +  (mn|w|A)  Minv[A][B] (B|rs)

    // c_B = (B|pq) D_pq
    // (B|ij) = (B|pq) C_pi C_qi
    timer_on("JKGrad: Amn");
    build_Amn_terms();
    timer_off("JKGrad: Amn");

    // (B|w|ij) = (B|w|pq) C_pi C_qi
    timer_on("JKGrad: Awmn");
    build_Amn_lr_terms();
    timer_off("JKGrad: Awmn");

    // c_A = (A|B)^-1 c_B
    // (A|ij) = (A|B)^-1 (B|ij)
    // (A|w|ij) = (A|B)^-1 (B|w|ij)
    timer_on("JKGrad: AB");
    build_AB_inv_terms();
    timer_off("JKGrad: AB");

    // W_AB = (A|ij) (B|ij)
    // V_AB = 0.5 * [(A|w|ij) (B|ij) + (A|ij) (B|w|ij)]
    timer_on("JKGrad: UV");
    build_UV_terms();
    timer_off("JKGrad: UV");

    //  J^x = 0.5 * (A|B)^x c_B c_A
    //  K^x = 0.5 * (A|B)^x W_AB
    // wK^x = 0.5 * (A|B)^x V_AB
    timer_on("JKGrad: ABx");
    build_AB_x_terms();
    timer_off("JKGrad: ABx");

    //  (A|pq)   = (A|ij) C_ip C_iq
    //  (A|w|pq) = (A|w|ij) C_ip C_iq
    //  J^x = (A|pq)^x d_A Dt_pq
    //  K^x = (A|pq)^x (A|pq)
    // wK^x = 0.5 * (A|pq)^x (A|w|pq)
    // wK^x = 0.5 * (A|w|pq)^x (A|pq)
    timer_on("JKGrad: Amnx");
    build_Amn_x_terms();
    timer_off("JKGrad: Amnx");

    //  J^x  = 0.5 * (C|D)^x [(C|B)^-1 (B|pq) D_tpq] [(D|A)^-1 (A|rs) Dt_rs]
    //  J^x += (A|pq)^x D_pq  [(A|B)^-1 (B|rs) Dt_rs]

    //  K^x  = 0.5 * (A|B)^x (ij|A)(A|C)^-1(C|B)^-1(B|ij)
    //  K^x += (A|pq)^x (A|pq)

    // wK^x  = 0.5 * (A|B)^x [(ij|A)(A|C)^-1] [(C|B)^-1(B|w|ij)]
    // wK^x += 0.5 * (A|pq)^x (A|w|pq)
    // wK^x += 0.5 * (A|w|pq)^x (A|pq)

    // Printing
    // gradients_["Coulomb"]->print();
    // if (do_K_) {
    //     gradients_["Exchange"]->print();
    // }
    // if (do_wK_) {
    //     gradients_["Exchange,LR"]->print();
    // }

    // => Close temp files <= //
    psio_->close(unit_a_, 0);
    psio_->close(unit_b_, 0);
    psio_->close(unit_c_, 0);
}
std::vector<int> DFJKGrad::auxiliary_blocks(size_t max_rows) const {
    std::vector<int> Pstarts = {0};
    size_t counter = 0;
    for (int P = 0; P < auxiliary_->nshell(); P++) {
        const size_t nP = auxiliary_->shell(P).nfunction();
        if (counter > 0 && counter + nP > max_rows) {
            counter = 0;
            Pstarts.push_back(P);
        }
        counter += nP;
    }
    Pstarts.push_back(auxiliary_->nshell());
    return Pstarts;
}
void DFJKGrad::transform_Amn(const std::vector<std::shared_ptr<TwoBodyAOInt>>& eri, const std::string& label,
                             bool with_orbitals, double* c) {
    const size_t nso = primary_->nbf();
    const size_t naux = auxiliary_->nbf();
    const size_t maxP = auxiliary_->max_function_per_shell();
    const auto& shell_pairs = eri[0]->shell_pairs();
    double** Dtp = Dt_->pointer();

    // Spin cases: orbitals, number of occupied orbitals, and where to write
    struct Spin {
        double** Cp;
        size_t nocc;
        size_t unit;
        psio_address next;
        std::vector<double> Aij;
    };
    std::vector<Spin> spins;
    if (with_orbitals) {
        spins.push_back({Ca_->pointer(), static_cast<size_t>(Ca_->colspi()[0]), unit_a_, PSIO_ZERO, {}});
        if (Ca_ != Cb_) {
            spins.push_back({Cb_->pointer(), static_cast<size_t>(Cb_->colspi()[0]), unit_b_, PSIO_ZERO, {}});
        }
    }
    size_t max_nocc = 0, row_cost = 0;
    for (const auto& spin : spins) {
        max_nocc = std::max(max_nocc, spin.nocc);
        row_cost += spin.nocc * spin.nocc;
    }

    // => Memory Constraints <= //

    // (A|mn) is only held for one shell of A per thread. The transformed integrals are striped to disk.
    const size_t fixed = df_ints_num_threads_ * (maxP * nso * nso + nso * max_nocc);
    size_t max_rows = naux;
    if (row_cost > 0) max_rows = std::min(naux, memory_ > fixed ? (memory_ - fixed) / row_cost : 0);
    max_rows = std::max(max_rows, maxP);
    for (auto& spin : spins) spin.Aij.resize(max_rows * spin.nocc * spin.nocc);
    const auto Pstarts = auxiliary_blocks(max_rows);

    // => Master Loop <= //

    for (size_t block = 0; block + 1 < Pstarts.size(); block++) {
        const int Pstart = Pstarts[block];
        const int Pstop = Pstarts[block + 1];
        const size_t pstart = auxiliary_->shell(Pstart).function_index();
        const size_t pstop = (Pstop == auxiliary_->nshell() ? naux : auxiliary_->shell(Pstop).function_index());

#pragma omp parallel num_threads(df_ints_num_threads_)
        {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif
            std::vector<double> Amn(maxP * nso * nso);
            std::vector<double> Ami(nso * max_nocc);

#pragma omp for schedule(dynamic)
            for (int P = Pstart; P < Pstop; P++) {
                const size_t nP = auxiliary_->shell(P).nfunction();
                const size_t oP = auxiliary_->shell(P).function_index();

                // > (A|mn) < //
                std::fill_n(Amn.begin(), nP * nso * nso, 0.0);
                for (const auto& MN : shell_pairs) {
                    if (!eri[thread]->compute_shell(P, 0, MN.first, MN.second)) continue;
                    const double* buffer = eri[thread]->buffer();
                    const size_t nM = primary_->shell(MN.first).nfunction();
                    const size_t oM = primary_->shell(MN.first).function_index();
                    const size_t nN = primary_->shell(MN.second).nfunction();
                    const size_t oN = primary_->shell(MN.second).function_index();
                    for (size_t p = 0; p < nP; p++) {
                        double* Amnp = &Amn[p * nso * nso];
                        for (size_t m = oM; m < oM + nM; m++) {
                            for (size_t n = oN; n < oN + nN; n++) {
                                Amnp[m * nso + n] = Amnp[n * nso + m] = *buffer++;
                            }
                        }
                    }
                }

                for (size_t p = 0; p < nP; p++) {
                    double* Amnp = &Amn[p * nso * nso];

                    // > (A|mn) D_mn -> c_A < //
                    if (c) c[oP + p] = C_DDOT(nso * nso, Amnp, 1, Dtp[0], 1);

                    for (auto& spin : spins) {
                        const size_t nocc = spin.nocc;
                        if (nocc == 0) continue;
                        // > (A|mn) C_ni -> (A|mi) < //
                        C_DGEMM('N', 'N', nso, nocc, nso, 1.0, Amnp, nso, spin.Cp[0], nocc, 0.0, Ami.data(), nocc);
                        // > (A|mi) C_mj -> (A|ij) < //
                        C_DGEMM('T', 'N', nocc, nocc, nso, 1.0, Ami.data(), nocc, spin.Cp[0], nocc, 0.0,
                                &spin.Aij[(oP + p - pstart) * nocc * nocc], nocc);
                    }
                }
            }
        }

        // > Stripe < //
        for (auto& spin : spins) {
            psio_->write(spin.unit, label.c_str(), (char*)spin.Aij.data(),
                         sizeof(double) * (pstop - pstart) * spin.nocc * spin.nocc, spin.next, &spin.next);
        }
    }
}
void DFJKGrad::build_Amn_terms() {
    auto rifactory = std::make_shared<IntegralFactory>(auxiliary_, BasisSet::zero_ao_basis_set(), primary_, primary_);
    std::vector<std::shared_ptr<TwoBodyAOInt>> eri(df_ints_num_threads_);
    eri[0] = std::shared_ptr<TwoBodyAOInt>(rifactory->eri());
    for (int t = 1; t < df_ints_num_threads_; t++) {
        eri[t] = std::shared_ptr<TwoBodyAOInt>(eri.front()->clone());
    }

    std::vector<double> c(do_J_ ? auxiliary_->nbf() : 0);
    transform_Amn(eri, "(A|ij)", do_K_ || do_wK_, do_J_ ? c.data() : nullptr);
    if (do_J_) {
        psio_->write_entry(unit_c_, "c", (char*)c.data(), sizeof(double) * c.size());
    }
}
void DFJKGrad::build_Amn_lr_terms() {
    if (!do_wK_) return;

    auto rifactory = std::make_shared<IntegralFactory>(auxiliary_, BasisSet::zero_ao_basis_set(), primary_, primary_);
    std::vector<std::shared_ptr<TwoBodyAOInt>> eri;
    for (int t = 0; t < df_ints_num_threads_; t++) {
        eri.push_back(std::shared_ptr<TwoBodyAOInt>(rifactory->erf_eri(omega_)));
    }
    transform_Amn(eri, "(A|w|ij)", true, nullptr);
}
void DFJKGrad::build_AB_inv_terms() {
    // => Sizing <= //

    int naux = auxiliary_->nbf();
    int na = Ca_->colspi()[0];
    int nb = Cb_->colspi()[0];

    bool restricted = (Ca_ == Cb_);

    // => Fitting Metric Full Inverse <= //

    auto metric = std::make_shared<FittingMetric>(auxiliary_, true);
    metric->form_full_eig_inverse(condition_);
    SharedMatrix J = metric->get_metric();
    double** Jp = J->pointer();

    // => d_A = (A|B)^{-1} c_B <= //
    if (do_J_) {
        auto c = std::make_shared<Vector>("c", naux);
        auto d = std::make_shared<Vector>("d", naux);
        double* cp = c->pointer();
        double* dp = d->pointer();

        psio_->read_entry(unit_c_, "c", (char*)cp, sizeof(double) * naux);

        C_DGEMV('N', naux, naux, 1.0, Jp[0], naux, cp, 1, 0.0, dp, 1);

        psio_->write_entry(unit_c_, "c", (char*)dp, sizeof(double) * naux);
    }

    if (!(do_K_ || do_wK_)) return;

    int max_cols;
    size_t effective_memory = memory_ - 1L * naux * naux;
    size_t col_cost = 2L * naux;
    size_t cols = effective_memory / col_cost;
    cols = (cols > na * (size_t)na ? na * (size_t)na : cols);
    cols = (cols < na ? na : cols);
    max_cols = (int)cols;

    auto Aij = std::make_shared<Matrix>("Aij", naux, max_cols);
    auto Bij = std::make_shared<Matrix>("Bij", naux, max_cols);
    double** Aijp = Aij->pointer();
    double** Bijp = Bij->pointer();

    // K and wK 3 index temps
    std::vector<std::string> buffers;
    buffers.push_back("(A|ij)");
    if (do_wK_) buffers.push_back("(A|w|ij)");

    // Units and sizing for alpha/beta
    std::vector<std::pair<size_t, size_t>> us_vec;
    us_vec.push_back(std::make_pair(unit_a_, na));
    if (!restricted) us_vec.push_back(std::make_pair(unit_b_, nb));

    // Transform all three index buffers (A|B)(B|ij) -> (A|ij)
    for (const auto& buff_name : buffers) {
        for (const auto& us : us_vec) {
            size_t unit_name = us.first;
            size_t nmo_size = us.second;
            size_t nmo_size2 = nmo_size * nmo_size;
            // printf("%s | %zu %zu\n", buff_name.c_str(), unit_name, nmo_size);

            psio_address next_Aija = PSIO_ZERO;

            for (long int ij = 0L; ij < nmo_size2; ij += max_cols) {
                int ncols = (ij + max_cols >= nmo_size2 ? nmo_size2 - ij : max_cols);

                // > Read < //
                for (int Q = 0; Q < naux; Q++) {
                    next_Aija = psio_get_address(PSIO_ZERO, sizeof(double) * (Q * (size_t)nmo_size2 + ij));
                    psio_->read(unit_name, buff_name.c_str(), (char*)Aijp[Q], sizeof(double) * ncols, next_Aija,
                                &next_Aija);
                }

                // > GEMM <//
                C_DGEMM('N', 'N', naux, ncols, naux, 1.0, Jp[0], naux, Aijp[0], max_cols, 0.0, Bijp[0], max_cols);

                // > Stripe < //
                for (int Q = 0; Q < naux; Q++) {
                    next_Aija = psio_get_address(PSIO_ZERO, sizeof(double) * (Q * (size_t)nmo_size2 + ij));
                    psio_->write(unit_name, buff_name.c_str(), (char*)Bijp[Q], sizeof(double) * ncols, next_Aija,
                                 &next_Aija);
                }
            }
        }
    }
}
void DFJKGrad::build_UV_terms() {
    if (!(do_K_ || do_wK_)) return;

    // => Sizing <= //

    int naux = auxiliary_->nbf();
    int na = Ca_->colspi()[0];
    int nb = Cb_->colspi()[0];

    bool restricted = (Ca_ == Cb_);

    auto V = std::make_shared<Matrix>("W", naux, naux);
    double** Vp = V->pointer();

    // => Memory Constraints <= //

    int max_rows;
    size_t row_cost = 2L * na * (size_t)na;
    size_t rows = memory_ / row_cost;
    rows = (rows > naux ? naux : rows);
    rows = (rows < 1L ? 1L : rows);
    max_rows = (int)rows;

    // => Temporary Buffers <= //

    auto Aij = std::make_shared<Matrix>("Aij", max_rows, na * (size_t)na);
    auto Bij = std::make_shared<Matrix>("Bij", max_rows, na * (size_t)na);
    double** Aijp = Aij->pointer();
    double** Bijp = Bij->pointer();

    // => V < = //

    // > Alpha < //
    if (true) {
        psio_address next_Aij = PSIO_ZERO;
        for (int P = 0; P < naux; P += max_rows) {
            psio_address next_Bij = PSIO_ZERO;
            int nP = (P + max_rows >= naux ? naux - P : max_rows);
            psio_->read(unit_a_, "(A|ij)", (char*)Aijp[0], sizeof(double) * nP * na * na, next_Aij, &next_Aij);
            for (int Q = 0; Q < naux; Q += max_rows) {
                int nQ = (Q + max_rows >= naux ? naux - Q : max_rows);
                psio_->read(unit_a_, "(A|ij)", (char*)Bijp[0], sizeof(double) * nQ * na * na, next_Bij, &next_Bij);

                C_DGEMM('N', 'T', nP, nQ, na * (size_t)na, 1.0, Aijp[0], na * (size_t)na, Bijp[0], na * (size_t)na, 0.0,
                        &Vp[P][Q], naux);
            }
        }
    }
    // > Beta < //
    if (!restricted) {
        psio_address next_Aij = PSIO_ZERO;
        for (int P = 0; P < naux; P += max_rows) {
            psio_address next_Bij = PSIO_ZERO;
            int nP = (P + max_rows >= naux ? naux - P : max_rows);
            psio_->read(unit_b_, "(A|ij)", (char*)Aijp[0], sizeof(double) * nP * nb * nb, next_Aij, &next_Aij);
            for (int Q = 0; Q < naux; Q += max_rows) {
                int nQ = (Q + max_rows >= naux ? naux - Q : max_rows);
                psio_->read(unit_b_, "(A|ij)", (char*)Bijp[0], sizeof(double) * nQ * nb * nb, next_Bij, &next_Bij);

                C_DGEMM('N', 'T', nP, nQ, nb * (size_t)nb, 1.0, Aijp[0], nb * (size_t)nb, Bijp[0], nb * (size_t)nb, 1.0,
                        &Vp[P][Q], naux);
            }
        }
    } else {
        V->scale(2.0);
    }
    psio_->write_entry(unit_c_, "V", (char*)Vp[0], sizeof(double) * naux * naux);

    if (!do_wK_) return;

    // => W < = //
    V->zero();

    // > Alpha < //
    if (true) {
        psio_address next_Aij = PSIO_ZERO;
        for (int P = 0; P < naux; P += max_rows) {
            psio_address next_Bij = PSIO_ZERO;
            int nP = (P + max_rows >= naux ? naux - P : max_rows);
            psio_->read(unit_a_, "(A|ij)", (char*)Aijp[0], sizeof(double) * nP * na * na, next_Aij, &next_Aij);
            for (int Q = 0; Q < naux; Q += max_rows) {
                int nQ = (Q + max_rows >= naux ? naux - Q : max_rows);
                psio_->read(unit_a_, "(A|w|ij)", (char*)Bijp[0], sizeof(double) * nQ * na * na, next_Bij, &next_Bij);

                C_DGEMM('N', 'T', nP, nQ, na * (size_t)na, 1.0, Aijp[0], na * (size_t)na, Bijp[0], na * (size_t)na, 0.0,
                        &Vp[P][Q], naux);
            }
        }
    }
    // > Beta < //
    if (!restricted) {
        psio_address next_Aij = PSIO_ZERO;
        for (int P = 0; P < naux; P += max_rows) {
            psio_address next_Bij = PSIO_ZERO;
            int nP = (P + max_rows >= naux ? naux - P : max_rows);
            psio_->read(unit_b_, "(A|ij)", (char*)Aijp[0], sizeof(double) * nP * nb * nb, next_Aij, &next_Aij);
            for (int Q = 0; Q < naux; Q += max_rows) {
                int nQ = (Q + max_rows >= naux ? naux - Q : max_rows);
                psio_->read(unit_b_, "(A|w|ij)", (char*)Bijp[0], sizeof(double) * nQ * nb * nb, next_Bij, &next_Bij);

                C_DGEMM('N', 'T', nP, nQ, nb * (size_t)nb, 1.0, Aijp[0], nb * (size_t)nb, Bijp[0], nb * (size_t)nb, 1.0,
                        &Vp[P][Q], naux);
            }
        }
    } else {
        V->scale(2.0);
    }
    V->hermitivitize();
    psio_->write_entry(unit_c_, "W", (char*)Vp[0], sizeof(double) * naux * naux);
}

void DFJKGrad::build_AB_x_terms()
{
    auto naux = auxiliary_->nbf();

    std::map<std::string, SharedMatrix> densities;

    if (do_J_) {
        auto d = std::make_shared<Vector>("d", naux);
        auto dp = d->pointer();
        psio_->read_entry(unit_c_, "c", (char*) dp, sizeof(double) * naux);
        auto D = std::make_shared<Matrix>("D", naux, naux);
        auto Dp = D->pointer();
        C_DGER(naux, naux, 1, dp, 1, dp, 1, Dp[0], naux);
        densities["Coulomb"] = D;
    }
    if (do_K_) {
        auto V = std::make_shared<Matrix>("V", naux, naux);
        auto Vp = V->pointer();
        psio_->read_entry(unit_c_, "V", (char*) Vp[0], sizeof(double) * naux * naux);
        densities["Exchange"] = V;
    }
    if (do_wK_) {
        auto W = std::make_shared<Matrix>("W", naux, naux);
        auto Wp = W->pointer();
        psio_->read_entry(unit_c_, "W", (char*) Wp[0], sizeof(double) * naux * naux);
        densities["Exchange,LR"] = W;
    }

    auto results = mints_->metric_grad(densities, "DF_BASIS_SCF");

    for (const auto& kv: results) {
        gradients_[kv.first] = kv.second;
    }
}
void DFJKGrad::build_Amn_x_terms() {
    // => Sizing <= //

    const int natom = primary_->molecule()->natom();
    const size_t nso = primary_->nbf();
    const size_t naux = auxiliary_->nbf();
    const size_t maxP = auxiliary_->max_function_per_shell();
    const bool restricted = (Ca_ == Cb_);
    const bool do_exchange = do_K_ || do_wK_;

    // => Integrals <= //

    auto rifactory = std::make_shared<IntegralFactory>(auxiliary_, BasisSet::zero_ao_basis_set(), primary_, primary_);
    std::vector<std::shared_ptr<TwoBodyAOInt>> eri(df_ints_num_threads_);
    std::vector<std::shared_ptr<TwoBodyAOInt>> omega_eri(df_ints_num_threads_);
    eri[0] = std::shared_ptr<TwoBodyAOInt>(rifactory->eri(1));
    if (do_wK_) {
        omega_eri[0] = std::shared_ptr<TwoBodyAOInt>(rifactory->erf_eri(omega_, 1));
    }
    for (int t = 1; t < df_ints_num_threads_; t++) {
        eri[t] = std::shared_ptr<TwoBodyAOInt>(eri.front()->clone());
        if (do_wK_) {
            omega_eri[t] = std::shared_ptr<TwoBodyAOInt>(omega_eri.front()->clone());
        }
    }

    const auto& shell_pairs = eri[0]->shell_pairs();

    // => Figure out required transforms <= //

    // Fitted (A|ij) to back-transform to the AO basis
    struct Transform {
        double** Cp;
        size_t nocc;
        size_t unit;
        std::string label;
        bool lr;  // (A|w|ij) instead of (A|ij)
        psio_address next;
        std::vector<double> Aij;
    };
    std::vector<Transform> transforms;
    size_t max_nocc = 0, row_cost = 0;
    if (do_exchange) {
        const size_t na = Ca_->colspi()[0];
        const size_t nb = Cb_->colspi()[0];
        for (bool lr : {false, true}) {
            if (lr && !do_wK_) continue;
            const std::string label = lr ? "(A|w|ij)" : "(A|ij)";
            transforms.push_back({Ca_->pointer(), na, unit_a_, label, lr, PSIO_ZERO, {}});
            // skip if there are no beta electrons
            if (!restricted && nb > 0) transforms.push_back({Cb_->pointer(), nb, unit_b_, label, lr, PSIO_ZERO, {}});
        }
        for (const auto& trans : transforms) {
            max_nocc = std::max(max_nocc, trans.nocc);
            row_cost += trans.nocc * trans.nocc;
        }
    }

    // => Memory Constraints <= //

    // Quantities with two AO indices are only held for one auxiliary shell per thread
    const size_t fixed = do_exchange
                             ? df_ints_num_threads_ * ((do_wK_ ? 2 : 1) * maxP * nso * nso + nso * max_nocc)
                             : 0;
    size_t max_rows = naux;
    if (row_cost > 0) max_rows = std::min(naux, memory_ > fixed ? (memory_ - fixed) / row_cost : 0);
    max_rows = std::max(max_rows, maxP);
    for (auto& trans : transforms) trans.Aij.resize(max_rows * trans.nocc * trans.nocc);
    const auto Pstarts = auxiliary_blocks(max_rows);

    std::vector<double> d(do_J_ ? naux : 0);
    if (do_J_) {
        psio_->read_entry(unit_c_, "c", (char*)d.data(), sizeof(double) * naux);
    }
    double** Dtp = Dt_->pointer();

    // => Temporary Gradients <= //

    std::vector<SharedMatrix> Jtemps;
    std::vector<SharedMatrix> Ktemps;
    std::vector<SharedMatrix> wKtemps;
    for (int t = 0; t < df_ints_num_threads_; t++) {
        Jtemps.push_back(std::make_shared<Matrix>("Jtemp", natom, 3));
        Ktemps.push_back(std::make_shared<Matrix>("Ktemp", natom, 3));
        wKtemps.push_back(std::make_shared<Matrix>("wKtemp", natom, 3));
    }

    // => R/U doubling factor <= //

    const double factor = (restricted ? 2.0 : 1.0);

    // Contract the derivatives with respect to the centers of M and N with gamma. Translational invariance gives the
    // derivative with respect to the center of P.
    auto contract = [](const TwoBodyAOInt& ints, int aP, int aM, int aN, const std::vector<double>& gamma,
                       double scale, double** gradp) {
        const auto& buffers = ints.buffers();
        const size_t size = gamma.size();
        const double* gammap = gamma.data();
        for (int xyz = 0; xyz < 3; xyz++) {
            const double* Mx = buffers[3 + xyz];
            const double* Nx = buffers[6 + xyz];
            double valM = 0.0, valN = 0.0;
#pragma omp simd reduction(+ : valM, valN)
            for (size_t i = 0; i < size; i++) {
                valM += gammap[i] * Mx[i];
                valN += gammap[i] * Nx[i];
            }
            gradp[aM][xyz] += scale * valM;
            gradp[aN][xyz] += scale * valN;
            gradp[aP][xyz] -= scale * (valM + valN);
        }
    };

    // => Master Loop <= //

    for (size_t block = 0; block + 1 < Pstarts.size(); block++) {
        const int Pstart = Pstarts[block];
        const int Pstop = Pstarts[block + 1];
        const size_t pstart = auxiliary_->shell(Pstart).function_index();
        const size_t pstop = (Pstop == auxiliary_->nshell() ? naux : auxiliary_->shell(Pstop).function_index());

        // > Stripe < //
        for (auto& trans : transforms) {
            psio_->read(trans.unit, trans.label.c_str(), (char*)trans.Aij.data(),
                        sizeof(double) * (pstop - pstart) * trans.nocc * trans.nocc, trans.next, &trans.next);
        }

#pragma omp parallel num_threads(df_ints_num_threads_)
        {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif
            // (A|mn) and (A|w|mn), summed over spin
            std::vector<double> Kmn(do_exchange ? maxP * nso * nso : 0);
            std::vector<double> wKmn(do_wK_ ? maxP * nso * nso : 0);
            std::vector<double> Ami(nso * max_nocc);
            std::vector<double> gammaJ, gammaK, gammawK;

#pragma omp for schedule(dynamic)
            for (int P = Pstart; P < Pstop; P++) {
                const size_t nP = auxiliary_->shell(P).nfunction();
                const size_t oP = auxiliary_->shell(P).function_index();
                const int aP = auxiliary_->shell(P).ncenter();

                // => J_mn^A <= //
                std::fill(Kmn.begin(), Kmn.end(), 0.0);
                std::fill(wKmn.begin(), wKmn.end(), 0.0);
                for (auto& trans : transforms) {
                    const size_t nocc = trans.nocc;
                    if (nocc == 0) continue;
                    for (size_t p = 0; p < nP; p++) {
                        // > (A|ij) C_mi -> (A|mj) < //
                        C_DGEMM('N', 'N', nso, nocc, nocc, 1.0, trans.Cp[0], nocc,
                                &trans.Aij[(oP + p - pstart) * nocc * nocc], nocc, 0.0, Ami.data(), nocc);
                        // > (A|mj) C_nj -> (A|mn) < //
                        C_DGEMM('N', 'T', nso, nso, nocc, factor, Ami.data(), nocc, trans.Cp[0], nocc, 1.0,
                                (trans.lr ? wKmn.data() : Kmn.data()) + p * nso * nso, nso);
                    }
                }

                // > Integrals < //
                for (const auto& MN : shell_pairs) {
                    const auto& shellM = primary_->shell(MN.first);
                    const auto& shellN = primary_->shell(MN.second);
                    const size_t nM = shellM.nfunction(), oM = shellM.function_index();
                    const size_t nN = shellN.nfunction(), oN = shellN.function_index();
                    const int aM = shellM.ncenter(), aN = shellN.ncenter();
                    const double perm = (MN.first == MN.second ? 1.0 : 2.0);

                    gammaJ.clear();
                    gammaK.clear();
                    gammawK.clear();
                    for (size_t p = 0; p < nP; p++) {
                        for (size_t m = oM; m < oM + nM; m++) {
                            const size_t row = (p * nso + m) * nso + oN;
                            if (do_J_) {
                                const double val = perm * d[oP + p];
                                for (size_t n = 0; n < nN; n++) gammaJ.push_back(val * Dtp[m][oN + n]);
                            }
                            if (do_exchange) gammaK.insert(gammaK.end(), &Kmn[row], &Kmn[row] + nN);
                            if (do_wK_) gammawK.insert(gammawK.end(), &wKmn[row], &wKmn[row] + nN);
                        }
                    }

                    if (eri[thread]->compute_shell_deriv1(P, 0, MN.first, MN.second)) {
                        const auto& ints = *eri[thread];
                        //  J^x = (A|pq)^x d_A Dt_pq
                        if (do_J_) contract(ints, aP, aM, aN, gammaJ, 1.0, Jtemps[thread]->pointer());
                        //  K^x = (A|pq)^x (A|pq)
                        if (do_K_) contract(ints, aP, aM, aN, gammaK, perm, Ktemps[thread]->pointer());
                        // wK^x = 0.5 * (A|pq)^x (A|w|pq)
                        if (do_wK_) contract(ints, aP, aM, aN, gammawK, 0.5 * perm, wKtemps[thread]->pointer());
                    }
                    //  wK^x = 0.5 * (A|w|pq)^x (A|pq)
                    if (do_wK_ && omega_eri[thread]->compute_shell_deriv1(P, 0, MN.first, MN.second)) {
                        contract(*omega_eri[thread], aP, aM, aN, gammaK, 0.5 * perm, wKtemps[thread]->pointer());
                    }
                }
            }
        }
    }

    // => Temporary Gradient Reduction <= //

    for (int t = 0; t < df_ints_num_threads_; t++) {
        if (do_J_) gradients_["Coulomb"]->add(Jtemps[t]);
        if (do_K_) gradients_["Exchange"]->add(Ktemps[t]);
        if (do_wK_) gradients_["Exchange,LR"]->add(wKtemps[t]);
    }
}

void DFJKGrad::compute_hessian() {
    // clang-format off
    /*
     * If we define Minv as the inverse metric matrix, and use the identity
     *
     *    d Minv          d M
     *    ------ = -Minv ----- Minv
     *      dx             dx
     *
     * then we get
     *
     *    d (mn|A) Minv[A][B] (B|rs)           x                                          x
     *    -------------------------- = 2 (mn|A)  Minv[A][B] (B|rs)  -  (mn|A) Minv[A][B] M[B][C] Minv[C][D] (D|rs)
     *                dx
     *
     * whose 2 terms we call term1 and term2, respectively.  Indices {m,n,r,s} refer to AOs,
     * while {A,B,C,D...} are aux basis indices.  The superscripts are just a shorthand for derivatives.  Expanding to get second derivatives, we have
     *
     *    d term1           xy                               x             y                                    x                 y
     *    ------- = 2 (mn|A)   Minv[A][B] (B|rs)  -  2 (mn|A)  Minv[A][B] M[B][C] Minv[C][D] (D|rs)  +  2 (mn|A) Minv[A][B] (B|rs)
     *       dy
     *
     *    d term2            y             x                                                 y                  x                                                 xy
     *    ------- = -2 (mn|A)  Minv[A][B] M[B][C] Minv[C][D] (D|rs)  +  2 (mn|A) Minv[A][B] M[B][C] Minv[C][D] M[D][E] Minv[E][F] (F|rs)  -  2 (mn|A) Minv[A][B] M[B][C] Minv[C][D] (D|rs)
     *       dy
     *
     * Note that the second term from term1 and the first from term2 are the same, leaving us with 5 terms to implement.
     * The three terms without second derivatives form a complete square; see below. (P|mn) is never stored: it is
     * transformed to the occupied space as it is computed, so that the first-derivative intermediates dominate the memory.
     *
     * Andy Simmonett (07/16)
     *
     */
     // clang-format on

    // => Set up hessians <= //
    int natom = primary_->molecule()->natom();
    hessians_.clear();
    double** JHessp = nullptr;
    double** KHessp = nullptr;
    if (do_J_) {
        hessians_["Coulomb"] = std::make_shared<Matrix>("Coulomb Hessian", 3 * natom, 3 * natom);
        JHessp = hessians_["Coulomb"]->pointer();
    }
    if (do_K_) {
        hessians_["Exchange"] = std::make_shared<Matrix>("Exchange Hessian", 3 * natom, 3 * natom);
        KHessp = hessians_["Exchange"]->pointer();
    }
    if (do_wK_) {
        hessians_["Exchange,LR"] = std::make_shared<Matrix>("Exchange,LR Hessian", 3 * natom, 3 * natom);
    }

    const bool same_ab = (Ca_ == Cb_);

    const size_t np = auxiliary_->nbf();
    const size_t nso = primary_->nbf();
    const int nauxshell = auxiliary_->nshell();
    const int nthread = df_ints_num_threads_;
    double** Dtp = Dt_->pointer();

    const DFDerivHelper helper(primary_, auxiliary_, condition_, nthread);

    // => Fitted densities <= //

    // Spin cases for which exchange is needed
    std::vector<DFDerivHelper::Orbitals> occ;
    if (do_K_) {
        occ.push_back({Ca_->pointer()[0], Ca_->colspi()[0]});
        if (!same_ab && Cb_->colspi()[0] > 0) occ.push_back({Cb_->pointer()[0], Cb_->colspi()[0]});
    }
    const size_t nspin = occ.size();
    std::vector<int> noccs;
    std::vector<size_t> nij;
    for (const auto& orbitals : occ) {
        noccs.push_back(orbitals.ncol);
        nij.push_back(DFDerivHelper::npair(orbitals.ncol, true));
    }

    // c[A] = (A|mn) D[m][n]
    std::vector<double> c(np);
    // b[A][ij] = Minv[A][B] (B|ij), with packed ij
    std::vector<std::vector<double>> b(nspin);
    for (size_t s = 0; s < nspin; ++s) b[s].resize(np * nij[s]);
    helper.for_each_ints([&](int thread, int P, const double* h) {
        const size_t nP = auxiliary_->shell(P).nfunction();
        const size_t oP = auxiliary_->shell(P).function_index();
        for (size_t p = 0; p < nP; ++p) {
            double* hp = const_cast<double*>(h) + p * nso * nso;
            c[oP + p] = C_DDOT(nso * nso, Dtp[0], 1, hp, 1);
            for (size_t s = 0; s < nspin; ++s) {
                const size_t n = noccs[s];
                std::vector<double> half(nso * n), full(n * n);
                C_DGEMM('N', 'N', nso, n, nso, 1.0, hp, nso, occ[s].C, n, 0.0, half.data(), n);
                C_DGEMM('T', 'N', n, n, nso, 1.0, occ[s].C, n, half.data(), n, 0.0, full.data(), n);
                double* target = b[s].data() + (oP + p) * nij[s];
                std::fill_n(target, nij[s], 0.0);
                DFDerivHelper::add_pairs(n, true, 1.0, full.data(), target);
            }
        }
    });
    // d[A] = Minv[A][B] c[B]
    const std::vector<double> d = helper.fit_density(c);
    // D[A][B] = b[A][ij] b[B][ij], summed over spin
    auto D_PQ = std::make_shared<Matrix>("b[P][ij] b[Q][ij]", np, np);
    double** D_PQp = D_PQ->pointer();
    for (size_t s = 0; s < nspin; ++s) {
        std::vector<double> fitted(np * nij[s]);
        C_DGEMM('N', 'N', np, nij[s], np, 1.0, helper.Minv()[0], np, b[s].data(), nij[s], 0.0, fitted.data(), nij[s]);
        b[s].swap(fitted);
        C_DGEMM('N', 'T', np, np, nij[s], 1.0, b[s].data(), nij[s], b[s].data(), nij[s], 1.0, D_PQp[0], np);
    }

    // => Second-derivative integrals <= //

    // Per-thread Hessian accumulators: each integral batch contributes to the elements of all of its centers
    std::vector<std::shared_ptr<Matrix>> JHess_local(nthread), KHess_local(nthread);
    for (int t = 0; t < nthread; t++) {
        JHess_local[t] = std::make_shared<Matrix>("JHess local", 3 * natom, 3 * natom);
        KHess_local[t] = std::make_shared<Matrix>("KHess local", 3 * natom, 3 * natom);
    }

    // Contract the derivative buffers, i.e. the upper triangle of second derivatives with respect to the listed
    // centers, with gamma. An off-diagonal pair for one and the same coordinate counts twice.
    auto contract = [](const std::vector<const double*>& buffers, const std::vector<int>& centers, size_t size,
                       const double* gamma, double** Hess) {
        const int ncoord = 3 * centers.size();
        size_t index = 0;
        for (int x = 0; x < ncoord; ++x) {
            const int row = 3 * centers[x / 3] + x % 3;
            for (int y = x; y < ncoord; ++y) {
                const int col = 3 * centers[y / 3] + y % 3;
                const double* buffer = buffers[index++];
                double value = 0.0;
#pragma omp simd reduction(+ : value)
                for (size_t i = 0; i < size; ++i) value += gamma[i] * buffer[i];
                Hess[row][col] += (x != y && row == col) ? 2.0 * value : value;
            }
        }
    };

    auto Pmnfactory = std::make_shared<IntegralFactory>(auxiliary_, BasisSet::zero_ao_basis_set(), primary_, primary_);
    auto PQfactory = std::make_shared<IntegralFactory>(auxiliary_, BasisSet::zero_ao_basis_set(), auxiliary_,
                                                       BasisSet::zero_ao_basis_set());
    std::vector<std::shared_ptr<TwoBodyAOInt>> Pmnints(nthread), PQints(nthread);
    Pmnints[0] = std::shared_ptr<TwoBodyAOInt>(Pmnfactory->eri(2));
    PQints[0] = std::shared_ptr<TwoBodyAOInt>(PQfactory->eri(2));
    for (int t = 1; t < nthread; t++) {
        Pmnints[t] = std::shared_ptr<TwoBodyAOInt>(Pmnints[0]->clone());
        PQints[t] = std::shared_ptr<TwoBodyAOInt>(PQints[0]->clone());
    }
    const auto& shell_pairs = Pmnints[0]->shell_pairs();

    // (P|mn)^xy
#pragma omp parallel num_threads(nthread)
    {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        double** Jp = JHess_local[thread]->pointer();
        double** Kp = KHess_local[thread]->pointer();
        // b[p][m][n] = C[m][i] b[p][ij] C[n][j], summed over spin
        std::vector<double> bmn(do_K_ ? auxiliary_->max_function_per_shell() * nso * nso : 0);
        std::vector<double> full, half, gammaJ, gammaK;

#pragma omp for schedule(dynamic)
        for (int P = 0; P < nauxshell; ++P) {
            const auto& shellP = auxiliary_->shell(P);
            const size_t nP = shellP.nfunction(), oP = shellP.function_index();

            std::fill(bmn.begin(), bmn.end(), 0.0);
            for (size_t s = 0; s < nspin; ++s) {
                const size_t n = noccs[s];
                full.resize(n * n);
                half.resize(nso * n);
                for (size_t p = 0; p < nP; ++p) {
                    DFDerivHelper::expand_pairs(n, true, b[s].data() + (oP + p) * nij[s], full.data());
                    C_DGEMM('N', 'N', nso, n, n, 1.0, occ[s].C, n, full.data(), n, 0.0, half.data(), n);
                    C_DGEMM('N', 'T', nso, nso, n, 1.0, half.data(), n, occ[s].C, n, 1.0, bmn.data() + p * nso * nso, nso);
                }
            }

            for (const auto& MN : shell_pairs) {
                const auto& shellM = primary_->shell(MN.first);
                const auto& shellN = primary_->shell(MN.second);
                const size_t nM = shellM.nfunction(), oM = shellM.function_index();
                const size_t nN = shellN.nfunction(), oN = shellN.function_index();
                if (!Pmnints[thread]->compute_shell_deriv2(P, 0, MN.first, MN.second)) continue;

                // 2.0 from differentiating the product of integrals, and another 2.0 for (P|nm)
                const double scale = MN.first == MN.second ? 2.0 : 4.0;
                gammaJ.clear();
                gammaK.clear();
                for (size_t p = 0; p < nP; ++p) {
                    for (size_t m = oM; m < oM + nM; ++m) {
                        for (size_t n = oN; n < oN + nN; ++n) {
                            gammaJ.push_back(scale * d[oP + p] * Dtp[m][n]);
                            if (do_K_) gammaK.push_back(scale * bmn[(p * nso + m) * nso + n]);
                        }
                    }
                }
                const std::vector<int> centers = {shellP.ncenter(), shellM.ncenter(), shellN.ncenter()};
                const auto& buffers = Pmnints[thread]->buffers();
                contract(buffers, centers, gammaJ.size(), gammaJ.data(), Jp);
                if (do_K_) contract(buffers, centers, gammaK.size(), gammaK.data(), Kp);
            }
        }

        // (P|Q)^xy
#pragma omp for schedule(dynamic)
        for (int P = 0; P < nauxshell; ++P) {
            const auto& shellP = auxiliary_->shell(P);
            const size_t nP = shellP.nfunction(), oP = shellP.function_index();
            for (int Q = 0; Q <= P; ++Q) {
                const auto& shellQ = auxiliary_->shell(Q);
                const size_t nQ = shellQ.nfunction(), oQ = shellQ.function_index();
                if (!PQints[thread]->compute_shell_deriv2(P, 0, Q, 0)) continue;

                const double scale = P == Q ? -1.0 : -2.0;
                gammaJ.clear();
                gammaK.clear();
                for (size_t p = oP; p < oP + nP; ++p) {
                    for (size_t q = oQ; q < oQ + nQ; ++q) {
                        gammaJ.push_back(scale * d[p] * d[q]);
                        if (do_K_) gammaK.push_back(scale * D_PQp[p][q]);
                    }
                }
                const std::vector<int> centers = {shellP.ncenter(), shellQ.ncenter()};
                const auto& buffers = PQints[thread]->buffers();
                contract(buffers, centers, gammaJ.size(), gammaJ.data(), Jp);
                if (do_K_) contract(buffers, centers, gammaK.size(), gammaK.data(), Kp);
            }
        }
    }

    for (auto& h : JHess_local) hessians_["Coulomb"]->add(h);
    if (do_K_) {
        for (auto& h : KHess_local) hessians_["Exchange"]->add(h);
    }

    // Add permutational symmetry components missing from the above
    for (int i = 0; i < 3 * natom; ++i) {
        for (int j = 0; j < i; ++j) {
            JHessp[i][j] = JHessp[j][i] = (JHessp[i][j] + JHessp[j][i]);
            if (do_K_) {
                KHessp[i][j] = KHessp[j][i] = (KHessp[i][j] + KHessp[j][i]);
            }
        }
    }

    // => Products of first derivatives <= //

    // The terms with two first derivatives form a complete square in the intermediates
    //     f^x[A]     = (A|mn)^x D[m][n]        - M[A][B]^x d[B]
    //     F^x[A][ij] = (A|mn)^x C[m][i] C[n][j] - M[A][B]^x b[B][ij]
    // namely 2 f^x[A] Minv[A][B] f^y[B] for J, and similarly for K.
    std::vector<int> slot(natom);
    std::iota(slot.begin(), slot.end(), 0);
    const size_t npert = 3 * natom;
    std::vector<double> f(npert * np, 0.0);
    std::vector<std::vector<double>> F(nspin);
    std::vector<double*> Fp;
    std::vector<const double*> bp;
    for (size_t s = 0; s < nspin; ++s) {
        F[s].assign(npert * np * nij[s], 0.0);
        Fp.push_back(F[s].data());
        bp.push_back(b[s].data());
    }
    std::vector<std::vector<double>> work(nthread);
    helper.for_each_deriv1(std::vector<bool>(natom, true), [&](int thread, int P, const double* h) {
        helper.add_deriv1(P, h, Dtp[0], slot, f.data(), occ, true, Fp, work[thread]);
    });
    helper.add_metric_deriv1(d, slot, f.data(), noccs, true, bp, Fp);

    auto add_square = [&](const std::vector<double>& left, size_t width, double** Hess) {
        const size_t size = np * width;
        std::vector<double> fitted(size);
        for (size_t y = 0; y < npert; ++y) {
            C_DGEMM('N', 'N', np, width, np, 1.0, helper.Minv()[0], np, const_cast<double*>(left.data()) + y * size, width,
                    0.0, fitted.data(), width);
#pragma omp parallel for schedule(dynamic) num_threads(nthread)
            for (size_t x = 0; x <= y; ++x) {
                const double value = 2.0 * C_DDOT(size, left.data() + x * size, 1, fitted.data(), 1);
                Hess[x][y] += value;
                if (x != y) Hess[y][x] += value;
            }
        }
    };
    add_square(f, 1, JHessp);
    for (size_t s = 0; s < nspin; ++s) add_square(F[s], nij[s], KHessp);

    hessians_["Coulomb"]->scale(0.5);
    if (do_K_ && !same_ab) {
        hessians_["Exchange"]->scale(0.5);
    }
}

DirectJKGrad::DirectJKGrad(int deriv, std::shared_ptr<BasisSet> primary) : JKGrad(deriv, primary) { common_init(); }
DirectJKGrad::~DirectJKGrad() {}
void DirectJKGrad::common_init() {
    ints_num_threads_ = 1;
#ifdef _OPENMP
    ints_num_threads_ = Process::environment.get_n_threads();
#endif
}
void DirectJKGrad::print_header() const {
    if (print_) {
        outfile->Printf("  ==> DirectJKGrad: Integral-Direct SCF Gradients <==\n\n");

        outfile->Printf("    Gradient:          %11d\n", deriv_);
        outfile->Printf("    J tasked:          %11s\n", (do_J_ ? "Yes" : "No"));
        outfile->Printf("    K tasked:          %11s\n", (do_K_ ? "Yes" : "No"));
        outfile->Printf("    wK tasked:         %11s\n", (do_wK_ ? "Yes" : "No"));
        if (do_wK_) outfile->Printf("    Omega:             %11.3E\n", omega_);
        outfile->Printf("    Integrals threads: %11d\n", ints_num_threads_);
        outfile->Printf("    Schwarz Cutoff:    %11.0E\n", cutoff_);
        outfile->Printf("\n");
    }
}
void DirectJKGrad::compute_gradient() {
    if (!do_J_ && !do_K_ && !do_wK_) return;

    if (!(Ca_ && Cb_ && Da_ && Db_ && Dt_))
        throw PSIEXCEPTION("Occupation/Density not set");
    
#ifdef USING_BrianQC
    if (brianEnable) {
        brianBool computeCoulomb = (do_J_ ? BRIAN_TRUE : BRIAN_FALSE);
        brianBool computeExchange = ((do_K_ || do_wK_) ? BRIAN_TRUE : BRIAN_FALSE);
        bool betaFlag = (brianRestrictionType != BRIAN_RESTRICTION_TYPE_RHF);
        
        std::shared_ptr<Matrix> Jgrad, Kgrada, Kgradb;
        if (computeCoulomb) {
            Jgrad = std::make_shared<Matrix>("Coulomb Gradient", primary_->molecule()->natom(), 3);
        }
        if (computeExchange) {
            Kgrada = std::make_shared<Matrix>("Exchange Gradient", primary_->molecule()->natom(), 3);
            if (betaFlag) {
                Kgradb = std::make_shared<Matrix>("Exchange Gradient beta", primary_->molecule()->natom(), 3);
            }
        }
        
        brianOPTBuildGradientRepulsionDeriv(&brianCookie,
            &computeCoulomb,
            &computeExchange,
            Da_->get_pointer(),
            (betaFlag ? Db_->get_pointer() : nullptr),
            (computeCoulomb ? Jgrad->get_pointer() : nullptr),
            (computeExchange ? Kgrada->get_pointer() : nullptr),
            ((computeExchange && betaFlag) ? Kgradb->get_pointer() : nullptr)
        );
        
        if (computeExchange) {
            if (betaFlag) {
                Kgrada->add(Kgradb);
            } else {
                Kgrada->scale(2.0);
            }
        }
        
        gradients_.clear();
        
        if (do_J_) {
            gradients_["Coulomb"] = Jgrad;
        }
        
        if (do_K_) {
            gradients_["Exchange"] = Kgrada;
            
            if (do_wK_) {
                gradients_["Exchange,LR"] = std::make_shared<Matrix>("Exchange,LR Gradient", primary_->molecule()->natom(), 3);
            }
        } else if (do_wK_) {
            gradients_["Exchange,LR"] = Kgrada;
        }
        
        return;
    }
#endif

    // => Set up gradients <= //
    int natom = primary_->molecule()->natom();
    gradients_.clear();
    if (do_J_) {
        gradients_["Coulomb"] = std::make_shared<Matrix>("Coulomb Gradient", natom, 3);
    }
    if (do_K_) {
        gradients_["Exchange"] = std::make_shared<Matrix>("Exchange Gradient", natom, 3);
    }
    if (do_wK_) {
        gradients_["Exchange,LR"] = std::make_shared<Matrix>("Exchange,LR Gradient", natom, 3);
    }

    auto factory = std::make_shared<IntegralFactory>(primary_, primary_, primary_, primary_);

    if (do_J_ || do_K_) {
        std::vector<std::shared_ptr<TwoBodyAOInt>> ints;
        for (int thread = 0; thread < ints_num_threads_; thread++) {
            ints.push_back(std::shared_ptr<TwoBodyAOInt>(factory->eri(1)));
        }
        std::map<std::string, std::shared_ptr<Matrix>> vals = compute1(ints);
        if (do_J_) {
            gradients_["Coulomb"]->copy(vals["J"]);
            // gradients_["Coulomb"]->print();
        }
        if (do_K_) {
            gradients_["Exchange"]->copy(vals["K"]);
            // gradients_["Exchange"]->print();
        }
    }
    if (do_wK_) {
        std::vector<std::shared_ptr<TwoBodyAOInt>> ints;
        for (int thread = 0; thread < ints_num_threads_; thread++) {
            ints.push_back(std::shared_ptr<TwoBodyAOInt>(factory->erf_eri(omega_, 1)));
        }
        std::map<std::string, std::shared_ptr<Matrix>> vals = compute1(ints);
        gradients_["Exchange,LR"]->copy(vals["K"]);
        // gradients_["Exchange,LR"]->print();
    }
}
std::map<std::string, std::shared_ptr<Matrix>> DirectJKGrad::compute1(
    std::vector<std::shared_ptr<TwoBodyAOInt>>& ints) {
    int nthreads = ints.size();

    int natom = primary_->molecule()->natom();

    std::vector<std::shared_ptr<Matrix>> Jgrad;
    std::vector<std::shared_ptr<Matrix>> Kgrad;
    for (int thread = 0; thread < nthreads; thread++) {
        Jgrad.push_back(std::make_shared<Matrix>("JGrad", natom, 3));
        Kgrad.push_back(std::make_shared<Matrix>("KGrad", natom, 3));
    }

    double** Dtp = Dt_->pointer();
    double** Dap = Da_->pointer();
    double** Dbp = Db_->pointer();

    // shell pair blocks
    auto blocksPQ = ints[0]->get_blocks12();
    auto blocksRS = ints[0]->get_blocks34();
    bool use_batching = ints[0]->maximum_block_size() > 1;

#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
    // loop over all the blocks of (P>=Q|
    for (size_t blockPQ_idx = 0; blockPQ_idx < blocksPQ.size(); blockPQ_idx++) {
        const auto& blockPQ = blocksPQ[blockPQ_idx];
#ifdef _OPENMP
        const int rank = omp_get_thread_num();
#else
        const int rank = 0;
#endif
        double** Jp = Jgrad[rank]->pointer();
        double** Kp = Kgrad[rank]->pointer();
        // loop over all the blocks of |R>=S)
        size_t start = ints[rank]->first_RS_shell_block(blockPQ_idx);
        for (int blockRS_idx = start; blockRS_idx < blocksRS.size(); ++blockRS_idx) {
            const auto& blockRS = blocksRS[blockRS_idx];

            if (!ints[rank]->shell_block_significant(blockPQ_idx, blockRS_idx)) continue;

            // compute the integrals and continue if none were computed
            ints[rank]->compute_shell_blocks_deriv1(blockPQ_idx, blockRS_idx);
            const auto& buffers = ints[rank]->buffers();

            const double* pAx = buffers[0];
            const double* pAy = buffers[1];
            const double* pAz = buffers[2];
            const double* pBx = buffers[3];
            const double* pBy = buffers[4];
            const double* pBz = buffers[5];
            const double* pCx = buffers[6];
            const double* pCy = buffers[7];
            const double* pCz = buffers[8];
            const double* pDx = buffers[9];
            const double* pDy = buffers[10];
            const double* pDz = buffers[11];

            // Loop over all of the P,Q,R,S shells within the blocks.  We have P>=Q, R>=S and PQ<=RS.
            for (const auto& pairPQ : blockPQ) {
                const auto& P = pairPQ.first;
                const auto& Q = pairPQ.second;
                const auto& Pshell = primary_->shell(P);
                const auto& Qshell = primary_->shell(Q);
                const auto Pam = Pshell.am();
                const auto Qam = Qshell.am();
                const auto& Psize = Pshell.nfunction();
                const auto& Qsize = Qshell.nfunction();
                const auto& Poff = Pshell.function_index();
                const auto& Qoff = Qshell.function_index();
                const auto& Pcenter = Pshell.ncenter();
                const auto& Qcenter = Qshell.ncenter();

                for (const auto& pairRS : blockRS) {
                    const auto& R = pairRS.first;
                    const auto& S = pairRS.second;
                    const auto& Rshell = primary_->shell(R);
                    const auto& Sshell = primary_->shell(S);
                    const auto Ram = Rshell.am();
                    const auto Sam = Sshell.am();
                    const auto& Rsize = Rshell.nfunction();
                    const auto& Ssize = Sshell.nfunction();
                    const auto& Roff = Rshell.function_index();
                    const auto& Soff = Sshell.function_index();
                    const auto& Rcenter = Rshell.ncenter();
                    const auto& Scenter = Sshell.ncenter();

                    double prefactor = 1.0;
                    if (P != Q) prefactor *= 2.0;
                    if (R != S) prefactor *= 2.0;
                    if (P != R || Q != S) prefactor *= 2.0;

                    size_t block_size = (size_t)Psize * Qsize * Rsize * Ssize;

                    // When there are chunks of shellpairs in RS, we need to make sure
                    // we filter out redundant combinations.
                    if (use_batching && Pam == Ram && Qam == Sam && ((P > R) || (P == R && Q > S))) {
                        pAx += block_size;
                        pAy += block_size;
                        pAz += block_size;
                        pBx += block_size;
                        pBy += block_size;
                        pBz += block_size;
                        pCx += block_size;
                        pCy += block_size;
                        pCz += block_size;
                        pDx += block_size;
                        pDy += block_size;
                        pDz += block_size;
                        continue;
                    }
                    double val;
                    double Dpq, Drs;
                    size_t delta;
                    double Ax, Ay, Az;
                    double Bx, By, Bz;
                    double Cx, Cy, Cz;
                    double Dx, Dy, Dz;

                    // => Coulomb Term <= //

                    Ax = 0.0;
                    Ay = 0.0;
                    Az = 0.0;
                    Bx = 0.0;
                    By = 0.0;
                    Bz = 0.0;
                    Cx = 0.0;
                    Cy = 0.0;
                    Cz = 0.0;
                    Dx = 0.0;
                    Dy = 0.0;
                    Dz = 0.0;
                    delta = 0L;
                    for (int p = 0; p < Psize; p++) {
                        for (int q = 0; q < Qsize; q++) {
                            for (int r = 0; r < Rsize; r++) {
                                for (int s = 0; s < Ssize; s++) {
                                    Dpq = Dtp[p + Poff][q + Qoff];
                                    Drs = Dtp[r + Roff][s + Soff];
                                    val = prefactor * Dpq * Drs;
                                    Ax += val * pAx[delta];
                                    Ay += val * pAy[delta];
                                    Az += val * pAz[delta];
                                    Bx += val * pBx[delta];
                                    By += val * pBy[delta];
                                    Bz += val * pBz[delta];
                                    Cx += val * pCx[delta];
                                    Cy += val * pCy[delta];
                                    Cz += val * pCz[delta];
                                    Dx += val * pDx[delta];
                                    Dy += val * pDy[delta];
                                    Dz += val * pDz[delta];
                                    delta++;
                                }
                            }
                        }
                    }

                    Jp[Pcenter][0] += Ax;
                    Jp[Pcenter][1] += Ay;
                    Jp[Pcenter][2] += Az;
                    Jp[Qcenter][0] += Bx;
                    Jp[Qcenter][1] += By;
                    Jp[Qcenter][2] += Bz;
                    Jp[Rcenter][0] += Cx;
                    Jp[Rcenter][1] += Cy;
                    Jp[Rcenter][2] += Cz;
                    Jp[Scenter][0] += Dx;
                    Jp[Scenter][1] += Dy;
                    Jp[Scenter][2] += Dz;

                    // => Exchange Term <= //

                    Ax = 0.0;
                    Ay = 0.0;
                    Az = 0.0;
                    Bx = 0.0;
                    By = 0.0;
                    Bz = 0.0;
                    Cx = 0.0;
                    Cy = 0.0;
                    Cz = 0.0;
                    Dx = 0.0;
                    Dy = 0.0;
                    Dz = 0.0;
                    delta = 0L;
                    for (int p = 0; p < Psize; p++) {
                        for (int q = 0; q < Qsize; q++) {
                            for (int r = 0; r < Rsize; r++) {
                                for (int s = 0; s < Ssize; s++) {
                                    val = 0.0;
                                    Dpq = Dap[p + Poff][r + Roff];
                                    Drs = Dap[q + Qoff][s + Soff];
                                    val += prefactor * Dpq * Drs;
                                    Dpq = Dap[p + Poff][s + Soff];
                                    Drs = Dap[q + Qoff][r + Roff];
                                    val += prefactor * Dpq * Drs;
                                    Dpq = Dbp[p + Poff][r + Roff];
                                    Drs = Dbp[q + Qoff][s + Soff];
                                    val += prefactor * Dpq * Drs;
                                    Dpq = Dbp[p + Poff][s + Soff];
                                    Drs = Dbp[q + Qoff][r + Roff];
                                    val += prefactor * Dpq * Drs;
                                    val *= 0.5;
                                    Ax += val * pAx[delta];
                                    Ay += val * pAy[delta];
                                    Az += val * pAz[delta];
                                    Bx += val * pBx[delta];
                                    By += val * pBy[delta];
                                    Bz += val * pBz[delta];
                                    Cx += val * pCx[delta];
                                    Cy += val * pCy[delta];
                                    Cz += val * pCz[delta];
                                    Dx += val * pDx[delta];
                                    Dy += val * pDy[delta];
                                    Dz += val * pDz[delta];
                                    delta++;
                                }
                            }
                        }
                    }

                    Kp[Pcenter][0] += Ax;
                    Kp[Pcenter][1] += Ay;
                    Kp[Pcenter][2] += Az;
                    Kp[Qcenter][0] += Bx;
                    Kp[Qcenter][1] += By;
                    Kp[Qcenter][2] += Bz;
                    Kp[Rcenter][0] += Cx;
                    Kp[Rcenter][1] += Cy;
                    Kp[Rcenter][2] += Cz;
                    Kp[Scenter][0] += Dx;
                    Kp[Scenter][1] += Dy;
                    Kp[Scenter][2] += Dz;

                    pAx += block_size;
                    pAy += block_size;
                    pAz += block_size;
                    pBx += block_size;
                    pBy += block_size;
                    pBz += block_size;
                    pCx += block_size;
                    pCy += block_size;
                    pCz += block_size;
                    pDx += block_size;
                    pDy += block_size;
                    pDz += block_size;
                }  // pairRS
            }      // pairPQ
        }          // blockRS
    }              // blockPQ

    for (int thread = 1; thread < nthreads; thread++) {
        Jgrad[0]->add(Jgrad[thread]);
        Kgrad[0]->add(Kgrad[thread]);
    }

    Jgrad[0]->scale(0.5);
    Kgrad[0]->scale(0.5);

    std::map<std::string, std::shared_ptr<Matrix>> val;
    val["J"] = Jgrad[0];
    val["K"] = Kgrad[0];
    return val;
}
void DirectJKGrad::compute_hessian() {
    if (!do_J_ && !do_K_ && !do_wK_) return;

    if (!(Ca_ && Cb_ && Da_ && Db_ && Dt_)) throw PSIEXCEPTION("Occupation/Density not set");

    // => Set up hessians <= //
    int natom = primary_->molecule()->natom();
    hessians_.clear();
    if (do_J_) {
        hessians_["Coulomb"] = std::make_shared<Matrix>("Coulomb Hessian", 3 * natom, 3 * natom);
    }
    if (do_K_) {
        hessians_["Exchange"] = std::make_shared<Matrix>("Exchange Hessian", 3 * natom, 3 * natom);
    }
    if (do_wK_) {
        hessians_["Exchange,LR"] = std::make_shared<Matrix>("Exchange,LR Hessian", 3 * natom, 3 * natom);
    }

    auto factory = std::make_shared<IntegralFactory>(primary_, primary_, primary_, primary_);

    if (do_J_ || do_K_) {
        std::vector<std::shared_ptr<TwoBodyAOInt>> ints;
        for (int thread = 0; thread < ints_num_threads_; thread++) {
            ints.push_back(std::shared_ptr<TwoBodyAOInt>(factory->eri(2)));
        }
        std::map<std::string, std::shared_ptr<Matrix>> vals = compute2(ints);
        if (do_J_) {
            hessians_["Coulomb"]->copy(vals["J"]);
        }
        if (do_K_) {
            hessians_["Exchange"]->copy(vals["K"]);
        }
    }
    if (do_wK_) {
        std::vector<std::shared_ptr<TwoBodyAOInt>> ints;
        for (int thread = 0; thread < ints_num_threads_; thread++) {
            ints.push_back(std::shared_ptr<TwoBodyAOInt>(factory->erf_eri(omega_, 2)));
        }
        std::map<std::string, std::shared_ptr<Matrix>> vals = compute2(ints);
        hessians_["Exchange,LR"]->copy(vals["K"]);
    }
}
std::map<std::string, std::shared_ptr<Matrix>> DirectJKGrad::compute2(
    std::vector<std::shared_ptr<TwoBodyAOInt>>& ints) {
    int nthreads = ints.size();

    int natom = primary_->molecule()->natom();

    std::vector<std::shared_ptr<Matrix>> Jhess;
    std::vector<std::shared_ptr<Matrix>> Khess;
    for (int thread = 0; thread < nthreads; thread++) {
        Jhess.push_back(std::make_shared<Matrix>("JHess", 3 * natom, 3 * natom));
        Khess.push_back(std::make_shared<Matrix>("KHess", 3 * natom, 3 * natom));
    }

    double** Dtp = Dt_->pointer();
    double** Dap = Da_->pointer();
    double** Dbp = Db_->pointer();

    // shell pair blocks
    auto blocksPQ = ints[0]->get_blocks12();
    auto blocksRS = ints[0]->get_blocks34();
    bool use_batching = blocksPQ != blocksRS;

#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
    // loop over all the blocks of (P>=Q|
    for (size_t blockPQ_idx = 0; blockPQ_idx < blocksPQ.size(); blockPQ_idx++) {
        const auto& blockPQ = blocksPQ[blockPQ_idx];
#ifdef _OPENMP
        const int rank = omp_get_thread_num();
#else
        const int rank = 0;
#endif
        double** Jp = Jhess[rank]->pointer();
        double** Kp = Khess[rank]->pointer();
        const auto& buffers = ints[rank]->buffers();
        // loop over all the blocks of |R>=S)
        int loop_start = use_batching ? 0 : blockPQ_idx;
        for (int blockRS_idx = loop_start; blockRS_idx < blocksRS.size(); ++blockRS_idx) {
            const auto& blockRS = blocksRS[blockRS_idx];

            // This is where we want to screen with density and schwarz-like screening

            // compute the integrals and continue if none were computed
            ints[rank]->compute_shell_blocks_deriv2(blockPQ_idx, blockRS_idx);

            std::array<const double*, 78> bufptrs;
            for (int buf = 0; buf < 78; ++buf) bufptrs[buf] = buffers[buf];

            // Loop over all of the P,Q,R,S shells within the blocks.  We have P>=Q, R>=S and PQ<=RS.
            for (const auto& pairPQ : blockPQ) {
                const auto& P = pairPQ.first;
                const auto& Q = pairPQ.second;
                const auto& Pshell = primary_->shell(P);
                const auto& Qshell = primary_->shell(Q);
                const auto& Psize = Pshell.nfunction();
                const auto& Qsize = Qshell.nfunction();
                const auto& Poff = Pshell.function_index();
                const auto& Qoff = Qshell.function_index();
                const auto& Pcenter = Pshell.ncenter();
                const auto& Qcenter = Qshell.ncenter();

                for (const auto& pairRS : blockRS) {
                    const auto& R = pairRS.first;
                    const auto& S = pairRS.second;
                    const auto& Rshell = primary_->shell(R);
                    const auto& Sshell = primary_->shell(S);
                    const auto& Rsize = Rshell.nfunction();
                    const auto& Ssize = Sshell.nfunction();
                    const auto& Roff = Rshell.function_index();
                    const auto& Soff = Sshell.function_index();
                    const auto& Rcenter = Rshell.ncenter();
                    const auto& Scenter = Sshell.ncenter();

                    size_t block_size = (size_t)Psize * Qsize * Rsize * Ssize;

                    // When there are chunks of shellpairs in RS, we need to make sure
                    // we filter out redundant combinations.  This should probably be done
                    // by having a block of RS generated for each PQ at list build time.
                    if (use_batching && ((P > R) || (P == R && Q > S))) {
                        for (int buf = 0; buf < 78; ++buf) bufptrs[buf] += block_size;
                        continue;
                    }
                    double PQscale = Pcenter == Qcenter ? 2.0 : 1.0;
                    double PRscale = Pcenter == Rcenter ? 2.0 : 1.0;
                    double PSscale = Pcenter == Scenter ? 2.0 : 1.0;
                    double QRscale = Qcenter == Rcenter ? 2.0 : 1.0;
                    double QSscale = Qcenter == Scenter ? 2.0 : 1.0;
                    double RSscale = Rcenter == Scenter ? 2.0 : 1.0;

                    int Px = 3 * Pcenter + 0;
                    int Py = 3 * Pcenter + 1;
                    int Pz = 3 * Pcenter + 2;

                    int Qx = 3 * Qcenter + 0;
                    int Qy = 3 * Qcenter + 1;
                    int Qz = 3 * Qcenter + 2;

                    int Rx = 3 * Rcenter + 0;
                    int Ry = 3 * Rcenter + 1;
                    int Rz = 3 * Rcenter + 2;

                    int Sx = 3 * Scenter + 0;
                    int Sy = 3 * Scenter + 1;
                    int Sz = 3 * Scenter + 2;

                    double prefactor = 0.5;
                    if (P != Q) prefactor *= 2.0;
                    if (R != S) prefactor *= 2.0;
                    if (P != R || Q != S) prefactor *= 2.0;

                    double val;
                    std::array<double, 78> contributions;
                    double Dpq, Drs;
                    size_t delta;

                    // => Coulomb Term <= //
                    delta = 0L;
                    contributions.fill(0.0);
                    for (int p = 0; p < Psize; p++) {
                        for (int q = 0; q < Qsize; q++) {
                            for (int r = 0; r < Rsize; r++) {
                                for (int s = 0; s < Ssize; s++) {
                                    Dpq = Dtp[p + Poff][q + Qoff];
                                    Drs = Dtp[r + Roff][s + Soff];
                                    val = prefactor * Dpq * Drs;
                                    for (int buf = 0; buf < 78; ++buf) {
                                        contributions[buf] += val * bufptrs[buf][delta];
                                    }
                                    delta++;
                                }
                            }
                        }
                    }

                    Jp[Px][Px] += contributions[0];
                    Jp[Px][Py] += contributions[1];
                    Jp[Px][Pz] += contributions[2];
                    Jp[Px][Qx] += contributions[3] * PQscale;
                    Jp[Px][Qy] += contributions[4];
                    Jp[Px][Qz] += contributions[5];
                    Jp[Px][Rx] += contributions[6] * PRscale;
                    Jp[Px][Ry] += contributions[7];
                    Jp[Px][Rz] += contributions[8];
                    Jp[Px][Sx] += contributions[9] * PSscale;
                    Jp[Px][Sy] += contributions[10];
                    Jp[Px][Sz] += contributions[11];
                    Jp[Py][Py] += contributions[12];
                    Jp[Py][Pz] += contributions[13];
                    Jp[Py][Qx] += contributions[14];
                    Jp[Py][Qy] += contributions[15] * PQscale;
                    Jp[Py][Qz] += contributions[16];
                    Jp[Py][Rx] += contributions[17];
                    Jp[Py][Ry] += contributions[18] * PRscale;
                    Jp[Py][Rz] += contributions[19];
                    Jp[Py][Sx] += contributions[20];
                    Jp[Py][Sy] += contributions[21] * PSscale;
                    Jp[Py][Sz] += contributions[22];
                    Jp[Pz][Pz] += contributions[23];
                    Jp[Pz][Qx] += contributions[24];
                    Jp[Pz][Qy] += contributions[25];
                    Jp[Pz][Qz] += contributions[26] * PQscale;
                    Jp[Pz][Rx] += contributions[27];
                    Jp[Pz][Ry] += contributions[28];
                    Jp[Pz][Rz] += contributions[29] * PRscale;
                    Jp[Pz][Sx] += contributions[30];
                    Jp[Pz][Sy] += contributions[31];
                    Jp[Pz][Sz] += contributions[32] * PSscale;
                    Jp[Qx][Qx] += contributions[33];
                    Jp[Qx][Qy] += contributions[34];
                    Jp[Qx][Qz] += contributions[35];
                    Jp[Qx][Rx] += contributions[36] * QRscale;
                    Jp[Qx][Ry] += contributions[37];
                    Jp[Qx][Rz] += contributions[38];
                    Jp[Qx][Sx] += contributions[39] * QSscale;
                    Jp[Qx][Sy] += contributions[40];
                    Jp[Qx][Sz] += contributions[41];
                    Jp[Qy][Qy] += contributions[42];
                    Jp[Qy][Qz] += contributions[43];
                    Jp[Qy][Rx] += contributions[44];
                    Jp[Qy][Ry] += contributions[45] * QRscale;
                    Jp[Qy][Rz] += contributions[46];
                    Jp[Qy][Sx] += contributions[47];
                    Jp[Qy][Sy] += contributions[48] * QSscale;
                    Jp[Qy][Sz] += contributions[49];
                    Jp[Qz][Qz] += contributions[50];
                    Jp[Qz][Rx] += contributions[51];
                    Jp[Qz][Ry] += contributions[52];
                    Jp[Qz][Rz] += contributions[53] * QRscale;
                    Jp[Qz][Sx] += contributions[54];
                    Jp[Qz][Sy] += contributions[55];
                    Jp[Qz][Sz] += contributions[56] * QSscale;
                    Jp[Rx][Rx] += contributions[57];
                    Jp[Rx][Ry] += contributions[58];
                    Jp[Rx][Rz] += contributions[59];
                    Jp[Rx][Sx] += contributions[60] * RSscale;
                    Jp[Rx][Sy] += contributions[61];
                    Jp[Rx][Sz] += contributions[62];
                    Jp[Ry][Ry] += contributions[63];
                    Jp[Ry][Rz] += contributions[64];
                    Jp[Ry][Sx] += contributions[65];
                    Jp[Ry][Sy] += contributions[66] * RSscale;
                    Jp[Ry][Sz] += contributions[67];
                    Jp[Rz][Rz] += contributions[68];
                    Jp[Rz][Sx] += contributions[69];
                    Jp[Rz][Sy] += contributions[70];
                    Jp[Rz][Sz] += contributions[71] * RSscale;
                    Jp[Sx][Sx] += contributions[72];
                    Jp[Sx][Sy] += contributions[73];
                    Jp[Sx][Sz] += contributions[74];
                    Jp[Sy][Sy] += contributions[75];
                    Jp[Sy][Sz] += contributions[76];
                    Jp[Sz][Sz] += contributions[77];

                    // => Exchange Term <= //
                    delta = 0L;
                    contributions.fill(0);
                    for (int p = 0; p < Psize; p++) {
                        for (int q = 0; q < Qsize; q++) {
                            for (int r = 0; r < Rsize; r++) {
                                for (int s = 0; s < Ssize; s++) {
                                    val = 0.0;
                                    Dpq = Dap[p + Poff][r + Roff];
                                    Drs = Dap[q + Qoff][s + Soff];
                                    val += prefactor * Dpq * Drs;
                                    Dpq = Dap[p + Poff][s + Soff];
                                    Drs = Dap[q + Qoff][r + Roff];
                                    val += prefactor * Dpq * Drs;
                                    Dpq = Dbp[p + Poff][r + Roff];
                                    Drs = Dbp[q + Qoff][s + Soff];
                                    val += prefactor * Dpq * Drs;
                                    Dpq = Dbp[p + Poff][s + Soff];
                                    Drs = Dbp[q + Qoff][r + Roff];
                                    val += prefactor * Dpq * Drs;
                                    val *= 0.5;
                                    for (int buf = 0; buf < 78; ++buf) {
                                        contributions[buf] += val * bufptrs[buf][delta];
                                    }
                                    delta++;
                                }
                            }
                        }
                    }

                    Kp[Px][Px] += contributions[0];
                    Kp[Px][Py] += contributions[1];
                    Kp[Px][Pz] += contributions[2];
                    Kp[Px][Qx] += contributions[3] * PQscale;
                    Kp[Px][Qy] += contributions[4];
                    Kp[Px][Qz] += contributions[5];
                    Kp[Px][Rx] += contributions[6] * PRscale;
                    Kp[Px][Ry] += contributions[7];
                    Kp[Px][Rz] += contributions[8];
                    Kp[Px][Sx] += contributions[9] * PSscale;
                    Kp[Px][Sy] += contributions[10];
                    Kp[Px][Sz] += contributions[11];
                    Kp[Py][Py] += contributions[12];
                    Kp[Py][Pz] += contributions[13];
                    Kp[Py][Qx] += contributions[14];
                    Kp[Py][Qy] += contributions[15] * PQscale;
                    Kp[Py][Qz] += contributions[16];
                    Kp[Py][Rx] += contributions[17];
                    Kp[Py][Ry] += contributions[18] * PRscale;
                    Kp[Py][Rz] += contributions[19];
                    Kp[Py][Sx] += contributions[20];
                    Kp[Py][Sy] += contributions[21] * PSscale;
                    Kp[Py][Sz] += contributions[22];
                    Kp[Pz][Pz] += contributions[23];
                    Kp[Pz][Qx] += contributions[24];
                    Kp[Pz][Qy] += contributions[25];
                    Kp[Pz][Qz] += contributions[26] * PQscale;
                    Kp[Pz][Rx] += contributions[27];
                    Kp[Pz][Ry] += contributions[28];
                    Kp[Pz][Rz] += contributions[29] * PRscale;
                    Kp[Pz][Sx] += contributions[30];
                    Kp[Pz][Sy] += contributions[31];
                    Kp[Pz][Sz] += contributions[32] * PSscale;
                    Kp[Qx][Qx] += contributions[33];
                    Kp[Qx][Qy] += contributions[34];
                    Kp[Qx][Qz] += contributions[35];
                    Kp[Qx][Rx] += contributions[36] * QRscale;
                    Kp[Qx][Ry] += contributions[37];
                    Kp[Qx][Rz] += contributions[38];
                    Kp[Qx][Sx] += contributions[39] * QSscale;
                    Kp[Qx][Sy] += contributions[40];
                    Kp[Qx][Sz] += contributions[41];
                    Kp[Qy][Qy] += contributions[42];
                    Kp[Qy][Qz] += contributions[43];
                    Kp[Qy][Rx] += contributions[44];
                    Kp[Qy][Ry] += contributions[45] * QRscale;
                    Kp[Qy][Rz] += contributions[46];
                    Kp[Qy][Sx] += contributions[47];
                    Kp[Qy][Sy] += contributions[48] * QSscale;
                    Kp[Qy][Sz] += contributions[49];
                    Kp[Qz][Qz] += contributions[50];
                    Kp[Qz][Rx] += contributions[51];
                    Kp[Qz][Ry] += contributions[52];
                    Kp[Qz][Rz] += contributions[53] * QRscale;
                    Kp[Qz][Sx] += contributions[54];
                    Kp[Qz][Sy] += contributions[55];
                    Kp[Qz][Sz] += contributions[56] * QSscale;
                    Kp[Rx][Rx] += contributions[57];
                    Kp[Rx][Ry] += contributions[58];
                    Kp[Rx][Rz] += contributions[59];
                    Kp[Rx][Sx] += contributions[60] * RSscale;
                    Kp[Rx][Sy] += contributions[61];
                    Kp[Rx][Sz] += contributions[62];
                    Kp[Ry][Ry] += contributions[63];
                    Kp[Ry][Rz] += contributions[64];
                    Kp[Ry][Sx] += contributions[65];
                    Kp[Ry][Sy] += contributions[66] * RSscale;
                    Kp[Ry][Sz] += contributions[67];
                    Kp[Rz][Rz] += contributions[68];
                    Kp[Rz][Sx] += contributions[69];
                    Kp[Rz][Sy] += contributions[70];
                    Kp[Rz][Sz] += contributions[71] * RSscale;
                    Kp[Sx][Sx] += contributions[72];
                    Kp[Sx][Sy] += contributions[73];
                    Kp[Sx][Sz] += contributions[74];
                    Kp[Sy][Sy] += contributions[75];
                    Kp[Sy][Sz] += contributions[76];
                    Kp[Sz][Sz] += contributions[77];

                    for (auto& buf : bufptrs) buf += block_size;
                }  // pairRS
            }      // pairPQ
        }          // blockRS
    }              // blockPQ

    for (int thread = 1; thread < nthreads; thread++) {
        Jhess[0]->add(Jhess[thread]);
        Khess[0]->add(Khess[thread]);
    }
    int dim = Jhess[0]->rowdim();
    double** Jp = Jhess[0]->pointer();
    double** Kp = Khess[0]->pointer();
    for (int row = 0; row < dim; ++row) {
        for (int col = 0; col < row; ++col) {
            Jp[row][col] = Jp[col][row] = (Jp[row][col] + Jp[col][row]);
            Kp[row][col] = Kp[col][row] = (Kp[row][col] + Kp[col][row]);
        }
    }
    Jhess[0]->print();
    Khess[0]->print();

    std::map<std::string, std::shared_ptr<Matrix>> val;
    val["J"] = Jhess[0];
    val["K"] = Khess[0];
    return val;
}

}  // namespace scfgrad
}  // namespace psi
