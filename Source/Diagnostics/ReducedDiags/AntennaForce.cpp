/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */

#include "AntennaForce.H"

#include "Fields.H"
#include "Utils/TextMsg.H"
#include "WarpX.H"

#include <ablastr/coarsen/sample.H>
#include <ablastr/fields/MultiFabRegister.H>

#include <AMReX_Array4.H>
#include <AMReX_Config.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuControl.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_REAL.H>
#include <AMReX_Reduce.H>
#include <AMReX_Tuple.H>

#include <fstream>
#include <iomanip>
#include <string>

using namespace amrex;
using warpx::fields::FieldType;

AntennaForce::AntennaForce (const std::string& rd_name)
    : ReducedDiags{rd_name}
{
#if !defined(WARPX_DIM_3D)
    WARPX_ABORT_WITH_MESSAGE(
        "AntennaForce is currently implemented only for 3D Cartesian geometry");
#endif
    m_data.resize(6, 0.0_rt);

    if (ParallelDescriptor::IOProcessor() && m_write_header)
    {
        std::ofstream ofs{m_path + m_rd_name + "." + m_extension, std::ofstream::out};
        ofs << "#[0]step()" << m_sep << "[1]time(s)"
            << m_sep << "[2]force_x(N)" << m_sep << "[3]force_y(N)"
            << m_sep << "[4]force_z(N)" << m_sep << "[5]torque_x(N*m)"
            << m_sep << "[6]torque_y(N*m)" << m_sep << "[7]torque_z(N*m)\n";
    }
}

void AntennaForce::ComputeDiags (int step)
{
    if (!m_intervals.contains(step + 1)) { return; }

#if defined(WARPX_DIM_3D)
    auto const& warpx = WarpX::GetInstance();
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        warpx.finestLevel() == 0,
        "AntennaForce currently requires one AMR level to avoid double-counting "
        "covered coarse cells");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        WarpX::electromagnetic_solver_id == ElectromagneticSolverAlgo::Yee &&
            WarpX::grid_type == ablastr::utils::enums::GridType::Staggered,
        "AntennaForce currently requires the staggered Yee FDTD solver");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        warpx.m_fields.has_vector(FieldType::current_fp_external, 0),
        "AntennaForce requires an external grid current source");

    using ablastr::fields::Direction;
    MultiFab const& Jx = *warpx.m_fields.get(FieldType::current_fp_external, Direction{0}, 0);
    MultiFab const& Jy = *warpx.m_fields.get(FieldType::current_fp_external, Direction{1}, 0);
    MultiFab const& Jz = *warpx.m_fields.get(FieldType::current_fp_external, Direction{2}, 0);
    MultiFab const& Bx = *warpx.m_fields.get(FieldType::Bfield_fp, Direction{0}, 0);
    MultiFab const& By = *warpx.m_fields.get(FieldType::Bfield_fp, Direction{1}, 0);
    MultiFab const& Bz = *warpx.m_fields.get(FieldType::Bfield_fp, Direction{2}, 0);

    GpuArray<int, 3> const cc{0, 0, 0};
    GpuArray<int, 3> const cr{1, 1, 1};
    GpuArray<int, 3> Jx_stag{0, 0, 0};
    GpuArray<int, 3> Jy_stag{0, 0, 0};
    GpuArray<int, 3> Jz_stag{0, 0, 0};
    GpuArray<int, 3> Bx_stag{0, 0, 0};
    GpuArray<int, 3> By_stag{0, 0, 0};
    GpuArray<int, 3> Bz_stag{0, 0, 0};
    for (int idim = 0; idim < 3; ++idim)
    {
        Jx_stag[idim] = Jx.ixType()[idim];
        Jy_stag[idim] = Jy.ixType()[idim];
        Jz_stag[idim] = Jz.ixType()[idim];
        Bx_stag[idim] = Bx.ixType()[idim];
        By_stag[idim] = By.ixType()[idim];
        Bz_stag[idim] = Bz.ixType()[idim];
    }

    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum,
              ReduceOpSum, ReduceOpSum, ReduceOpSum> reduce_ops;
    ReduceData<Real, Real, Real, Real, Real, Real> reduce_data(reduce_ops);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(Jx, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box const box = enclosedCells(mfi.nodaltilebox());
        Array4<const Real> const jx = Jx[mfi].array();
        Array4<const Real> const jy = Jy[mfi].array();
        Array4<const Real> const jz = Jz[mfi].array();
        Array4<const Real> const bx = Bx[mfi].array();
        Array4<const Real> const by = By[mfi].array();
        Array4<const Real> const bz = Bz[mfi].array();
        auto const cell_size = WarpX::CellSize(0);
        GpuArray<Real, 3> const dx{cell_size[0], cell_size[1], cell_size[2]};
        GpuArray<Real, 3> const prob_lo = warpx.Geom(0).ProbLoArray();

        reduce_ops.eval(box, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
                -> GpuTuple<Real, Real, Real, Real, Real, Real>
            {
                Real const jx_cc = ablastr::coarsen::sample::Interp(
                    jx, Jx_stag, cc, cr, i, j, k, 0);
                Real const jy_cc = ablastr::coarsen::sample::Interp(
                    jy, Jy_stag, cc, cr, i, j, k, 0);
                Real const jz_cc = ablastr::coarsen::sample::Interp(
                    jz, Jz_stag, cc, cr, i, j, k, 0);
                Real const bx_cc = ablastr::coarsen::sample::Interp(
                    bx, Bx_stag, cc, cr, i, j, k, 0);
                Real const by_cc = ablastr::coarsen::sample::Interp(
                    by, By_stag, cc, cr, i, j, k, 0);
                Real const bz_cc = ablastr::coarsen::sample::Interp(
                    bz, Bz_stag, cc, cr, i, j, k, 0);

                Real const fx = jy_cc * bz_cc - jz_cc * by_cc;
                Real const fy = jz_cc * bx_cc - jx_cc * bz_cc;
                Real const fz = jx_cc * by_cc - jy_cc * bx_cc;
                Real const x = prob_lo[0] + (static_cast<Real>(i) + 0.5_rt) * dx[0];
                Real const y = prob_lo[1] + (static_cast<Real>(j) + 0.5_rt) * dx[1];
                Real const z = prob_lo[2] + (static_cast<Real>(k) + 0.5_rt) * dx[2];
                return {fx, fy, fz, y * fz - z * fy, z * fx - x * fz, x * fy - y * fx};
            });
    }

    auto const r = reduce_data.value();
    Real Fx = get<0>(r);
    Real Fy = get<1>(r);
    Real Fz = get<2>(r);
    Real Tx = get<3>(r);
    Real Ty = get<4>(r);
    Real Tz = get<5>(r);
    ParallelDescriptor::ReduceRealSum({Fx, Fy, Fz, Tx, Ty, Tz});
    Real const dV = WarpX::CellSize(0)[0] * WarpX::CellSize(0)[1] * WarpX::CellSize(0)[2];
    m_data[0] = Fx * dV;
    m_data[1] = Fy * dV;
    m_data[2] = Fz * dV;
    m_data[3] = Tx * dV;
    m_data[4] = Ty * dV;
    m_data[5] = Tz * dV;
#endif
}

void AntennaForce::WriteToFile (int step) const
{
    // The initial reduced-diagnostic call occurs before the first field step and
    // has no time-centered source force to report.
    if (step < 0) { return; }

    auto const& warpx = WarpX::GetInstance();
    std::ofstream ofs{m_path + m_rd_name + "." + m_extension,
                      std::ofstream::out | std::ofstream::app};
    ofs << step + 1 << m_sep << std::fixed << std::setprecision(m_precision)
        << std::scientific << (warpx.gett_new(0) - 0.5_rt * warpx.getdt(0));
    for (auto const& item : m_data) { ofs << m_sep << item; }
    ofs << "\n";
}
