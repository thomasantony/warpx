/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */

#ifndef WARPX_DIAGNOSTICS_REDUCEDDIAGS_ANTENNAFORCE_H_
#define WARPX_DIAGNOSTICS_REDUCEDDIAGS_ANTENNAFORCE_H_

#include "ReducedDiags.H"

#include <string>

/**
 * \brief Integrates the electromagnetic force and torque on an imposed grid current.
 *
 * The diagnostic uses current_fp_external and Bfield_fp. It is intended for
 * 3D Cartesian Yee FDTD runs with a single AMR level. It spatially interpolates
 * the solver-staggered fields to cell centers before integrating J_ext x B.
 * Run an otherwise matched vacuum case to separate the source self-field
 * contribution from the plasma response.
 */
class AntennaForce : public ReducedDiags
{
public:
    explicit AntennaForce(const std::string& rd_name);

    void ComputeDiags(int step) final;
    void WriteToFile(int step) const final;
};

#endif
