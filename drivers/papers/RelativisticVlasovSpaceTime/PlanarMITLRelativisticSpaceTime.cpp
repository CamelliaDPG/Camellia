//
// © 2016-2018 UChicago Argonne.  For licensing details, see LICENSE-Camellia in the licenses directory.
//

#include "Camellia.h"

#include "AbsFunction.h"
#include "BasisSumFunction.h"
#include "CamelliaDataHelpers.h"
#include "CamelliaMemoryTools.h"
#include "Camellia_FieldContainerConversion.hpp"
#include "ConfigurationSpaceFormulation.h"
#include "ConfigurationSpaceFormulationMaxwell1D2V.h"
#include "CubatureFactory.h"
#include "ConfigurationSpaceFormulationPoisson.h"
#include "BoxGDA.h"
#include "BoxMeshTopology.h"
#include <Teuchos_TimeMonitor.hpp>
#include "DoerflerRefinementStrategy.h"
#include "EnergyErrorFunction.h"
#include "ErrorIndicator.h"
#include "ERKTableau.h"
#include "ExpFunction.h"
#include "GDAMinimumRule.h"
#include "GlobalDofAssignment.h"
#include "HDF5Exporter.h"
#include "MonomialFunctions.h"
#include "ParameterFunction.h"
#include "PhaseSpaceVisualization.h"
#include "PhysicalSolutionExtrusion.hpp"
#include "Projector.h"
#include "RefinementStrategy.h"
#include "RelativisticVlasovSpaceTimeFormulation.h"
#include "RHS.h"
#include "Solution.h"
#include "TensorMaxwell1D2VMomentReductionPipeline.h"
#include "TensorMaxwellRHSMomentData.h"
#include "TensorMesh.h"
#include "TensorOperatorFactory.h"
#include "BoxCellDPGOperator.h"
#include "GMGSolver.h"
#include "MatrixFreeDPGMultigrid.h"
#include "MatrixFreeDPGOperator.h"

#include <algorithm>
#include <random>
#include "SeparableTensorIP.h"
#include "TensorVar.h"
#include "TensorVarDiscretization.h"
#include "TensorVlasovMomentSampling1D2V.h"
#include "TrigFunctions.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <thread>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>

using namespace Camellia;

namespace
{
  bool gEnforcePositivity = false;
  double gProximalGalerkinAlpha0 = 1.0;
  double gProximalGalerkinAlphaMultiplier = 1.0;

  using TimingClock = std::chrono::steady_clock;
  using TimingTimePoint = TimingClock::time_point;
  using TimingFields = std::vector<std::pair<std::string,std::string>>;

  std::string timingString(double value)
  {
    std::ostringstream os;
    os << std::setprecision(6) << std::scientific << value;
    return os.str();
  }

  class TimingLog
  {
    bool _enabled;
    int _rank;
    std::ofstream _file;
  public:
    TimingLog(bool enabled, int rank, const std::string &timingFilePath)
    : _enabled(enabled), _rank(rank)
    {
      if (_enabled && (_rank == 0) && (timingFilePath != ""))
      {
        _file.open(timingFilePath.c_str(), std::ios::out | std::ios::app);
        if (!_file.is_open())
        {
          std::cout << "WARNING: unable to open timing file '" << timingFilePath << "'; timings will only be written to stdout.\n";
        }
      }
    }

    bool enabled() const { return _enabled; }
    TimingTimePoint now() const { return TimingClock::now(); }

    double elapsedSince(const TimingTimePoint &start) const
    {
      return std::chrono::duration<double>(TimingClock::now() - start).count();
    }

    void logDuration(const std::string &event, double seconds, const TimingFields &fields = TimingFields())
    {
      if (!_enabled || (_rank != 0)) return;

      std::ostringstream line;
      line << "TIMING event=" << event;
      line << " seconds=" << timingString(seconds);
      for (const auto &field : fields)
      {
        line << " " << field.first << "=" << field.second;
      }
      line << "\n";

      std::cout << line.str();
      if (_file.is_open())
      {
        _file << line.str();
        _file.flush();
      }
    }
  };

  TimingFields timingMeshStats(const Teuchos::RCP<VlasovSpaceTimeFormulation> &form)
  {
    TimingFields fields;
    if (form != Teuchos::null)
    {
      auto vlasovMesh = form->vlasovMesh();
      auto configMesh = form->configurationSpaceMesh();
      if (vlasovMesh != Teuchos::null)
      {
        fields.push_back({"vlasov_dofs", std::to_string(vlasovMesh->numGlobalDofs())});
        fields.push_back({"vlasov_elements", std::to_string(vlasovMesh->numActiveElements())});
      }
      if (configMesh != Teuchos::null)
      {
        fields.push_back({"config_dofs", std::to_string(configMesh->numGlobalDofs())});
        fields.push_back({"config_elements", std::to_string(configMesh->numActiveElements())});
      }
    }
    return fields;
  }

  //! Writes the electron density n_e = int f du (and Jx and E_x) on a dense, uniform (pointsPerDim x pointsPerDim) grid of
  //! points on each configuration (x,t) cell, as CSV gathered to rank 0.  The density is the exact velocity moment of the
  //! polynomial f at each point (not an interpolant), so plotting it at fine resolution shows the actual discrete solution.
  //! Collective.  Columns: cell, x, t, n_e, Jx, E_x, Jz; rows are ordered cell, then t-major, x-minor reference point.  The
  //! header records pointsPerDim and the polynomial degree of f.
  void writeDensityDiagnostic(const std::string &path, Teuchos::RCP<VlasovSpaceTimeFormulation> form,
                              int speciesOrdinal, int pointsPerDim, int velocityQuadratureDegree, double lightSpeed, double q)
  {
    MeshPtr configurationMesh = form->configurationSpaceMesh();
    const auto &cellIDSet = configurationMesh->cellIDsInPartition();
    std::vector<GlobalIndexType> cellIDs(cellIDSet.begin(), cellIDSet.end());

    const int pointCount = pointsPerDim * pointsPerDim;
    FieldContainer<double> refPoints(pointCount, 2);
    for (int i=0; i<pointsPerDim; i++) // t
    {
      for (int j=0; j<pointsPerDim; j++) // x
      {
        refPoints(i * pointsPerDim + j, 0) = -1.0 + 2.0 * j / (pointsPerDim - 1);
        refPoints(i * pointsPerDim + j, 1) = -1.0 + 2.0 * i / (pointsPerDim - 1);
      }
    }
    auto moments = computeVlasovMomentsByPhaseSpaceCell1D2V(cellIDs, configurationMesh, form->vlasovSolution(), form->f(speciesOrdinal),
                                                            velocityQuadratureDegree, true, lightSpeed, refPoints);

    // Polynomial degree of f (max over cells and directions): on each configuration cell, n_e is a polynomial of at most this
    // degree in each of x and t (configuration cells are everywhere at least as fine as the phase-space cells over them), so
    // plot_density.py can recover it exactly from the samples when pointsPerDim > degree.
    MeshPtr phaseSpaceMesh = form->vlasovMesh();
    const int fID = form->f(speciesOrdinal)->ID();
    int fDegree = 0;
    for (GlobalIndexType phaseSpaceCellID : phaseSpaceMesh->cellIDsInPartition())
    {
      fDegree = std::max(fDegree, phaseSpaceMesh->getElementType(phaseSpaceCellID)->trialOrderPtr->getBasis(fID)->getDegree());
    }
    fDegree = MPIWrapper::max(phaseSpaceMesh->Comm(), fDegree);

    FunctionPtr E = Function::solution(form->configurationSpaceFormulation()->E_fieldVar(0), form->configurationSpaceSolution());
    const int columnCount = 7;
    std::vector<double> myRows;
    myRows.reserve(cellIDs.size() * pointCount * columnCount);
    for (int cellOrdinal=0; cellOrdinal<static_cast<int>(cellIDs.size()); cellOrdinal++)
    {
      BasisCachePtr basisCache = BasisCache::basisCacheForCell(configurationMesh, cellIDs[cellOrdinal]);
      basisCache->setRefCellPointsFC(refPoints);
      const auto &physicalPoints = basisCache->getPhysicalCubaturePointsFC();
      FieldContainer<double> EValues(1, pointCount);
      E->values(EValues, basisCache);
      for (int p=0; p<pointCount; p++)
      {
        const int entry = cellOrdinal * pointCount + p;
        myRows.insert(myRows.end(), {double(cellIDs[cellOrdinal]), physicalPoints(0,p,0), physicalPoints(0,p,1),
                                     moments.moments._density[entry], q * moments.moments._xProperVelocityMoment[entry], EValues(0,p),
                                     q * moments.moments._zProperVelocityMoment[entry]});
      }
    }
    std::vector<double> allRows;
    std::vector<int> offsets;
    MPIWrapper::allGatherVariable(configurationMesh->Comm(), allRows, myRows, offsets);

    if (configurationMesh->Comm()->getRank() != 0) return;
    std::ofstream out(path);
    TEUCHOS_TEST_FOR_EXCEPTION(!out, std::runtime_error, "could not open density diagnostic file " + path);
    out << "# pointsPerDim=" << pointsPerDim << " degree=" << fDegree << "\n";
    out << "cell,x,t,n_e,Jx,E_x,Jz\n";
    out << std::setprecision(12);
    for (size_t row=0; row<allRows.size() / columnCount; row++)
    {
      const double *values = &allRows[row * columnCount];
      out << static_cast<long>(values[0]);
      for (int column=1; column<columnCount; column++) out << "," << values[column];
      out << "\n";
    }
  }

  //! Writes a 2D float64 array as a NumPy .npy file (format 1.0, C order), so the post-processing can np.load() it.
  void writeNpy(const std::string &path, const std::vector<double> &values, size_t numRows, size_t numColumns)
  {
    std::ostringstream header;
    header << "{'descr': '<f8', 'fortran_order': False, 'shape': (" << numRows << ", " << numColumns << "), }";
    std::string headerString = header.str();
    const size_t preamble = 10; // magic (6) + version (2) + header length (2)
    headerString.append(64 - (preamble + headerString.size() + 1) % 64, ' ');
    headerString += '\n';
    std::ofstream out(path, std::ios::binary);
    TEUCHOS_TEST_FOR_EXCEPTION(!out, std::runtime_error, "could not open " + path);
    out.write("\x93NUMPY\x01\x00", 8);
    const uint16_t headerLength = static_cast<uint16_t>(headerString.size());
    const char lengthBytes[2] = {static_cast<char>(headerLength & 0xff), static_cast<char>(headerLength >> 8)};
    out.write(lengthBytes, 2);
    out.write(headerString.data(), headerString.size());
    out.write(reinterpret_cast<const char *>(values.data()), sizeof(double) * values.size());
  }

  //! Newton-Cotes weights for n equally spaced points on [-1,1], endpoints included: exact for polynomials of degree
  //! n-1 (n if n is odd).  Used to integrate f over (x, u_x, u_y) from the uniform phase-space samples.
  std::vector<double> newtonCotesWeights(int n)
  {
    // solve sum_j w_j s_j^k = int_{-1}^{1} s^k ds, k = 0..n-1 (Vandermonde, small n)
    std::vector<double> s(n), A(n * n), b(n);
    for (int j=0; j<n; j++) s[j] = -1.0 + 2.0 * j / (n - 1);
    for (int k=0; k<n; k++)
    {
      for (int j=0; j<n; j++) A[k * n + j] = std::pow(s[j], k);
      b[k] = (k % 2 == 0) ? 2.0 / (k + 1) : 0.0;
    }
    for (int col=0; col<n; col++) // Gaussian elimination with partial pivoting
    {
      int pivot = col;
      for (int row=col+1; row<n; row++) if (std::abs(A[row * n + col]) > std::abs(A[pivot * n + col])) pivot = row;
      for (int j=0; j<n; j++) std::swap(A[col * n + j], A[pivot * n + j]);
      std::swap(b[col], b[pivot]);
      for (int row=col+1; row<n; row++)
      {
        const double factor = A[row * n + col] / A[col * n + col];
        for (int j=col; j<n; j++) A[row * n + j] -= factor * A[col * n + j];
        b[row] -= factor * b[col];
      }
    }
    std::vector<double> w(n);
    for (int row=n-1; row>=0; row--)
    {
      double sum = b[row];
      for (int j=row+1; j<n; j++) sum -= A[row * n + j] * w[j];
      w[row] = sum / A[row * n + row];
    }
    return w;
  }

  //! Phase-space diagnostic: samples f at the slab's final time on a uniform (pointsPerDim)^3 grid of reference points in
  //! (x, u_x, u_y) on every phase-space cell (cell boundaries included), so that with pointsPerDim > degree the
  //! post-processing can reconstruct each cell's polynomial exactly (as plot_density.py does for n_e).  Only cells whose
  //! time extent ends at the slab's final time are sampled (one layer when a slab has several time cells).  If writeSamples,
  //! each rank writes its cells to <prefix>_part<rank>.npy, columns (cell, x, u_x, u_y, f), and rank 0 writes
  //! <prefix>_meta.txt (pointsPerDim, degree, t).  Every call appends one line of integrals over (x, u) at the slab end,
  //! from Newton-Cotes weights on the samples, to reductionsPath (rank 0):
  //!   int f; int f over u_x < 0 (electrons moving back toward the cathode); the same two over x < xNear; and the
  //!   integral of the negative part of f (sampled, so approximate).
  //! Collective.
  void writePhaseSpaceDiagnostic(Teuchos::RCP<VlasovSpaceTimeFormulation> form, int speciesOrdinal, int pointsPerDim,
                                 bool writeSamples, const std::string &prefix, const std::string &reductionsPath,
                                 int slabOrdinal, double xNear, bool atSlabStart = false)
  {
    // atSlabStart: sample f at the slab's initial time instead of its final time (reductions only; no samples written)
    if (atSlabStart) writeSamples = false;
    MeshPtr mesh = form->vlasovMesh();
    const int rank = mesh->Comm()->getRank();
    const int fID = form->f(speciesOrdinal)->ID();
    FunctionPtr fFunction = Function::solution(form->f(speciesOrdinal), form->vlasovSolution());
    const int n = pointsPerDim;
    const int pointCount = n * n * n;
    // reference coordinates (x, t, u_x, u_y), t = +1 (slab end) or -1 (slab start); x fastest, then u_x, then u_y
    FieldContainer<double> refPoints(pointCount, 4);
    for (int k=0; k<n; k++)
      for (int j=0; j<n; j++)
        for (int i=0; i<n; i++)
        {
          const int p = (k * n + j) * n + i;
          refPoints(p, 0) = -1.0 + 2.0 * i / (n - 1);
          refPoints(p, 1) = atSlabStart ? -1.0 : 1.0;
          refPoints(p, 2) = -1.0 + 2.0 * j / (n - 1);
          refPoints(p, 3) = -1.0 + 2.0 * k / (n - 1);
        }
    const std::vector<double> w1 = newtonCotesWeights(n);

    const auto &cellIDs = mesh->cellIDsInPartition();
    std::vector<double> samples;
    if (writeSamples) samples.reserve(cellIDs.size() * pointCount * 5);
    double sums[5] = {0, 0, 0, 0, 0}; // int f, int f (u_x < 0), int f (x < xNear), int f (x < xNear, u_x < 0), int f^-
    int degree = 0;
    const double t1 = atSlabStart ? form->t0() : form->t1(); // the time sampled
    for (GlobalIndexType cellID : cellIDs)
    {
      degree = std::max(degree, mesh->getElementType(cellID)->trialOrderPtr->getBasis(fID)->getDegree());
      BasisCachePtr basisCache = BasisCache::basisCacheForCell(mesh, cellID);
      basisCache->setRefCellPointsFC(refPoints);
      const auto &physicalPoints = basisCache->getPhysicalCubaturePointsFC(); // (1, P, 4): x, t, u_x, u_y
      // with several time cells per slab, only those ending at the slab's final time (starting at its initial time)
      // carry the slab-end (slab-start) f
      if (std::abs(physicalPoints(0, 0, 1) - t1) > 1e-10 * std::max(1.0, std::abs(t1))) continue;
      FieldContainer<double> fValues(1, pointCount);
      fFunction->values(fValues, basisCache);
      // the cell's extent in x, u_x, u_y (affine hypercube cells: corners are the first and last sample points)
      const double hx  = physicalPoints(0, pointCount - 1, 0) - physicalPoints(0, 0, 0);
      const double hux = physicalPoints(0, pointCount - 1, 2) - physicalPoints(0, 0, 2);
      const double huy = physicalPoints(0, pointCount - 1, 3) - physicalPoints(0, 0, 3);
      const double xCenter  = physicalPoints(0, 0, 0) + 0.5 * hx;
      const double uxCenter = physicalPoints(0, 0, 2) + 0.5 * hux;
      const double scale = 0.125 * hx * hux * huy;
      for (int k=0; k<n; k++)
        for (int j=0; j<n; j++)
          for (int i=0; i<n; i++)
          {
            const int p = (k * n + j) * n + i;
            const double f = fValues(0, p);
            const double weighted = scale * w1[i] * w1[j] * w1[k] * f;
            sums[0] += weighted;
            if (uxCenter < 0) sums[1] += weighted;
            if (xCenter < xNear) sums[2] += weighted;
            if ((xCenter < xNear) && (uxCenter < 0)) sums[3] += weighted;
            if (f < 0) sums[4] += weighted;
            if (writeSamples)
            {
              samples.insert(samples.end(), {double(cellID), physicalPoints(0, p, 0), physicalPoints(0, p, 2),
                                             physicalPoints(0, p, 3), f});
            }
          }
    }
    double globalSums[5];
    for (int i=0; i<5; i++) globalSums[i] = MPIWrapper::sum(mesh->Comm(), sums[i]);
    degree = MPIWrapper::max(mesh->Comm(), degree);
    if (writeSamples)
    {
      writeNpy(prefix + "_part" + std::to_string(rank) + ".npy", samples, samples.size() / 5, 5);
      if (rank == 0)
      {
        std::ofstream meta(prefix + "_meta.txt");
        meta << "pointsPerDim " << n << "\ndegree " << degree << "\nt " << std::setprecision(12) << t1 << "\nslab " << slabOrdinal
             << "\nranks " << mesh->Comm()->getSize() << "\ncolumns cell x u_x u_y f\n";
      }
    }
    if (rank == 0)
    {
      const bool newFile = !std::ifstream(reductionsPath).good();
      std::ofstream out(reductionsPath, std::ios::app);
      if (newFile) out << "slab,t,int_f,int_f_ux_neg,int_f_near,int_f_near_ux_neg,int_f_negative_part,x_near\n";
      out << std::setprecision(12) << slabOrdinal << "," << t1;
      for (int i=0; i<5; i++) out << "," << globalSums[i];
      out << "," << xNear << "\n";
    }
  }

  //! Collective.  The charge balance of a slab from the flux trace t_n alone: t_n is single-valued on interior sides, so
  //! its integral over every cell's boundary is its integral over the slab's boundary, which for exact conservation
  //! vanishes (the Vlasov equation has no source).  Prints one CHARGE_BALANCE line: the outward flux through each part
  //! of the boundary -- t0 (minus the charge at the slab start), t1 (the charge at its end), x0 (the cathode: minus the
  //! charge emitted), x1 (the anode: the charge absorbed), and the velocity limits -- and their sum, the conservation
  //! error, also relative to the charge that came in (at t0 and through the cathode).  A boundary side is classified
  //! by the coordinate that is constant on it, so this works on box and extruded meshes alike.
  void reportChargeBalance(Teuchos::RCP<VlasovSpaceTimeFormulation> form, int speciesOrdinal, int slabOrdinal, int refinementStep = -1)
  {
    MeshPtr mesh = form->vlasovMesh();
    const int rank = mesh->Comm()->getRank();
    const int dim = mesh->getDimension(); // (x, t, u_x, u_z)
    const bool weightFluxesBySideParity = true;
    FunctionPtr tn = Function::solution(form->t_n_hat(speciesOrdinal), form->vlasovSolution(), weightFluxesBySideParity);
    FunctionPtr fField = Function::solution(form->f(speciesOrdinal), form->vlasovSolution());
    auto topology = mesh->getTopology();
    std::vector<double> sums(2 * dim, 0.0); // [2 * direction + upper]
    std::vector<double> fSums(2 * dim, 0.0); // the field f's integral over each part of the boundary (on the velocity limits:
                                             // charge against the edge of the velocity domain, where t_n = 0 is imposed)
    for (GlobalIndexType cellID : mesh->cellIDsInPartition())
    {
      CellPtr cell = topology->getCell(cellID);
      BasisCachePtr basisCache;
      for (unsigned side=0; side<cell->getSideCount(); side++)
      {
        if (!cell->isBoundary(side)) continue;
        if (basisCache == Teuchos::null) basisCache = BasisCache::basisCacheForCell(mesh, cellID);
        BasisCachePtr sideCache = basisCache->getSideBasisCache(side);
        const auto &points = sideCache->getPhysicalCubaturePointsFC(); // (1, P, dim)
        const int pointCount = points.dimension(1);
        int direction = 0;
        double smallestSpread = std::numeric_limits<double>::max();
        for (int d=0; d<dim; d++)
        {
          double lo = points(0,0,d), hi = points(0,0,d);
          for (int p=1; p<pointCount; p++) { lo = std::min(lo, points(0,p,d)); hi = std::max(hi, points(0,p,d)); }
          if (hi - lo < smallestSpread) { smallestSpread = hi - lo; direction = d; }
        }
        const auto &cellPoints = basisCache->getPhysicalCubaturePointsFC();
        double center = 0;
        for (int p=0; p<cellPoints.dimension(1); p++) center += cellPoints(0,p,direction);
        center /= cellPoints.dimension(1);
        const int upper = (points(0,0,direction) > center) ? 1 : 0;
        Camellia::FieldContainer<double> values(1, pointCount);
        tn->values(values, sideCache);
        const auto &measures = sideCache->getWeightedMeasures();
        double sideFlux = 0;
        for (int p=0; p<pointCount; p++) sideFlux += values(0,p) * measures(0,p);
        sums[2 * direction + upper] += sideFlux;
        Camellia::FieldContainer<double> fValues(1, pointCount);
        fField->values(fValues, sideCache);
        double sideF = 0;
        for (int p=0; p<pointCount; p++) sideF += fValues(0,p) * measures(0,p);
        fSums[2 * direction + upper] += sideF;
      }
    }
    std::vector<double> global(sums.size());
    for (size_t i=0; i<sums.size(); i++) global[i] = MPIWrapper::sum(mesh->Comm(), sums[i]);
    std::vector<double> fGlobal(fSums.size());
    for (size_t i=0; i<fSums.size(); i++) fGlobal[i] = MPIWrapper::sum(mesh->Comm(), fSums[i]);
    if (rank == 0)
    {
      double velocityFlux = 0, residual = 0;
      for (int d=0; d<dim; d++) residual += global[2*d] + global[2*d+1];
      for (int d=2; d<dim; d++) velocityFlux += global[2*d] + global[2*d+1];
      const double chargeIn = -global[2*1+0] - std::min(global[2*0+0], 0.0); // at t0, and through the cathode
      std::cout << std::setprecision(10);
      std::cout << ((refinementStep < 0) ? "CHARGE_BALANCE slab=" : "CHARGE_BALANCE_STEP slab=") << slabOrdinal;
      if (refinementStep >= 0) std::cout << " step=" << refinementStep;
      std::cout << " t0=" << global[2] << " t1=" << global[3] << " cathode=" << global[0]
                << " anode=" << global[1] << " velocity_limits=" << velocityFlux << " residual=" << residual
                << " relative=" << ((chargeIn != 0) ? residual / chargeIn : 0.0);
      // int f over each velocity limit (u_x min, u_x max, u_z min, u_z max), and over the anode for comparison
      std::cout << " f_at_ux_min=" << fGlobal[4] << " f_at_ux_max=" << fGlobal[5];
      if (dim > 3) std::cout << " f_at_uz_min=" << fGlobal[6] << " f_at_uz_max=" << fGlobal[7];
      std::cout << " f_at_anode=" << fGlobal[1] << std::endl;
      std::cout << std::setprecision(6);
    }
  }

}

class Maxwellian1T2V : public TFunction<double>
{
  Teuchos::RCP<ParameterFunction> _ux, _uy, _sigma, _n;
public:
  Maxwellian1T2V(double ux, double uy, double sigma, double n)
  :
  _ux(ParameterFunction::parameterFunction(ux,"ux")),
  _uy(ParameterFunction::parameterFunction(uy,"uy")),
  _sigma(ParameterFunction::parameterFunction(sigma,"sigma")),
  _n(ParameterFunction::parameterFunction(n,"n"))
  {}
  
  Maxwellian1T2V(Teuchos::RCP<ParameterFunction> ux,
                 Teuchos::RCP<ParameterFunction> uy,
                 Teuchos::RCP<ParameterFunction> sigma,
                 Teuchos::RCP<ParameterFunction> n)
  :
  _ux(ux),
  _uy(uy),
  _sigma(sigma),
  _n(n)
  {}
  
  void values(FieldContainer<double> &values, BasisCachePtr basisCache) override
  {
    auto & phaseSpacePoints = basisCache->getPhysicalCubaturePointsFC();
    const int numCells  = phaseSpacePoints.dimension(0);
    const int numPoints = phaseSpacePoints.dimension(1);
    
    const double n     =     _n->getConstantValue();
    const double sigma = _sigma->getConstantValue();
    const double ux    =    _ux->getConstantValue();
    const double uy    =    _uy->getConstantValue();
    
    const double weight = n / (2. * M_PI * sigma * sigma); // 2V normalization: the integral over (ux, uy) is n
//    std::cout << "weight: " << weight << std::endl;
    for (int cellOrdinal=0; cellOrdinal<numCells; cellOrdinal++)
    {
      for (int pointOrdinal=0; pointOrdinal<numPoints; pointOrdinal++)
      {
        const double vx = phaseSpacePoints(cellOrdinal,pointOrdinal,2); // vx is the third dimension for 1D1T2V
        const double vy = phaseSpacePoints(cellOrdinal,pointOrdinal,3); // vy is the fourth dimension for 1D1T2V
        const double exponent = - 0.5 * ((vx - ux) * (vx - ux) + (vy - uy) * (vy - uy)) / (sigma * sigma);
        values(cellOrdinal,pointOrdinal) = weight * std::exp(exponent);
      }
    }
  }
  
  TFunctionPtr<double> dx() override
  {
    return Function::zero();
  }
  
  TFunctionPtr<double> dy() override
  {
    return Function::zero();
  }
  
  TFunctionPtr<double> dvx()
  {
    auto vx = MonomialFunction::xi_n(2, 1);
    FunctionPtr f_M = Teuchos::rcp( new Maxwellian1T2V(_ux, _uy,_sigma,_n));
    FunctionPtr ux    = _ux;
    FunctionPtr sigma = _sigma;
    return (ux - vx) / (sigma * sigma) * f_M;
  }
  
  TFunctionPtr<double> dvy()
  {
    auto vy = MonomialFunction::xi_n(3, 1);
    FunctionPtr f_M = Teuchos::rcp( new Maxwellian1T2V(_ux, _uy,_sigma,_n));
    FunctionPtr uy    = _uy;
    FunctionPtr sigma = _sigma;
    return (uy - vy) / (sigma * sigma) * f_M;
  }
  
  TFunctionPtr<double> dz() override
  {
    return dvx();
  }
  
  TFunctionPtr<double> dt() override
  {
    return Function::zero();
  }
  
  TFunctionPtr<double> di(int i) override
  {
    if (i == 3) // 1-based
    {
      return dvx();
    }
    else if (i == 4) // 1-based
    {
      return dvy();
    }
    else
    {
      return Function::zero();
    }
  }
  
  void set_n(double nValue)
  {
    _n->setValue(nValue);
  }
  
  double get_n() const
  {
    return _n->getConstantValue();
  }
  
  void set_sigma(double sigmaValue)
  {
    _sigma->setValue(sigmaValue);
  }
  
  void set_ux(double uxValue)
  {
    _ux->setValue(uxValue);
  }
  
  void set_uy(double uyValue)
  {
    _uy->setValue(uyValue);
  }
};

//! Time profile of the emitted density for space-charge-limited emission:
//!   n(t) = sum_j a_j B_j(s),  s = (t - t0)/(t1 - t0),
//! with B_j the degree-m Bernstein polynomials on the current time slab [t0, t1] (set per slab with setSlab()).  The
//! Bernstein basis is nonnegative and sums to one, so a_j >= 0 gives n >= 0; a_0 and a_m are the slab-start and slab-end
//! values.  Multiplies the inflow Maxwellian, whose amplitude is then 1.  Time is the second coordinate in 1D1T2V.
class EmissionTimeProfile : public TFunction<double>
{
  std::vector<double> _coefficients;
  double _t0 = 0, _t1 = 1;
public:
  explicit EmissionTimeProfile(int degree, double n) : _coefficients(degree + 1, n) {}

  static double bernstein(int m, int j, double s)
  {
    double binomial = 1;
    for (int i=1; i<=j; i++) binomial = binomial * (m - j + i) / i;
    return binomial * std::pow(s, j) * std::pow(1.0 - s, m - j);
  }

  void setSlab(double t0, double t1) { _t0 = t0; _t1 = t1; }
  int degree() const { return int(_coefficients.size()) - 1; }
  const std::vector<double> &coefficients() const { return _coefficients; }
  void setCoefficients(const std::vector<double> &a) { _coefficients = a; }
  double mean() const
  {
    double sum = 0;
    for (double a : _coefficients) sum += a;
    return sum / _coefficients.size();
  }

  double valueAtS(double s) const
  {
    const int m = degree();
    double value = 0;
    for (int j=0; j<=m; j++) value += _coefficients[j] * bernstein(m, j, s);
    return value;
  }
  double value(double t) const { return valueAtS((t - _t0) / (_t1 - _t0)); }

  //! Re-expands the profile for the next slab, of the same width, as the constant equal to its value at the current
  //! slab's end (the emission at the start of the next slab continues from the end of this one).
  void advanceToNextSlab(double nextT0, double nextT1)
  {
    const double endValue = _coefficients.back();
    std::fill(_coefficients.begin(), _coefficients.end(), endValue);
    setSlab(nextT0, nextT1);
  }

  void values(FieldContainer<double> &values, BasisCachePtr basisCache) override
  {
    auto & points = basisCache->getPhysicalCubaturePointsFC();
    const int numCells  = points.dimension(0);
    const int numPoints = points.dimension(1);
    for (int cellOrdinal=0; cellOrdinal<numCells; cellOrdinal++)
    {
      for (int pointOrdinal=0; pointOrdinal<numPoints; pointOrdinal++)
      {
        values(cellOrdinal,pointOrdinal) = value(points(cellOrdinal,pointOrdinal,1));
      }
    }
  }
  TFunctionPtr<double> dx() override { return Function::zero(); }
  TFunctionPtr<double> dy() override { return Function::zero(); }
  TFunctionPtr<double> dz() override { return Function::zero(); }
};

class TemporalRamp1D1T : public TFunction<double>
{
  double _rampWidth; // amount of time before the value is 1.0
public:
  TemporalRamp1D1T(double rampWidth)
  :
  _rampWidth(rampWidth)
  {}
  
  void values(FieldContainer<double> &values, BasisCachePtr basisCache) override
  {
    auto & spaceTimePoints = basisCache->getPhysicalCubaturePointsFC();
    const int numCells  = spaceTimePoints.dimension(0);
    const int numPoints = spaceTimePoints.dimension(1);
    
    for (int cellOrdinal=0; cellOrdinal<numCells; cellOrdinal++)
    {
      for (int pointOrdinal=0; pointOrdinal<numPoints; pointOrdinal++)
      {
        const double t = spaceTimePoints(cellOrdinal,pointOrdinal,1); // t is the second dimension for 1D1T
        double value;
        if (t < _rampWidth)
        {
          value = t / _rampWidth;
        }
        else
        {
          value = 1.0;
        }
        values(cellOrdinal,pointOrdinal) = value;
      }
    }
  }
  
  TFunctionPtr<double> dx() override
  {
    return Function::zero();
  }
  
  TFunctionPtr<double> dy() override
  {
    auto heavisideT = Function::heavisideY(_rampWidth); // 1 for y < _rampWidth, 0 otherwise
    return (1.0 / _rampWidth) * heavisideT;
  }
  
  TFunctionPtr<double> dz() override
  {
    return Function::zero();
  }
  
  TFunctionPtr<double> dt() override
  {
    return dy();
  }
  
  TFunctionPtr<double> di(int i) override
  {
    if (i == 2) // 1-based
    {
      return dt();
    }
    else
    {
      return Function::zero();
    }
  }
};

class ErrorIndicatorFunction : public Function
{
  ErrorIndicatorPtr _errorIndicator;
public:
  ErrorIndicatorFunction(ErrorIndicatorPtr errorIndicator)
  :
  Function("ErrorIndicatorFunction", 0, Function::VARIES_IN_NO_DIMENSION), // constant on each cell
  _errorIndicator(errorIndicator)
  {}

  using Function::values;
  
  virtual void values(Camellia::FieldContainer<double> &values, BasisCachePtr basisCache)
  {
    // we assume that measureError() has been called before values() is called
    // we also assume that values() will only be called for MPI-local cells
    
    const auto & errorMeasures = _errorIndicator->localErrorMeasures();
    vector<GlobalIndexType> cellIDs = basisCache->cellIDs();

    int numCells = cellIDs.size();
    for (int cellOrdinal=0; cellOrdinal<numCells; cellOrdinal++)
    {
      const auto &cellID = cellIDs[cellOrdinal];
      auto entry = errorMeasures.find(cellID);
      if (entry == errorMeasures.end())
      {
        TEUCHOS_TEST_FOR_EXCEPTION(true, std::invalid_argument, "cellID not found in local errorMeasures");
      }
      const double error = entry->second;
      
      for (int pointOrdinal=0; pointOrdinal<values.dimension(1); pointOrdinal++)
      {
        values(cellOrdinal,pointOrdinal) = error;
      }
    }
  }
  
  void values(Intrepid2::Data<double, Camellia::DeviceType> values, BasisCachePtr basisCache)
  {
    auto underlyingView1 = values.template getUnderlyingView<1>();
    
    const int numCells = underlyingView1.extent_int(0);
    
    const auto & errorMeasures = _errorIndicator->localErrorMeasures();
    
    vector<GlobalIndexType> cellIDs = basisCache->cellIDs();
    TEUCHOS_TEST_FOR_EXCEPTION(cellIDs.size() != numCells, std::invalid_argument, "underlying view doesn't have the expected length");
    
    auto underlyingViewHost = Kokkos::create_mirror_view(underlyingView1);
    
    for (int cellOrdinal=0; cellOrdinal<numCells; cellOrdinal++)
    {
      const auto &cellID = cellIDs[cellOrdinal];
      auto entry = errorMeasures.find(cellID);
      if (entry == errorMeasures.end())
      {
        TEUCHOS_TEST_FOR_EXCEPTION(true, std::invalid_argument, "cellID not found in local errorMeasures");
      }
      const double error = entry->second;
      
      underlyingViewHost(cellOrdinal) = error;
    }
    
    Kokkos::deep_copy(underlyingView1, underlyingViewHost);
  }
};

class CellIDFunction : public Function
{
public:
  CellIDFunction() : Function(0) {}

  using Function::values;
  
  virtual void values(Camellia::FieldContainer<double> &values, BasisCachePtr basisCache)
  {
    vector<GlobalIndexType> cellIDs = basisCache->cellIDs();

    for (int cellOrdinal=0; cellOrdinal<cellIDs.size(); cellOrdinal++)
    {
      for (int pointOrdinal=0; pointOrdinal<values.dimension(1); pointOrdinal++)
      {
        values(cellOrdinal,pointOrdinal) = cellIDs[cellOrdinal];
      }
    }
  }
};

void checkMesh( MeshPtr mesh)
{
  const auto & myCellIDs = mesh->cellIDsInPartition();
  
  auto globalDofAssignment = mesh->globalDofAssignment();
  
  const int sideDim = mesh->getDimension() - 1;
  
  for (auto & cellID : myCellIDs)
  {
    CellPtr cell = mesh->getTopology()->getCell(cellID);
    int sideCount = cell->getSideCount();
    for (int sideOrdinal=0; sideOrdinal<sideCount; sideOrdinal++)
    {
      // CHECK PARITY CONSISTENCY
      auto neighborInfo = cell->getNeighborInfo(sideOrdinal, mesh->getTopology());
      const IndexType & neighborCellID = neighborInfo.first;
      const auto & mySideOrdinalInNeighbor = neighborInfo.second;
      if (neighborCellID != -1)
      {
        int myParity       = globalDofAssignment->sideParity(cellID, sideOrdinal);
        int neighborParity = globalDofAssignment->sideParity(neighborCellID, mySideOrdinalInNeighbor);
        TEUCHOS_TEST_FOR_EXCEPTION(myParity != -neighborParity, std::invalid_argument, "inconsistent parities");
      }
      else
      {
        int myParity       = globalDofAssignment->sideParity(cellID, sideOrdinal);
        TEUCHOS_TEST_FOR_EXCEPTION(myParity != 1, std::invalid_argument, "incorrect parity for boundary side");
      }
      
      // CHECK SIDE VERTEX CONSISTENCY
      auto vertices = cell->vertices();
      auto cellTopo = cell->topology();
      
      auto sideTopo = cellTopo->getSide(sideOrdinal);
      
      int sideVertexCount = sideTopo->getVertexCount();
      
      int sideIndex = cell->entityIndex(sideDim, sideOrdinal);
      auto sideVertices = mesh->getTopology()->getEntityVertexIndices(sideDim, sideIndex);
      
      for (int v_ord = 0; v_ord < sideVertexCount; v_ord++)
      {
        int v_ord_in_cell = cellTopo->getNodeMap(sideDim, sideOrdinal, v_ord);
        
        int vertexIndexCell = vertices[v_ord_in_cell];
        int vertexIndexSide = sideVertices[v_ord];
        
        TEUCHOS_TEST_FOR_EXCEPTION(vertexIndexCell != vertexIndexSide, std::invalid_argument, "cell and side have inconsistent vertex indices");
      }
    }
  }
}

//! Vertices on [left, right] that resolve a feature at center: a uniform core of elements of width coreElementWidth
//! covering [center - coreHalfWidth, center + coreHalfWidth] (clipped to the domain), and element widths growing
//! geometrically by growthRatio from the core out to each boundary.  A final element narrower than half its
//! predecessor is merged into it.
std::vector<double> gradedVertices(const double left, const double right, const double center,
                                   const double coreElementWidth, const double coreHalfWidth, const double growthRatio)
{
  TEUCHOS_TEST_FOR_EXCEPTION((coreElementWidth <= 0) || (growthRatio < 1) || (right <= left), std::invalid_argument,
                             "gradedVertices(): invalid arguments");
  const double coreLeft  = std::max(left,  center - coreHalfWidth);
  const double coreRight = std::min(right, center + coreHalfWidth);
  // geometrically graded vertices from start (exclusive) to end (inclusive), first width growthRatio * coreElementWidth
  auto gradedSide = [&](const double start, const double end) {
    std::vector<double> sideVertices;
    const double length = std::abs(end - start);
    const double direction = (end > start) ? 1.0 : -1.0;
    double position = 0, width = coreElementWidth * growthRatio;
    while (length - position > 0)
    {
      const double remaining = length - position;
      if (remaining <= width * 1.5)
      {
        sideVertices.push_back(end); // last element absorbs the remainder (at most 1.5x its nominal width)
        break;
      }
      position += width;
      sideVertices.push_back(start + direction * position);
      width *= growthRatio;
    }
    return sideVertices;
  };
  std::vector<double> vertices;
  auto leftSide = gradedSide(coreLeft, left);
  for (auto it = leftSide.rbegin(); it != leftSide.rend(); it++) vertices.push_back(*it);
  const int numCoreElements = std::max(1, int(std::ceil((coreRight - coreLeft) / coreElementWidth - 1e-10)));
  for (int i=0; i<=numCoreElements; i++)
  {
    vertices.push_back(coreLeft + (coreRight - coreLeft) * double(i) / double(numCoreElements));
  }
  for (double vertex : gradedSide(coreRight, right)) vertices.push_back(vertex);
  return vertices;
}

//! Ensures that value is a vertex, if it lies strictly inside the vertex range: moves the nearer vertex of the interval
//! containing it if that vertex is within a quarter of the interval width, and otherwise inserts value.  (The inflow
//! boundary condition is imposed on whole mesh sides, so a side straddling u_x = 0 on the cathode or anode would receive
//! it on its outflow part too.)
void ensureVertexAt(std::vector<double> &vertices, const double value)
{
  for (size_t i=0; i+1<vertices.size(); i++)
  {
    const double left = vertices[i], right = vertices[i+1];
    if ((value <= left) || (value >= right)) continue;
    const double width = right - left;
    if      ((value - left) < 0.25 * width) vertices[i]   = value;
    else if ((right - value) < 0.25 * width) vertices[i+1] = value;
    else    vertices.insert(vertices.begin() + i + 1, value);
    return;
  }
}

std::vector<double> uniformVertices(const double left, const double width, const int numElements)
{
  std::vector<double> vertices(numElements+1);
  for (int i=0; i<=numElements; i++) vertices[i] = left + double(i) / double(numElements) * width;
  return vertices;
}

//! Checks the matrix-free Vlasov operator (sum-factorized B, fast-diagonalization G^{-1}) against the assembled
//! stiffness matrix with the current fields (|S x - A x| / |A x| for a random x, the diagonal), and solves the slab's
//! system by matrix-free CG with point and trace-block Jacobi, reporting iterations and condition-number estimates (and
//! the difference from a direct solve).  With compareAssembled false, only the matrix-free solves are run.
//! Needs the separable graph norm and a full tensor-product test space (--separableGraphTestNorm --useFullTensorTestBasis).
//! options of the matrix-free check's solves: the one-level (Jacobi) solves, and the two-level smoother
struct MatrixFreeSolveOptions
{
  bool oneLevel = true;
  bool coarseGMG = false; // below the fine level: the conventional GMG on the lowest-order h-hierarchy, instead of an exact solve
  bool twoLevelSolve = true;
  bool compareSmoothers = false; // after the multigrid solve, repeat it with the other of {transport sweep, element Schwarz}
  std::string smootherVariants; // comma-separated kind:degree:ratio (kind sweep or es): multigrid PCG with each, one production solve
  bool slowModeDiagnose = false; // with smootherVariants: power iteration on I - M^{-1} S for each, and where its slow mode lives
  std::string diagonalFitPath; // write the exact diagonal with each dof's tensor layout here, wait for <path>.ready (a list of
                               // "name file" lines: fitted diagonals, "lid value" per line), and run Jacobi PCG with each
  bool txSweep = false; // one-level PCG with a t-x-only sweep (velocity faces as face blocks), actual and frozen (zero-field) coefficients
  bool multiplicativeSchwarz = false; // one-level PCG with element Schwarz: additive, and multiplicative in several orders
  bool sweepOnly = false;             // with multiplicativeSchwarz: only the transport sweep
  bool sweepDiagnose = false;         // the top eigenvector of P S: where it lives
  int sweepDiagnoseVariant = 1;       // which sweep variant to diagnose (0: plain, 1: additive face blocks, 2: multiplicative)
  double characteristicTolerance = 1e-8; // faces with |beta . n| <= this * max |beta|: out of the sweep, face blocks
  int maxSweepBlockCells = 64;        // the component block sweep: skipped if a strongly connected component is larger
  bool weightedCycleBreaking = false; // lag the weakest couplings (|beta . n| / h_n) on cycles
  double mixedFaceTolerance = 0.01;   // the merged-block sweep: faces where beta . n changes sign by more than this * max|beta|
  double smootherMixedFaceTolerance = 0.0; // the sweep smoother: > 0 merges cells across mixed-sign faces (off by default)
  double tolerance = 1e-10; // the check's PCG solves (one-level and multigrid): relative residual reduction
  bool warmStart = false;   // the check's PCG solves start from the production solution (solved with the fields before their last update)
  MatrixFreeDPGTwoLevel::Options twoLevel;
};

//! where a mode lives: |x|^2 by dof class (field, or the flux on faces normal to x, t, u_x, u_y), and the cells with the
//! largest |x|^2 with their centroids, widths and beta ranges
void describeMode(const TVector<double> &xIn, MeshPtr mesh, Teuchos::RCP<BoxCellDPGOperator> local, const MatrixFreeDPGOperator &op,
                  TMapConstPtr map, const std::string &title, int rank)
{
  TVector<double> x(xIn, Teuchos::Copy);
  x.scale(1.0 / x.getVector(0)->norm2());
  // classify the dofs: field, or a flux on a face normal to direction d (x, t, u_x, u_y); and the cells
  GlobalDofAssignmentPtr gda = mesh->globalDofAssignment();
  const char *names[] = {"x-face", "t-face", "ux-face", "uy-face"};
  std::map<std::string, double> byClass;
  std::vector<double> byCell(op.cells().size(), 0.0);
  std::vector<bool> counted(map->getLocalNumElements(), false);
  auto xv = x.getLocalViewHost(Tpetra::Access::ReadOnly);
  for (size_t k=0; k<op.cells().size(); k++)
  {
    const GlobalIndexType cellID = op.cells()[k];
    const int n = local->trialDofCount(cellID);
    Camellia::FieldContainer<double> unit(n), globalData;
    Camellia::FieldContainer<GlobalIndexType> globalIndices;
    for (int l=0; l<n; l++)
    {
      unit.initialize(0.0); unit[l] = 1.0;
      gda->interpretLocalData(cellID, unit, globalData, globalIndices);
      for (int i=0; i<globalIndices.size(); i++)
      {
        if (globalData[i] == 0.0) continue;
        const auto lid = map->getLocalElement(globalIndices[i]);
        const double value = xv(lid,0) * xv(lid,0);
        byCell[k] += value;
        if (counted[lid]) continue;
        counted[lid] = true;
        const int side = local->dofSide(cellID, l);
        std::string name = "field";
        if (side >= 0) { int normal, endpoint; local->sideNormal(cellID, side, normal, endpoint); name = names[normal]; }
        byClass[name] += value;
      }
    }
  }
  if (rank == 0)
  {
    std::cout << "  " << title << ": |x|^2 by dof class:";
    for (const auto &entry : byClass) std::cout << " " << entry.first << " " << entry.second;
    std::cout << "\n  cells with the largest |x|^2 (cell centroid x, t, u_x, u_y: weight):\n";
    std::vector<int> index(byCell.size());
    for (size_t i=0; i<index.size(); i++) index[i] = int(i);
    std::sort(index.begin(), index.end(), [&](int a, int b) { return byCell[a] > byCell[b]; });
    for (int i=0; i<std::min<int>(12, int(index.size())); i++)
    {
      std::vector<double> centroid = mesh->getCellCentroid(op.cells()[index[i]]);
      std::vector<double> minima, maxima;
      local->testDerivativeCoefficientRanges(op.cells()[index[i]], minima, maxima);
      Camellia::FieldContainer<double> nodes = mesh->physicalCellNodesForCell(op.cells()[index[i]]);
      std::cout << "   ";
      for (double c : centroid) std::cout << " " << c;
      std::cout << ": " << byCell[index[i]] << "; widths";
      for (int d=0; d<nodes.dimension(2); d++)
      {
        double lo = nodes(0,0,d), hi = nodes(0,0,d);
        for (int node=1; node<nodes.dimension(1); node++) { lo = std::min(lo, nodes(0,node,d)); hi = std::max(hi, nodes(0,node,d)); }
        std::cout << " " << hi - lo;
      }
      std::cout << "; beta ranges";
      for (size_t d=0; d<minima.size(); d++) std::cout << " [" << -maxima[d] << ", " << -minima[d] << "]";
      std::cout << "\n";
    }
  }
}

void checkMatrixFreeVlasovOperator(Teuchos::RCP<VlasovSpaceTimeFormulation> form, int quadratureEnrichment, bool compareAssembled,
                                   const MatrixFreeSolveOptions &solveOptions, int rank)
{
  SolutionPtr vlasovSolution = form->vlasovSolution();
  // per-cell acceleration scales: from the current fields (those of the operator checked)
  auto relativisticForm = Teuchos::rcp_dynamic_cast<RelativisticVlasovSpaceTimeFormulation>(form);
  if (!relativisticForm.is_null()) relativisticForm->clearPerCellAccelerationScales();
  auto ip = Teuchos::rcp_dynamic_cast<SeparableTensorIP>(vlasovSolution->ip());
  if (ip.is_null())
  {
    if (rank == 0) std::cout << "checkMatrixFreeOperator: needs the separable graph norm (--separableGraphTestNorm); skipped.\n";
    return;
  }
  MeshPtr mesh = form->vlasovMesh();
  auto local = Teuchos::rcp(new BoxCellDPGOperator(form->vlasovBF(), ip, mesh, quadratureEnrichment));
  if (rank == 0)
  {
    // the trial and test spaces of the first cell: each variable's basis cardinality and degree
    const GlobalIndexType firstCell = *mesh->cellIDsInPartition().begin();
    ElementTypePtr elemType = mesh->getElementType(firstCell);
    std::cout << "checkMatrixFreeOperator: cell " << firstCell << " trial dofs " << elemType->trialOrderPtr->totalDofs() << " (";
    for (int varID : elemType->trialOrderPtr->getVarIDs())
    {
      const auto &sides = elemType->trialOrderPtr->getSidesForVarID(varID);
      BasisPtr basis = elemType->trialOrderPtr->getBasis(varID, sides[0]);
      std::cout << form->vlasovBF()->varFactory()->trial(varID)->name() << ": " << sides.size() << " x " << basis->getCardinality()
                << " (degree " << basis->getDegree() << ") ";
    }
    std::cout << "), test dofs " << elemType->testOrderPtr->totalDofs() << "\n";
  }
  for (GlobalIndexType cellID : mesh->cellIDsInPartition())
  {
    std::string reason;
    if (!local->supports(cellID, &reason))
    {
      std::cout << "checkMatrixFreeOperator: cell " << cellID << " is not supported (" << reason << "); skipped.\n";
      return;
    }
  }
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto seconds = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
  using MV = MatrixFreeDPGOperator::MV;
  const int enrichment = std::max(vlasovSolution->cubatureEnrichmentDegree(), quadratureEnrichment);
  TMapConstPtr map = vlasovSolution->getPartitionMap();

  if (compareAssembled)
  {
    // the assembled operator with the current fields, without boundary conditions
    SolutionPtr reference = Solution::solution(form->vlasovBF(), mesh, BC::bc(), RHS::rhs(), ip); // no boundary conditions
    reference->setCubatureEnrichmentDegree(enrichment); // the same enrichment as the matrix-free quadrature
    const auto assemblyStart = now();
    reference->initializeLHSVector();
    reference->initializeStiffnessAndLoad();
    reference->populateStiffnessAndLoad();
    const double assemblyTime = seconds(assemblyStart, now());
    TMatrixPtr<double> A = reference->getStiffnessMatrix();
    map = A->getRowMap();
    const auto setupStart = now();
    MatrixFreeDPGOperator op(mesh, local, map);
    MV x(map, 1), Ax(map, 1), Sx(map, 1);
    x.randomize();
    op.applyUnconstrained(x, Sx); // the first application also samples the coefficients and builds the cell inverses
    const double firstApplyTime = seconds(setupStart, now());
    const auto applyStart = now();
    op.applyUnconstrained(x, Sx);
    const double applyTime = seconds(applyStart, now());
    A->apply(x, Ax);
    const double AxNorm = Ax.getVector(0)->normInf();
    Sx.update(-1.0, Ax, 1.0);
    const double relativeError = Sx.getVector(0)->normInf() / AxNorm;
    MV matrixFreeDiagonal(map, 1), assembledDiagonal(map, 1);
    op.diagonal(matrixFreeDiagonal);
    A->getLocalDiagCopy(*assembledDiagonal.getVectorNonConst(0));
    const double diagonalNorm = assembledDiagonal.getVector(0)->normInf();
    matrixFreeDiagonal.update(-1.0, assembledDiagonal, 1.0);
    const double diagonalError = matrixFreeDiagonal.getVector(0)->normInf() / diagonalNorm;
    if (rank == 0)
    {
      std::cout << "checkMatrixFreeOperator: " << A->getGlobalNumRows() << " dofs, " << mesh->numActiveElements()
                << " cells, quadrature enrichment " << quadratureEnrichment << " (the driver's: " << vlasovSolution->cubatureEnrichmentDegree()
                << "): |S x - A x| / |A x| = " << relativeError << ", |diag(S) - diag(A)| / |diag(A)| = " << diagonalError
                << "; assembly " << assemblyTime << " s, matrix-free setup + first application " << firstApplyTime
                << " s, application " << applyTime << " s\n";
    }
  }

  // the slab's system (its boundary conditions and load, the current fields), matrix-free
  std::vector<GlobalIndexType> dirichletIndices;
  std::vector<double> dirichletValues;
  MatrixFreeDPGOperator::dirichletData(mesh, vlasovSolution->bc(), dirichletIndices, dirichletValues);
  MatrixFreeDPGOperator op(mesh, local, map, std::set<GlobalIndexType>(dirichletIndices.begin(), dirichletIndices.end()));
  MV b(map, 1);
  auto t0 = now();
  op.dirichletRightHandSide(vlasovSolution->rhs(), dirichletIndices, dirichletValues, b);
  const double rhsTime = seconds(t0, now());
  if (solveOptions.warmStart)
  {
    // warm start: x0 = the production solution, solved with the fields before their last update (as the previous
    // substep's solution); every PCG below then solves S e = r0 = b - S x0 from e = 0, so the tolerance is a reduction of |r0|
    vlasovSolution->initializeLHSVector(); // the global vector from the cell-local coefficients
    MV x0(map, 1), Sx0(map, 1);
    {
      auto lhs = vlasovSolution->getLHSVector();
      TEUCHOS_TEST_FOR_EXCEPTION(lhs->getLocalLength() != x0.getLocalLength(), std::invalid_argument,
                                 "matrixFreeWarmStart: the solution's vector and the check's map differ");
      x0.getVectorNonConst(0)->assign(*lhs->getVector(0));
    }
    op.apply(x0, Sx0);
    const double bNorm = b.getVector(0)->norm2(), Sx0Norm = Sx0.getVector(0)->norm2();
    b.update(-1.0, Sx0, 1.0);
    double dirichletResidual2 = 0;
    {
      auto view = b.getLocalViewHost(Tpetra::Access::ReadOnly);
      for (GlobalIndexType dof : dirichletIndices)
      {
        const double value = view(map->getLocalElement(dof), 0);
        dirichletResidual2 += value * value;
      }
    }
    if (rank == 0)
      std::cout << "checkMatrixFreeOperator: warm start from the production solution: |b - S x0| / |b| = "
                << b.getVector(0)->norm2() / bNorm << " (|b| = " << bNorm << ", |S x0| = " << Sx0Norm << ", on the Dirichlet rows "
                << std::sqrt(dirichletResidual2) / bNorm << "; |x0| = " << x0.getVector(0)->norm2() << ")\n";
  }
  const double tolerance = solveOptions.tolerance;
  t0 = now();
  auto diagonal = Teuchos::rcp(new MV(map, 1));
  op.diagonal(*diagonal);
  DiagonalScalingOperator pointJacobi(diagonal);
  const double pointSetupTime = seconds(t0, now());
  if (!relativisticForm.is_null() && (RelativisticVlasovSpaceTimeFormulation::perCellAccelerationFloorFraction() > 0.0) && (rank == 0))
  {
    std::vector<double> minima, maxima;
    int cellCount;
    relativisticForm->perCellAccelerationScaleRanges(minima, maxima, cellCount);
    std::cout << "checkMatrixFreeOperator: per-cell acceleration scales (floor fraction "
              << RelativisticVlasovSpaceTimeFormulation::perCellAccelerationFloorFraction() << ", " << cellCount << " cells):";
    for (size_t j=0; j<minima.size(); j++) std::cout << " a_" << j << " in [" << minima[j] << ", " << maxima[j] << "]";
    std::cout << "\n";
  }
  if (!solveOptions.diagonalFitPath.empty())
  {
    // the exact diagonal, with each dof's place in a tensor-product layout: its cell's box, flux normal and endpoint, and
    // per direction a label of its one-dimensional component (MatrixFreeDPGOperator::dofLayout())
    TEUCHOS_TEST_FOR_EXCEPTION(MPIWrapper::TeuchosCommWorld()->getSize() != 1, std::invalid_argument, "matrixFreeDiagonalFit runs on one rank");
    using LO = TMap::local_ordinal_type;
    const int dim = mesh->getDimension();
    std::vector<MatrixFreeDPGOperator::DofLayout> layout;
    op.dofLayout(layout);
    std::set<GlobalIndexType> dirichletSet(dirichletIndices.begin(), dirichletIndices.end());
    auto dView = diagonal->getLocalViewHost(Tpetra::Access::ReadOnly);
    {
      std::ofstream out(solveOptions.diagonalFitPath);
      out << std::setprecision(17);
      out << "# lid dirichlet diagonal normal endpoint lower[" << dim << "] width[" << dim << "] label[" << dim << "]\n";
      std::map<long long, Camellia::FieldContainer<double>> nodesOf;
      for (size_t lid=0; lid<layout.size(); lid++)
      {
        const auto &entry = layout[lid];
        const bool isDirichlet = dirichletSet.count(GlobalIndexType(map->getGlobalElement(LO(lid)))) > 0;
        out << lid << " " << (isDirichlet ? 1 : 0) << " " << dView(lid,0) << " " << entry.normal << " " << entry.endpoint;
        std::vector<double> lo(dim, 0.0), hi(dim, 0.0);
        if (entry.cellID >= 0)
        {
          if (!nodesOf.count(entry.cellID)) nodesOf[entry.cellID] = mesh->physicalCellNodesForCell(GlobalIndexType(entry.cellID));
          const auto &nodes = nodesOf[entry.cellID]; // (1, nodes, dim)
          for (int k=0; k<dim; k++)
          {
            lo[k] = hi[k] = nodes(0,0,k);
            for (int n=1; n<nodes.dimension(1); n++) { lo[k] = std::min(lo[k], nodes(0,n,k)); hi[k] = std::max(hi[k], nodes(0,n,k)); }
          }
        }
        for (int k=0; k<dim; k++) out << " " << lo[k];
        for (int k=0; k<dim; k++) out << " " << hi[k] - lo[k];
        for (int k=0; k<dim; k++) out << " " << ((entry.cellID >= 0) ? entry.label[k] : -2);
        out << "\n";
      }
    }
    if (rank == 0) std::cout << "checkMatrixFreeOperator: wrote the diagonal and the dof layout to " << solveOptions.diagonalFitPath
                             << "; waiting for " << solveOptions.diagonalFitPath << ".ready" << std::endl;
    const std::string readyPath = solveOptions.diagonalFitPath + ".ready";
    struct stat buffer;
    while (stat(readyPath.c_str(), &buffer) != 0) std::this_thread::sleep_for(std::chrono::seconds(10));
    std::this_thread::sleep_for(std::chrono::seconds(2));
    std::ifstream ready(readyPath);
    std::string name, file;
    while (ready >> name >> file)
    {
      auto fitted = Teuchos::rcp(new MV(map, 1));
      fitted->putScalar(1.0);
      {
        auto fView = fitted->getLocalViewHost(Tpetra::Access::ReadWrite);
        std::ifstream in(file);
        long long lid; double value;
        int count = 0;
        while (in >> lid >> value) { fView(lid,0) = value; count++; }
        if (rank == 0) std::cout << "  fitted diagonal " << name << ": " << count << " values read" << std::endl;
      }
      for (GlobalIndexType dof : dirichletIndices) fitted->getLocalViewHost(Tpetra::Access::ReadWrite)(map->getLocalElement(dof), 0) = 1.0;
      DiagonalScalingOperator fittedJacobi(fitted);
      MV u(map, 1);
      t0 = now();
      ConjugateGradientResult result = conjugateGradient(op, &fittedJacobi, b, u, 1e-12, 50000);
      if (rank == 0)
        std::cout << "  Jacobi with diagonal " << name << ": " << result.iterations << " iterations to 1e-12, kappa ~ "
                  << result.conditionNumber() << " (lambda in [" << result.lambdaMin << ", " << result.lambdaMax << "]), "
                  << seconds(t0, now()) << " s" << std::endl;
    }
  }
  t0 = now();
  Teuchos::RCP<TOperator<double>> traceBlockJacobi = op.traceBlockJacobi();
  const double blockSetupTime = seconds(t0, now());
  // two-level: Chebyshev (trace-block diagonal) smoothing; Galerkin coarse operator on the lowest order, same cells
  std::vector<MeshPtr> meshes = GMGSolver::meshesForMultigrid(mesh, 0, 1);
  Teuchos::RCP<MatrixFreeDPGTwoLevel> twoLevel;
  double twoLevelSetupTime = 0;
  if ((meshes.size() >= 2) && solveOptions.twoLevelSolve)
  {
    t0 = now();
    auto opPtr = Teuchos::rcp(new MatrixFreeDPGOperator(mesh, local, map, std::set<GlobalIndexType>(dirichletIndices.begin(), dirichletIndices.end())));
    // the levels below the fine one: the lowest order on the fine mesh only (exact solve), or with its h-hierarchy
    std::vector<MeshPtr> coarseMeshes = solveOptions.coarseGMG ? std::vector<MeshPtr>(meshes.begin(), meshes.end() - 1)
                                                               : std::vector<MeshPtr>{meshes[meshes.size() - 2]};
    MatrixFreeDPGTwoLevel::Options twoLevelOptions = solveOptions.twoLevel;
    twoLevelOptions.weightedCycleBreaking = solveOptions.weightedCycleBreaking;
    twoLevelOptions.mixedFaceTolerance = solveOptions.smootherMixedFaceTolerance;
    twoLevel = Teuchos::rcp(new MatrixFreeDPGTwoLevel(opPtr, vlasovSolution, coarseMeshes, twoLevelOptions));
    twoLevelSetupTime = seconds(t0, now());
  }
  MV uPoint(map, 1), uBlock(map, 1), uTwoLevel(map, 1);
  ConjugateGradientResult point, block;
  double pointTime = 0, blockTime = 0;
  if (solveOptions.oneLevel)
  {
    t0 = now();
    point = conjugateGradient(op, &pointJacobi, b, uPoint, tolerance, 20000);
    pointTime = seconds(t0, now());
    t0 = now();
    block = conjugateGradient(op, traceBlockJacobi.get(), b, uBlock, tolerance, 20000);
    blockTime = seconds(t0, now());
  }
  if (solveOptions.multiplicativeSchwarz)
  {
    t0 = now();
    int cyclesBroken = 0, laggedFaces = 0;
    std::vector<int> fluxOwner;
    std::vector<int> component;
    double laggedWeightFraction = 0;
    const std::vector<int> upwind = op.upwindCellOrder(&cyclesBroken, &laggedFaces, &fluxOwner, nullptr, 0.0, &component,
                                                       solveOptions.weightedCycleBreaking, &laggedWeightFraction);
    if (rank == 0) std::cout << "  upwind order: " << cyclesBroken << " cycle breaks, " << laggedFaces << " lagged faces, "
                             << laggedWeightFraction << " of the coupling weight lagged ("
                             << (solveOptions.weightedCycleBreaking ? "weighted" : "count") << " cycle breaking)\n";
    {
      std::map<int,int> sizes;
      for (int c : component) sizes[c]++;
      std::map<int,int> histogram; // component size -> count
      for (const auto &entry : sizes) histogram[entry.second]++;
      if (rank == 0)
      {
        std::cout << "  strongly connected components of the face graph: " << sizes.size() << "; sizes (size x count):";
        for (const auto &entry : histogram) std::cout << " " << entry.first << "x" << entry.second;
        std::cout << "\n";
      }
    }
    const double orderTime = seconds(t0, now());
    t0 = now();
    Teuchos::RCP<ElementMultiplicativeSchwarz> schwarz;
    if (!solveOptions.sweepOnly) schwarz = op.elementMultiplicativeSchwarz();
    const double schwarzSetupTime = seconds(t0, now());
    std::vector<int> cellOrder(upwind.size()), randomOrder(upwind.size());
    for (size_t i=0; i<cellOrder.size(); i++) cellOrder[i] = randomOrder[i] = int(i);
    std::mt19937 generator(12345);
    std::shuffle(randomOrder.begin(), randomOrder.end(), generator);
    if (rank == 0)
      std::cout << "checkMatrixFreeOperator: element Schwarz, one level (setup " << schwarzSetupTime << " s; upwind order "
                << orderTime << " s, " << cyclesBroken << " cycle breaks lagging " << laggedFaces << " faces):\n";
    {
      // the range of the cell averages of beta_k (k: x, t, u_x, u_y), which orients the faces
      std::vector<double> lo, hi;
      for (GlobalIndexType cellID : op.cells())
      {
        std::vector<double> beta = local->testDerivativeCoefficientAverages(cellID);
        if (lo.empty()) { lo.assign(beta.size(), 1e300); hi.assign(beta.size(), -1e300); }
        for (size_t k=0; k<beta.size(); k++) { lo[k] = std::min(lo[k], -beta[k]); hi[k] = std::max(hi[k], -beta[k]); }
      }
      if (rank == 0)
      {
        std::cout << "  cell-average beta_k ranges:";
        for (size_t k=0; k<lo.size(); k++) std::cout << " [" << lo[k] << ", " << hi[k] << "]";
        std::cout << "\n";
      }
    }
    struct Variant { std::string name; bool additive; const std::vector<int> *order; };
    const std::vector<Variant> variants = {{"additive", true, &cellOrder}, {"multiplicative, cell-ID order", false, &cellOrder},
                                           {"multiplicative, random order", false, &randomOrder},
                                           {"multiplicative, upwind order", false, &upwind}};
    auto runVariants = [&](const std::string &blocks) {
      for (const Variant &variant : variants)
      {
        schwarz->setAdditive(variant.additive);
        schwarz->setOrder(*variant.order);
        MV u(map, 1);
        t0 = now();
        ConjugateGradientResult result = conjugateGradient(op, schwarz.get(), b, u, 1e-10, 20000);
        const double time = seconds(t0, now());
        if (rank == 0)
          std::cout << "  " << blocks << ", " << variant.name << ": " << result.iterations << " iterations, kappa ~ " << result.conditionNumber()
                    << " (lambda in [" << result.lambdaMin << ", " << result.lambdaMax << "]), " << time << " s\n";
      }
    };
    if (!solveOptions.sweepOnly)
    {
      runVariants("element blocks");
      schwarz = Teuchos::null;
      t0 = now();
      schwarz = op.elementMultiplicativeSchwarz(&fluxOwner);
      const double ownerSetupTime = seconds(t0, now());
      if (rank == 0) std::cout << "  owner blocks (fields + outflow fluxes, non-overlapping; setup " << ownerSetupTime << " s):\n";
      runVariants("owner blocks");
    }
    schwarz = Teuchos::null;
    // the characteristic faces: a second ordering, with those faces out of the split
    std::vector<int> characteristicFace, fluxOwnerC;
    int cyclesC = 0, laggedC = 0;
    const std::vector<int> upwindC = op.upwindCellOrder(&cyclesC, &laggedC, &fluxOwnerC, &characteristicFace, solveOptions.characteristicTolerance);
    {
      int count = 0;
      for (int face : characteristicFace) if (face >= 0) count++;
      if (rank == 0) std::cout << "  characteristic faces (|beta . n| <= " << solveOptions.characteristicTolerance << " max |beta|): "
                               << count << " flux dofs; " << cyclesC << " cycle breaks lagging " << laggedC << " faces without them\n";
    }
    Teuchos::RCP<TOperator<double>> sweep;
    struct SweepVariant { std::string name; int kind; };
    const std::vector<SweepVariant> sweepVariants = {{"transport sweep P = R^{-1} W^{-1} R^{-T}", 0},
                                                     {"sweep without characteristic faces + their face blocks, additive", 1},
                                                     {"sweep without characteristic faces + their face blocks, symmetric multiplicative", 2},
                                                     {"block sweep over the strongly connected components (no lagging)", 3},
                                                     {"block sweep, cells merged across mixed-sign faces", 4}};
    int mergedFaces = 0, largestMerged = 0;
    const std::vector<int> mixedBlocks = op.mixedFaceBlocks(upwind, solveOptions.mixedFaceTolerance, &mergedFaces, &largestMerged);
    if (rank == 0) std::cout << "  mixed-sign faces (tolerance " << solveOptions.mixedFaceTolerance << "): " << mergedFaces
                             << " merged; largest block " << largestMerged << " cells\n";
    int largestComponent = 0;
    {
      std::map<int,int> sizes;
      for (int c : component) largestComponent = std::max(largestComponent, ++sizes[c]);
    }
    for (const SweepVariant &variant : sweepVariants)
    {
      if ((variant.kind == 4) && (largestMerged > solveOptions.maxSweepBlockCells))
      {
        if (rank == 0) std::cout << "  " << variant.name << ": skipped (largest block " << largestMerged << " cells)\n";
        continue;
      }
      if ((variant.kind == 3) && (largestComponent > solveOptions.maxSweepBlockCells))
      {
        if (rank == 0) std::cout << "  " << variant.name << ": skipped (largest component " << largestComponent << " cells)\n";
        continue;
      }
      if ((variant.kind == 1 || variant.kind == 2) && (cyclesBroken > 0 || characteristicFace.empty())) continue; // (only informative without fields)
      t0 = now();
      Teuchos::RCP<TOperator<double>> candidate = (variant.kind == 0) ? op.transportSweep(upwind, fluxOwner)
                                                : (variant.kind == 3) ? op.transportSweep(upwind, fluxOwner, nullptr, false, &component)
                                                : (variant.kind == 4) ? op.transportSweep(upwind, fluxOwner, nullptr, false, &mixedBlocks)
                                                                      : op.transportSweep(upwindC, fluxOwnerC, &characteristicFace, variant.kind == 2);
      const double sweepSetupTime = seconds(t0, now());
      MV u(map, 1);
      t0 = now();
      ConjugateGradientResult result = conjugateGradient(op, candidate.get(), b, u, 1e-10, 20000);
      const double time = seconds(t0, now());
      if (rank == 0)
        std::cout << "  " << variant.name << ": " << result.iterations << " iterations, kappa ~ " << result.conditionNumber()
                  << " (lambda in [" << result.lambdaMin << ", " << result.lambdaMax << "]), " << time << " s (setup " << sweepSetupTime << " s)\n";
      if (variant.kind == solveOptions.sweepDiagnoseVariant) sweep = candidate;
    }
    if (solveOptions.sweepDiagnose && !sweep.is_null())
    {
      // power iteration x <- P S x for the top eigenvector (the mode where Q dominates R^T W R)
      MV x(map, 1), Sx(map, 1), PSx(map, 1);
      x.randomize();
      double lambda = 0;
      for (int it=0; it<60; it++)
      {
        const double norm = x.getVector(0)->norm2();
        x.scale(1.0 / norm);
        op.apply(x, Sx);
        sweep->apply(Sx, PSx);
        Teuchos::Array<double> dots(1);
        // Rayleigh quotient in the S inner product: (Sx . P S x) / (x . S x)
        PSx.dot(Sx, dots());
        Teuchos::Array<double> xSx(1);
        x.dot(Sx, xSx());
        lambda = dots[0] / xSx[0];
        Tpetra::deep_copy(x, PSx); // (MultiVector assignment would alias)
      }
      x.scale(1.0 / x.getVector(0)->norm2());
      describeMode(x, mesh, local, op, map, "top eigenvector of P S (Rayleigh quotient " + std::to_string(lambda) + ")", rank);
    }
  }
  if (solveOptions.txSweep)
  {
    // the t-x-only sweep: the upwind graph from the t and x faces (acyclic: beta_t = 1, beta_x = v_x(u) with u_x = 0 a
    // vertex); the velocity faces' traces are left out of the sweep and preconditioned by their face blocks
    const int dim = mesh->getDimension(), spaceDim = form->spaceDim();
    std::vector<bool> directions(dim, false);
    for (int d=0; d<=spaceDim; d++) directions[d] = true; // x_1..x_s, t
    std::vector<int> characteristicFace, fluxOwnerTx;
    int breaks = 0, lagged = 0;
    t0 = now();
    const std::vector<int> orderTx = op.upwindCellOrder(&breaks, &lagged, &fluxOwnerTx, &characteristicFace, 0.0, nullptr, false, nullptr, &directions);
    int faceDofs = 0;
    for (int face : characteristicFace) if (face >= 0) faceDofs++;
    if (rank == 0)
      std::cout << "checkMatrixFreeOperator: t-x-only sweep (" << breaks << " cycle breaks, " << lagged << " lagged faces; "
                << faceDofs << " velocity-face flux dofs in face blocks; order " << seconds(t0, now()) << " s):\n";
    // the frozen-coefficient operator: the acceleration terms (test derivatives in the velocity directions) dropped
    auto localFrozen = Teuchos::rcp(new BoxCellDPGOperator(form->vlasovBF(), ip, mesh, quadratureEnrichment));
    std::vector<int> velocityDirections;
    for (int d=spaceDim+1; d<dim; d++) velocityDirections.push_back(d);
    localFrozen->setDroppedTestDirections(velocityDirections);
    MatrixFreeDPGOperator opFrozen(mesh, localFrozen, map, std::set<GlobalIndexType>(dirichletIndices.begin(), dirichletIndices.end()));
    for (bool frozen : {false, true})
      for (bool multiplicative : {false, true})
      {
        t0 = now();
        Teuchos::RCP<TOperator<double>> P = frozen ? opFrozen.transportSweep(orderTx, fluxOwnerTx, &characteristicFace, multiplicative, nullptr, &op)
                                                   : op.transportSweep(orderTx, fluxOwnerTx, &characteristicFace, multiplicative);
        const double setupTime = seconds(t0, now());
        MV u(map, 1);
        t0 = now();
        ConjugateGradientResult result = conjugateGradient(op, P.get(), b, u, 1e-10, 20000);
        const double time = seconds(t0, now());
        if (rank == 0)
          std::cout << "  t-x sweep, " << (frozen ? "fields frozen at zero in P" : "actual fields") << ", velocity-face blocks "
                    << (multiplicative ? "symmetric multiplicative" : "additive") << ": " << result.iterations << " iterations, kappa ~ "
                    << result.conditionNumber() << " (lambda in [" << result.lambdaMin << ", " << result.lambdaMax << "]), " << time
                    << " s (setup " << setupTime << " s)\n";
      }
  }
  ConjugateGradientResult twoLevelResult;
  double twoLevelTime = 0;
  if (!twoLevel.is_null())
  {
    t0 = now();
    twoLevelResult = conjugateGradient(op, twoLevel->preconditioner().get(), b, uTwoLevel, tolerance, 20000);
    twoLevelTime = seconds(t0, now());
  }
  if (rank == 0)
  {
    std::cout << "checkMatrixFreeOperator: " << map->getGlobalNumElements() << " dofs (" << dirichletIndices.size() << " Dirichlet), "
              << mesh->numActiveElements() << " cells; PCG to relative residual " << tolerance << (solveOptions.warmStart ? " of the warm start's residual" : "") << " (right-hand side " << rhsTime << " s):\n";
    if (solveOptions.oneLevel)
      std::cout << "  point Jacobi:       " << point.iterations << " iterations, kappa ~ " << point.conditionNumber()
              << " (lambda in [" << point.lambdaMin << ", " << point.lambdaMax << "]), " << pointTime << " s (setup " << pointSetupTime << " s)\n"
              << "  trace-block Jacobi: " << block.iterations << " iterations, kappa ~ " << block.conditionNumber()
              << " (lambda in [" << block.lambdaMin << ", " << block.lambdaMax << "]), " << blockTime << " s (setup " << blockSetupTime << " s)\n";
    if (!twoLevel.is_null())
    {
      std::cout << "  two-level (Chebyshev degree " << solveOptions.twoLevel.chebyshevDegree << ", eigenvalue ratio "
                << solveOptions.twoLevel.eigenRatio << ", "
                << (solveOptions.twoLevel.transportSweep ? "transport sweep" : (solveOptions.twoLevel.elementSchwarz ? "element Schwarz" : (solveOptions.twoLevel.traceBlockDiagonal ? "trace-block" : "point")))
                << " diagonal, lambda_max " << twoLevel->lambdaMax() << "; Galerkin coarse, " << twoLevel->coarseDofCount() << " coarse dofs, "
                << twoLevel->coarseLevelCount() << " coarse level(s)" << ((twoLevel->coarseLevelCount() > 1) ? " by GMG" : ", exact") << "): "
                << twoLevelResult.iterations << " iterations, kappa ~ " << twoLevelResult.conditionNumber() << " (lambda in ["
                << twoLevelResult.lambdaMin << ", " << twoLevelResult.lambdaMax << "]), " << twoLevelTime << " s (setup " << twoLevelSetupTime << " s:";
      for (const auto &entry : twoLevel->setupTimes()) std::cout << " " << entry.first << " " << entry.second;
      std::cout << ")\n";
    }
  }
  if (!twoLevel.is_null() && solveOptions.compareSmoothers)
  {
    twoLevel = Teuchos::null; // (release the first hierarchy's memory)
    t0 = now();
    auto opPtr = Teuchos::rcp(new MatrixFreeDPGOperator(mesh, local, map, std::set<GlobalIndexType>(dirichletIndices.begin(), dirichletIndices.end())));
    std::vector<MeshPtr> coarseMeshes = solveOptions.coarseGMG ? std::vector<MeshPtr>(meshes.begin(), meshes.end() - 1)
                                                               : std::vector<MeshPtr>{meshes[meshes.size() - 2]};
    MatrixFreeDPGTwoLevel::Options otherOptions = solveOptions.twoLevel;
    otherOptions.weightedCycleBreaking = solveOptions.weightedCycleBreaking;
    otherOptions.mixedFaceTolerance = solveOptions.smootherMixedFaceTolerance;
    const bool otherIsSweep = !solveOptions.twoLevel.transportSweep;
    otherOptions.transportSweep = otherIsSweep;
    otherOptions.elementSchwarz = !otherIsSweep;
    auto other = Teuchos::rcp(new MatrixFreeDPGTwoLevel(opPtr, vlasovSolution, coarseMeshes, otherOptions));
    const double otherSetupTime = seconds(t0, now());
    MV u(map, 1);
    t0 = now();
    ConjugateGradientResult result = conjugateGradient(op, other->preconditioner().get(), b, u, 1e-10, 20000);
    const double time = seconds(t0, now());
    if (rank == 0)
      std::cout << "  two-level, other smoother (Chebyshev degree " << otherOptions.chebyshevDegree << ", "
                << (otherIsSweep ? "transport sweep" : "element Schwarz") << " diagonal, lambda_max " << other->lambdaMax() << "; "
                << other->coarseLevelCount() << " coarse level(s)): " << result.iterations << " iterations, kappa ~ " << result.conditionNumber()
                << " (lambda in [" << result.lambdaMin << ", " << result.lambdaMax << "]), " << time << " s (setup " << otherSetupTime << " s)\n";
  }
  if (!solveOptions.smootherVariants.empty() && (meshes.size() >= 2))
  {
    twoLevel = Teuchos::null;
    std::stringstream list(solveOptions.smootherVariants);
    std::string entry;
    while (std::getline(list, entry, ','))
    {
      std::stringstream fields(entry);
      std::string kind, degree, ratio;
      std::getline(fields, kind, ':'); std::getline(fields, degree, ':'); std::getline(fields, ratio, ':');
      MatrixFreeDPGTwoLevel::Options variant = solveOptions.twoLevel;
      variant.weightedCycleBreaking = solveOptions.weightedCycleBreaking;
      variant.mixedFaceTolerance = solveOptions.smootherMixedFaceTolerance;
      variant.transportSweep = (kind == "sweep");
      variant.elementSchwarz = (kind == "es");
      if (!degree.empty()) variant.chebyshevDegree = std::stoi(degree);
      if (!ratio.empty()) variant.eigenRatio = std::stod(ratio);
      t0 = now();
      auto opPtr = Teuchos::rcp(new MatrixFreeDPGOperator(mesh, local, map, std::set<GlobalIndexType>(dirichletIndices.begin(), dirichletIndices.end())));
      std::vector<MeshPtr> coarseMeshes = solveOptions.coarseGMG ? std::vector<MeshPtr>(meshes.begin(), meshes.end() - 1)
                                                                 : std::vector<MeshPtr>{meshes[meshes.size() - 2]};
      auto mg = Teuchos::rcp(new MatrixFreeDPGTwoLevel(opPtr, vlasovSolution, coarseMeshes, variant));
      const double setupTime = seconds(t0, now());
      MV u(map, 1);
      t0 = now();
      ConjugateGradientResult result = conjugateGradient(op, mg->preconditioner().get(), b, u, tolerance, 20000);
      const double time = seconds(t0, now());
      if (rank == 0)
        std::cout << "  multigrid variant " << entry << " (lambda_max " << mg->lambdaMax() << ", Chebyshev interval ["
                  << mg->lambdaMax() / variant.eigenRatio << ", " << mg->lambdaMax() << "], " << mg->coarseLevelCount() << " coarse level(s)): "
                  << result.iterations << " iterations, kappa ~ " << result.conditionNumber() << " (lambda in [" << result.lambdaMin
                  << ", " << result.lambdaMax << "]), " << time << " s (setup " << setupTime << " s)\n";
      if (rank == 0)
      {
        std::cout << "    setup of " << entry << " (s):";
        for (const auto &part : mg->setupTimes()) std::cout << " " << part.first << " " << part.second << ";";
        std::cout << "\n";
      }
      if (solveOptions.slowModeDiagnose)
      {
        // power iteration on the error propagator E = I - M^{-1} S: its dominant mode is the slowest error mode
        MV x(map, 1), Sx(map, 1), MSx(map, 1);
        x.randomize();
        {
          auto view = x.getLocalViewHost(Tpetra::Access::ReadWrite);
          for (GlobalIndexType dof : dirichletIndices) view(map->getLocalElement(dof), 0) = 0.0;
        }
        double factor = 0;
        for (int it=0; it<30; it++)
        {
          x.scale(1.0 / x.getVector(0)->norm2());
          op.apply(x, Sx);
          mg->preconditioner()->apply(Sx, MSx);
          x.update(-1.0, MSx, 1.0); // x <- (I - M^{-1} S) x
          factor = x.getVector(0)->norm2();
        }
        if (rank == 0) std::cout << "  slowest error mode of variant " << entry << ": reduction per V-cycle ~ " << factor << "\n";
        describeMode(x, mesh, local, op, map, "slowest error mode (" + entry + ")", rank);
      }
    }
  }
  if (compareAssembled)
  {
    SolutionPtr direct = Solution::solution(form->vlasovBF(), mesh, vlasovSolution->bc(), vlasovSolution->rhs(), ip);
    direct->setCubatureEnrichmentDegree(enrichment);
    t0 = now();
    direct->solve();
    const double directTime = seconds(t0, now());
    TVectorPtr<double> uDirect = direct->getLHSVector();
    MV difference(uBlock, Teuchos::Copy);
    difference.update(-1.0, *uDirect, 1.0);
    const double solveError = difference.getVector(0)->normInf() / uDirect->getVector(0)->normInf();
    if (rank == 0)
      std::cout << "  direct solve (assembly included) " << directTime << " s; |u_PCG - u_direct| / |u_direct| = " << solveError << "\n";
  }
}

Teuchos::RCP<VlasovSpaceTimeFormulation> getFormulation1D1T2V(const double c,
                                                              const double  x0, const double  xWidth,
                                                              const double  t0, const double  tWidth,
                                                              const std::vector<double> &velocitySpaceVertices_x,
                                                              const std::vector<double> &velocitySpaceVertices_y,
                                                              const int xElements,  const int tElements,
                                                              double q, double eps0, double m,
                                                              const int H1Order, const int delta_k,
                                                              const RelativisticVlasovSpaceTimeFormulation::TestSpaceInnerProduct testIP,
                                                              const double L2WeightGraph,
                                                              const bool usePeriodicBCs, const bool useSerendipity,
                                                              const bool useGradedSpatialMesh,
                                                              const int numUniformRefinements,
                                                              const double L2WeightGraphMeshScale,
                                                              const std::vector<double> &L2WeightGraphDirectionScales,
                                                              const double L2WeightGraphTransportScale,
                                                              const std::vector<double> &L2WeightGraphAccelerationBounds,
                                                              const bool separableGraphTestNorm = false,
                                                              const int numSpatialRefinements = 0,
                                                              const double L2WeightGraphConstantModeRatio = 1.0,
                                                              const bool fullTensorTestBasis = false,
                                                              const double outflowFaceTheta = 0.0,
                                                              const bool L2WeightGraphInheritFromBaseMesh = false,
                                                              const int L2WeightGraphInheritTimeElements = -1)
{
  Teuchos::RCP<ConfigurationSpaceFormulationMaxwell1D2V> configForm = Teuchos::rcp(new ConfigurationSpaceFormulationMaxwell1D2V(q, eps0) );
  
  MeshTopologyPtr spatialMeshTopo;
  if (useGradedSpatialMesh)
  {
    spatialMeshTopo = MeshFactory::geometricGradedIntervalMeshTopology(x0, x0+xWidth, xElements);
    if (numSpatialRefinements > 0)
    {
      // bisect every element of the graded mesh numSpatialRefinements times (same grading ratios, h_min halved each time)
      std::set<double> vertexSet {x0, x0+xWidth};
      double right = x0 + xWidth;
      for (int i=2; i<=xElements; i++) { right = (x0 + right) / 2.0; vertexSet.insert(right); } // as geometricGradedIntervalMeshTopology
      std::vector<double> vertices(vertexSet.begin(), vertexSet.end());
      for (int r=0; r<numSpatialRefinements; r++)
      {
        std::vector<double> refined;
        for (int i=0; i+1<(int)vertices.size(); i++) { refined.push_back(vertices[i]); refined.push_back((vertices[i] + vertices[i+1]) / 2.0); }
        refined.push_back(vertices.back());
        vertices = refined;
      }
      spatialMeshTopo = MeshFactory::intervalMeshTopology(vertices);
    }
  }
  else
  {
    spatialMeshTopo = MeshFactory::intervalMeshTopology(x0, x0+xWidth, xElements << std::max(0, numSpatialRefinements), usePeriodicBCs);
  }
  
  std::vector<double> temporalVertices(tElements + 1);
  for (int i=0; i<=tElements; i++)
  {
    const double t = double(i) / double(tElements) * tWidth + t0;
    temporalVertices[i] = t;
  }
  
  std::vector<double> velocitySpaceVertices_z; // empty -- 1D2V
  
  Teuchos::RCP<VlasovSpaceTimeFormulation> form;
  
  EBasisFamily basisFamily = useSerendipity ? BASIS_FAMILY_SERENDIPITY : BASIS_FAMILY_HIERARCHICAL;

  // inherited weight: the transport-scale weight (and separable scales) of each cell are those of its base-mesh cell
  // (the mesh before numUniformRefinements), so the test norm does not change under the uniform refinements.  With
  // L2WeightGraphInheritTimeElements > 0, the reference grid in t has that many elements over the slab instead of
  // tElements (for refining t alone below the base mesh; nextTimeSlab gives later slabs their own temporal vertices).
  std::vector<std::vector<double>> referenceVertices;
  if (L2WeightGraphInheritFromBaseMesh)
  {
    std::set<double> xs;
    for (IndexType v=0; v<spatialMeshTopo->getEntityCount(0); v++) xs.insert(spatialMeshTopo->getVertex(v)[0]);
    std::vector<double> referenceTemporalVertices = temporalVertices;
    if (L2WeightGraphInheritTimeElements > 0)
    {
      TEUCHOS_TEST_FOR_EXCEPTION(tElements % L2WeightGraphInheritTimeElements != 0, std::invalid_argument,
                                 "L2WeightGraphInheritTimeElements must divide tElements");
      referenceTemporalVertices.resize(L2WeightGraphInheritTimeElements + 1);
      for (int i=0; i<=L2WeightGraphInheritTimeElements; i++)
        referenceTemporalVertices[i] = temporalVertices[i * (tElements / L2WeightGraphInheritTimeElements)];
    }
    referenceVertices = {std::vector<double>(xs.begin(), xs.end()), referenceTemporalVertices, velocitySpaceVertices_x, velocitySpaceVertices_y};
  }

  form = Teuchos::rcp(new RelativisticVlasovSpaceTimeFormulation(c, q, m, configForm, spatialMeshTopo,
                                                                 temporalVertices,
                                                                 velocitySpaceVertices_x,
                                                                 velocitySpaceVertices_y,
                                                                 velocitySpaceVertices_z,
                                                                 H1Order, delta_k,
                                                                 numUniformRefinements,
                                                                 testIP,
                                                                 L2WeightGraph,
                                                                 basisFamily,
                                                                 0,
                                                                 gEnforcePositivity,
                                                                 L2WeightGraphMeshScale,
                                                                 L2WeightGraphDirectionScales,
                                                                 L2WeightGraphTransportScale,
                                                                 L2WeightGraphAccelerationBounds, separableGraphTestNorm,
                                                                 L2WeightGraphConstantModeRatio,
                                                                 fullTensorTestBasis, outflowFaceTheta, referenceVertices));
  if (gEnforcePositivity)
  {
    form->setProximalGalerkinParameters(gProximalGalerkinAlpha0, gProximalGalerkinAlphaMultiplier);
  }
  
  return form;
}

std::vector<std::pair<std::pair<FunctionPtr,FunctionPtr>,int> > bcFunctions(Teuchos::RCP<VlasovSpaceTimeFormulation> form, FunctionPtr f_leftInflow)
{
  std::vector<std::pair<std::pair<FunctionPtr,FunctionPtr>,int> > functions;
  
  auto inflowTag = form->tagVlasovSpatialInflow();
  
  FunctionPtr sgn = Function::sideParity();
  FunctionPtr n = Function::normal();
  FunctionPtr n_x = n->spatialComponent(1); // 1-based
  FunctionPtr vx = form->v_i(0);
  
  FunctionPtr tn_leftInflowExact = f_leftInflow * vx; //  * sgn * n_x are also in there, but those are trivially resolved.
            
  const bool weightFluxesBySideParity = false;
  FunctionPtr tn_soln = Function::solution(form->t_n_hat(), form->vlasovSolutionPreviousSubstep(), weightFluxesBySideParity);
  functions.push_back({{tn_leftInflowExact, tn_soln},inflowTag});
  return functions;
}

// Box-mesh adaptivity settings (set in main from the command line; see --useBoxMesh)
static bool   s_boxAnisotropicAdaptivity = false; // choose refinement directions per cell
static double s_boxAnisotropyThreshold   = 0.5;   // see BoxGDA::anisotropicRefinementMasks()
static bool   s_hpAdaptivity             = false; // h until a minimum width, then p (BoxGDA::hpRefinements())
static std::vector<double> s_hpMinWidths;         // per direction (x, t, u_x, u_z), computational units
static int    s_hpMaxH1Order             = 0;
static bool   s_anisotropicP             = false; // with hp: raise orders only in the chosen directions
static bool   s_resolvingBoundaryData    = false; // inside refineForBC(): directions there are fixed (tangential), not chosen

//! With --hpAdaptivity: the cells that refinement in the directions chosen by masksForCells could no longer change (at
//! the minimum width in those directions and the maximum order), so that marking passes over them.  Collective.
static std::set<GlobalIndexType> hpSaturatedCells(MeshPtr mesh, std::function<std::map<GlobalIndexType,unsigned>(const std::vector<GlobalIndexType> &)> masksForCells)
{
  const std::set<GlobalIndexType> activeCells = mesh->getActiveCellIDsGlobal(); // (returned by value: keep one copy)
  const std::vector<GlobalIndexType> cells(activeCells.begin(), activeCells.end());
  std::set<GlobalIndexType> saturated = BoxGDA::hpSaturatedCells(mesh, masksForCells(cells), s_hpMinWidths, s_hpMaxH1Order, s_anisotropicP);
  if ((mesh->Comm()->getRank() == 0) && !saturated.empty())
  {
    std::cout << "hp: " << saturated.size() << " of " << cells.size() << " cells at the minimum width and the maximum order; not marked\n";
  }
  return saturated;
}

//! Applies refinement directions chosen for marked cells: as hp-refinements with --hpAdaptivity, else as bisections.
static void refineInDirections(MeshPtr mesh, const std::map<GlobalIndexType,unsigned> &masks)
{
  if (!s_hpAdaptivity)
  {
    mesh->hRefine(masks, false);
    return;
  }
  BoxGDA::HPRefinements refinements = BoxGDA::hpRefinements(mesh, masks, s_hpMinWidths, s_hpMaxH1Order, s_anisotropicP);
  if (mesh->Comm()->getRank() == 0)
  {
    // the directions in which each cell is raised: all four for isotropic raises; per direction otherwise
    std::map<GlobalIndexType,unsigned> raisedDirections;
    for (const auto &entry : refinements.pIncrements) raisedDirections[entry.first] = 15u;
    for (const auto &[cellID, increment] : refinements.pIncrementsInDirections)
    {
      unsigned directions = 0;
      for (int k=0; k<int(increment.size()); k++) if (increment[k] > 0) directions |= (1u << k);
      raisedDirections[cellID] |= directions;
    }
    int bisectedOnly = 0, raisedOnly = 0, both = 0, haloRaised = 0;
    for (const auto &[cellID, mask] : masks)
    {
      const bool bisected = (refinements.hMasks.find(cellID) != refinements.hMasks.end());
      const bool raised = (raisedDirections.find(cellID) != raisedDirections.end());
      if (bisected && raised) both++;
      else if (bisected) bisectedOnly++;
      else if (raised) raisedOnly++;
    }
    for (const auto &entry : raisedDirections) if (masks.find(entry.first) == masks.end()) haloRaised++;
    const int unchanged = int(masks.size()) - bisectedOnly - raisedOnly - both;
    std::cout << "hp: of " << masks.size() << " marked cells, " << bisectedOnly << " bisected, " << raisedOnly << " raised in order, "
              << both << " bisected in some directions and raised in others, " << unchanged
              << " at the minimum width and the maximum order; " << haloRaised << " other cells raised to keep neighbors' orders within one\n";
    // For the marked cells raised in order (not bisected): the directions the indicator chose for them (each direction
    // whose indicator is at least --boxAnisotropyThreshold times the largest), and, with --anisotropicP, the directions
    // actually raised (the chosen ones below the maximum order).
    if (((raisedOnly + both) > 0) && !s_resolvingBoundaryData)
    {
      std::vector<int> cellsWantingCount(5, 0), cellsWantingDirection(4, 0), cellsRaisedCount(5, 0), cellsRaisedDirection(4, 0);
      for (const auto &[cellID, directions] : raisedDirections)
      {
        auto maskEntry = masks.find(cellID);
        if (maskEntry == masks.end()) continue;
        const unsigned mask = maskEntry->second & ~(refinements.hMasks.count(cellID) ? refinements.hMasks.at(cellID) : 0u);
        int wanted = 0, raised = 0;
        for (int k=0; k<4; k++)
        {
          if (mask & (1u << k)) { wanted++; cellsWantingDirection[k]++; }
          if (directions & (1u << k)) { raised++; cellsRaisedDirection[k]++; }
        }
        cellsWantingCount[std::min(wanted, 4)]++;
        cellsRaisedCount[std::min(raised, 4)]++;
      }
      // (cells raised; cells wanting one, two, three, four directions; cells wanting x, t, u_x, u_z)
      std::cout << "hp-p-directions: raised=" << (raisedOnly + both) << " one=" << cellsWantingCount[1] << " two=" << cellsWantingCount[2]
                << " three=" << cellsWantingCount[3] << " four=" << cellsWantingCount[4] << " x=" << cellsWantingDirection[0]
                << " t=" << cellsWantingDirection[1] << " u_x=" << cellsWantingDirection[2] << " u_z=" << cellsWantingDirection[3] << "\n";
      if (s_anisotropicP)
      {
        std::cout << "hp-p-raised-directions: raised=" << (raisedOnly + both) << " one=" << cellsRaisedCount[1] << " two=" << cellsRaisedCount[2]
                  << " three=" << cellsRaisedCount[3] << " four=" << cellsRaisedCount[4] << " x=" << cellsRaisedDirection[0]
                  << " t=" << cellsRaisedDirection[1] << " u_x=" << cellsRaisedDirection[2] << " u_z=" << cellsRaisedDirection[3] << "\n";
      }
    }
  }
  BoxGDA::hpRefine(mesh, refinements, false);
}

void refineForBC(SolutionPtr soln, VarPtr bcVar, std::vector<std::pair<std::pair<FunctionPtr,FunctionPtr>,int> > &bcFunctionsToResolve,
                 int maxElements, double bcResolutionTolerance)
{
  MeshPtr mesh = soln->mesh();
  int rank = mesh->Comm()->getRank();
  int H1Order = mesh->globalDofAssignment()->getInitialH1Order()[0];
  
  for (auto bcPair : bcFunctionsToResolve)
  {
    FunctionPtr bcFxnExact = bcPair.first.first;
    FunctionPtr bcFxnSoln  = bcPair.first.second;
    int bcTag = bcPair.second;
    
    const std::string & tagName = DIRICHLET_SET_TAG_NAME;
    FunctionPtr bcRestriction = Function::meshSideSetCharacteristic(tagName, bcTag);
    
    // project onto soln:
    std::map<int,FunctionPtr> bcMap;
    bcMap[bcVar->ID()] = bcFxnExact;
    soln->projectOntoMesh(bcMap);
    
    FunctionPtr bc_err = bcFxnExact * bcRestriction - bcFxnSoln * bcRestriction;
    int quadratureEnrichment = 4;
    
    auto errorIndicator = ErrorIndicator::functionErrorIndicator<double>(mesh, bc_err, quadratureEnrichment);
    errorIndicator->measureError();
    
    double refinementThresholdForInitialData = 0.80;
    auto refStrategy = Teuchos::rcp(new TRefinementStrategy<double>(errorIndicator, refinementThresholdForInitialData));
    refStrategy->setMaxP(H1Order);
    if (s_boxAnisotropicAdaptivity)
    {
      // To resolve boundary data, bisect only in the directions tangential to the boundary side that carries it.
      refStrategy->setCellRefiner([mesh, tagName, bcTag](std::vector<GlobalIndexType> &cellIDs) {
        refineInDirections(mesh, BoxGDA::masksTangentialToTaggedSides(mesh, tagName, bcTag, cellIDs));
        return static_cast<int>(cellIDs.size());
      });
      if (s_hpAdaptivity)
      {
        refStrategy->setIneligibleCells([mesh, tagName, bcTag]() {
          return hpSaturatedCells(mesh, [&](const std::vector<GlobalIndexType> &cells) { return BoxGDA::masksTangentialToTaggedSides(mesh, tagName, bcTag, cells); });
        });
      }
    }
    
    double bc_norm = (bcFxnExact * bcRestriction)->l2norm(mesh, quadratureEnrichment);
    double relErr = bc_err->l2norm(mesh, quadratureEnrichment) / bc_norm;
    
    if (rank == 0)
    {
      std::cout << "L^2 norm of BC: " << bc_norm << std::endl;
    }
    
    FunctionPtr bcErrIndicator = Teuchos::rcp( new ErrorIndicatorFunction(errorIndicator) );
    
    int numBCRefinements = 0;
    int numElements = mesh->numActiveElements();
    
    s_resolvingBoundaryData = true;
    while ((relErr > bcResolutionTolerance) && (numElements < maxElements))
    {
      errorIndicator->measureError();
//      bcViz->exportSolution(soln, {cellIDFunction, bcFxnExact, bcFxnSoln * bcRestriction, bcFxnExact * bcRestriction, bc_err * bc_err, bcErrIndicator * bcRestriction}, {"cellID", "bcFxnExact (volume)", "bcFxnSoln", "bcFxnExact", "bcErr^2", "bcErrIndicator"}, numBCRefinements);
      
      if (rank==0)
      {
        std::cout << "After " << numBCRefinements << " refinements, phase space mesh has " << numElements << " elements and BC's relErr is " << relErr << ".\n";
      }
      numBCRefinements++;
      
      refStrategy->refine(rank==0);
      
      // project the BC onto the mesh again
      soln->projectOntoMesh(bcMap);
      
      bc_norm = (bcFxnExact * bcRestriction)->l2norm(mesh, quadratureEnrichment);
      relErr = bc_err->l2norm(mesh, quadratureEnrichment) / bc_norm;
      
      numElements = mesh->numActiveElements();
      
      if (rank==0) std::cout << "\n\n *************** BC refinement " << numBCRefinements << " complete *************** \n\n";
      
//        form->vlasovMesh()->getTopology()->baseMeshTopology()->printAllEntities();
    }
    s_resolvingBoundaryData = false;
    errorIndicator->measureError();
//    bcViz->exportSolution(soln, {cellIDFunction, bcFxnExact, bcFxnSoln * bcRestriction, bcFxnExact * bcRestriction, bc_err * bc_err, bcErrIndicator * bcRestriction}, {"cellID", "bcFxnExact (volume)", "bcFxnSoln", "bcFxnExact", "bcErr^2", "bcErrIndicator"}, numBCRefinements);
    if (rank==0)
    {
      std::cout << "After " << numBCRefinements << " refinements, phase space mesh has " << mesh->numActiveElements() << " elements and BC's relErr is " << relErr << ".\n";
//      std::cout << "Physical mesh has " << form->configurationSpaceMesh()->numActiveElements() << " elements.\n";
    }
  }
}

int main(int argc, char *argv[])
{
  Teuchos::GlobalMPISession mpiSession(&argc, &argv, NULL); // initialize MPI
  
  Kokkos::initialize(argc, argv); // initialize Kokkos
  
  Teuchos::CommandLineProcessor cmdp(false,true); // false: don't throw exceptions; true: do return errors for unrecognized options
  
  const int rank = mpiSession.getRank();
  
  {
    mpiSession.barrier();

    const double e                = 1.602176634e-19;                                          // electron's electric charge in Coulombs
    const double m_e              =  9.10938356e-31;                                          // m_e, mass of electron in kg
    
    const double permittivity     = 8.85418782e-12;                                           // permittivity of free space (epsilon_0)
    const double permeability     = 4 * M_PI * 1.e-7;                                         // permeability of free space (mu_0)
    const double D                = 0.01;
    const double c                = 2.997924580e8;
    double V                      = 1.e6; // gap voltage
    double J_initial = 1e10;
    
    double W                      = 1e4;                                                      // beam intensity in [eV] -- copied from cold diode problem; may want a different value, though Lau et al. seem to suggest the precise number does not matter too much.
    cmdp.setOption("W", &W, "beam intensity [eV]");
    
    cmdp.setOption("V", &V, "gap voltage [V]");
    
    cmdp.setOption("J", &J_initial, "current density [A/m^2] at inflow");
    
    bool useL2TestSpace = false; // otherwise, use graph norm with L2WeightGraph on the L^2 term.  In initial testing, this appears to lead to worse conditioning than the graph norm with a large weight on its L^2 term.
    cmdp.setOption("useL2TestNorm", "useGraphTestNorm", &useL2TestSpace);
    
    double L2WeightGraph    = 1e6; // this is much larger than our usual 1.0 factor, but it yields better conditioning for this problem, better fixed-point iteration convergence, and reduced non-physical f negativity.  It appears 1e6 is preferable in each of these regards to 1e4, the value we used for relativistic cold diode, though more careful testing might be warranted.
    cmdp.setOption("L2WeightGraph", &L2WeightGraph, "Weight for the L^2 part of the graph norm");
    double L2WeightGraphMeshScale = 0; // the transport part of the graph norm scales like (|beta|/h)^2, so on the graded spatial mesh a fixed weight that controls the large elements under-weights the small ones near the cathode (production-scl-graph4e2-x16 blew up there).
    cmdp.setOption("L2WeightGraphMeshScale", &L2WeightGraphMeshScale,
                   "If positive, the weight for the L^2 part of the graph norm on element K is max(L2WeightGraph, L2WeightGraphMeshScale / h_x(K)^2)");
    std::string L2WeightGraphDirectionScalesString = ""; // tensor-product alternative to L2WeightGraphMeshScale: a product of one-dimensional factors adds no tensor rank (matters for low-rank tensor solvers)
    cmdp.setOption("L2WeightGraphDirectionScales", &L2WeightGraphDirectionScalesString,
                   "Comma-separated scales s_d for the coordinates (x, t, u_x, u_y); if given, the weight for the L^2 part of the graph norm on element K is "
                   "L2WeightGraph * prod_d (1 + s_d / (L2WeightGraph h_d(K)^2)).  Omitted trailing scales are zero.  Exclusive with L2WeightGraphMeshScale.");
    double L2WeightGraphTransportScale = 0; // per-element transport scale, accounting for the element's velocity (slow velocity cells near the cathode need far less weight than 1/h_x^2) and for h_t
    cmdp.setOption("L2WeightGraphTransportScale", &L2WeightGraphTransportScale,
                   "If positive, the weight for the L^2 part of the graph norm on element K is "
                   "L2WeightGraph + C [ (v_x,max(K) / h_x)^2 + (1 / h_t)^2 + sum_u (a_u,max / h_u)^2 ], with v = u / gamma bounded over the element's "
                   "velocity box and a_u,max from L2WeightGraphAccelerationBounds.  Exclusive with the other L2WeightGraph scalings.");
    std::string L2WeightGraphAccelerationBoundsString = "";
    bool separableGraphTestNorm = false;
    double L2WeightGraphConstantModeRatio = 1.0;
    cmdp.setOption("L2WeightGraphConstantModeRatio", &L2WeightGraphConstantModeRatio,
                   "In (0, 1]; below 1, the graph norm's L^2 term alpha ||w||^2 becomes alpha ||w - mean_K w||^2 + ratio alpha |K| (mean_K w)^2 "
                   "on each cell K: the residual against a cell's constant (its charge balance) weighs about 1/ratio times as much, while "
                   "other test functions keep the weight alpha.  1 (default): unchanged.");
    cmdp.setOption("separableGraphTestNorm", "fullGraphTestNorm", &separableGraphTestNorm,
                   "Direction-separable graph norm: sum_d s_d(K)^2 |dw/dz_d|^2 (s = v_x,max(K), 1, acceleration bounds) instead of "
                   "|beta . grad w|^2 (no cross terms; exactly invertible element Grams).  Needs --L2WeightGraphAccelerationBounds.");
    cmdp.setOption("L2WeightGraphAccelerationBounds", &L2WeightGraphAccelerationBoundsString,
                   "Comma-separated bounds on |a| in the velocity directions (u_x, u_y), for L2WeightGraphTransportScale; omitted ones are zero.");
    
    // proper velocity domain, specified as fraction of speed of light:
    double beta0                = -0.995; // negative: electrons turned around by the magnetic field can return to the cathode
    double betaMax              = 0.995;
    double cScaleFactor         = 0.5; // velocity will be scaled by cScaleFactor * c.
    
    double minMagneticFluxRatio = 1.07; // A_min is the minimum magnetic flux; we set A_a = A_min * minMagneticFluxRatio.  Ratios above 1 are insulated.  1.07 is what Adam Darr told me to do to get something that flows halfway across the gap before reversing.
    bool usePeriodicBCs         = false;
    bool enforceQuasiNeutrality = false;
    bool useL2Trace             = true;
    bool useSerendipityBasis    = false;

    cmdp.setOption("ratio", &minMagneticFluxRatio, "magnetic flux ratio; values above 1 are insulated");

    cmdp.setOption("useL2Trace", "useH1Trace", &useL2Trace);
    cmdp.setOption("useSerendipityBasis", "useFullTensorBasis", &useSerendipityBasis);
    bool useFullTensorTestBasis = false;
    bool checkMatrixFreeOperator = false;
    int matrixFreeQuadratureEnrichment = 2;
    cmdp.setOption("checkMatrixFreeOperator", "noCheckMatrixFreeOperator", &checkMatrixFreeOperator,
                   "After the first slab's solve, compare the matrix-free Vlasov operator (sum-factorized B, fast-diagonalization "
                   "G^{-1}) with the assembled stiffness matrix.  Needs --separableGraphTestNorm --useFullTensorTestBasis.");
    int gmgSmootherApplications = 1;
    cmdp.setOption("gmgSmootherApplications", &gmgSmootherApplications,
                   "GMG (assembled) smoother applications before and after each coarse correction");
    MatrixFreeSolveOptions matrixFreeSolveOptions;
    cmdp.setOption("matrixFreeOneLevel", "noMatrixFreeOneLevel", &matrixFreeSolveOptions.oneLevel,
                   "With --checkMatrixFreeOperator: also run point and trace-block Jacobi PCG");
    cmdp.setOption("matrixFreeChebyshevDegree", &matrixFreeSolveOptions.twoLevel.chebyshevDegree, "Two-level matrix-free: Chebyshev smoother degree");
    cmdp.setOption("matrixFreeChebyshevEigenRatio", &matrixFreeSolveOptions.twoLevel.eigenRatio,
                   "Two-level matrix-free: Chebyshev interval [lambda_max / ratio, lambda_max]");
    cmdp.setOption("matrixFreeTraceBlockSmoother", "matrixFreePointSmoother", &matrixFreeSolveOptions.twoLevel.traceBlockDiagonal,
                   "Two-level matrix-free: Chebyshev with the trace-block or the point diagonal");
    cmdp.setOption("matrixFreeLanczosLambdaMax", "matrixFreePowerLambdaMax", &matrixFreeSolveOptions.twoLevel.lanczosLambdaMax,
                   "Two-level matrix-free: estimate the smoother's lambda_max by Lanczos (CG) or by power iteration");
    cmdp.setOption("matrixFreeLambdaMaxBoost", &matrixFreeSolveOptions.twoLevel.lambdaMaxBoost, "Two-level matrix-free: lambda_max estimate times this");
    cmdp.setOption("matrixFreeElementSchwarzSmoother", "matrixFreeDiagonalSmoother", &matrixFreeSolveOptions.twoLevel.elementSchwarz,
                   "Two-level matrix-free: Chebyshev with element-block additive Schwarz (fields and face fluxes of each element)");
    cmdp.setOption("matrixFreeSweepSmoother", "noMatrixFreeSweepSmoother", &matrixFreeSolveOptions.twoLevel.transportSweep,
                   "Matrix-free multigrid: Chebyshev with the transport sweep as its preconditioner (overrides the other smoother options)");
    cmdp.setOption("matrixFreeSmootherVariants", &matrixFreeSolveOptions.smootherVariants,
                   "Matrix-free multigrid: comma-separated smoother variants kind:degree:eigenRatio (kind: sweep or es), each run "
                   "with the same operator (e.g. sweep:4:20,sweep:4:120,sweep:8:120,es:4:20)");
    cmdp.setOption("matrixFreeSlowModeDiagnose", "noMatrixFreeSlowModeDiagnose", &matrixFreeSolveOptions.slowModeDiagnose,
                   "With --matrixFreeSmootherVariants: power iteration on the multigrid error propagator, and where its slowest mode lives");
    cmdp.setOption("matrixFreeDiagonalFit", &matrixFreeSolveOptions.diagonalFitPath,
                   "With --checkMatrixFreeOperator: write the exact diagonal and the dofs' tensor layout to this path, wait for "
                   "<path>.ready (lines 'name file', each file 'lid value' lines of a fitted diagonal), and run Jacobi PCG with each");
    cmdp.setOption("matrixFreeTxSweep", "noMatrixFreeTxSweep", &matrixFreeSolveOptions.txSweep,
                   "With --checkMatrixFreeOperator: one-level PCG with a t-x-only transport sweep (velocity-face traces as face "
                   "blocks), with the operator's coefficients and with the acceleration frozen at zero in the preconditioner");
    cmdp.setOption("matrixFreeCompareSmoothers", "noMatrixFreeCompareSmoothers", &matrixFreeSolveOptions.compareSmoothers,
                   "With the multigrid-preconditioned PCG: repeat it with the other smoother (transport sweep / element Schwarz)");
    cmdp.setOption("matrixFreeTwoLevel", "noMatrixFreeTwoLevel", &matrixFreeSolveOptions.twoLevelSolve,
                   "With --checkMatrixFreeOperator: run the multigrid-preconditioned PCG");
    cmdp.setOption("matrixFreeMultiplicativeSchwarz", "noMatrixFreeMultiplicativeSchwarz", &matrixFreeSolveOptions.multiplicativeSchwarz,
                   "With --checkMatrixFreeOperator: one-level PCG with element Schwarz, additive and symmetric multiplicative "
                   "(cell-ID, random and upwind orders)");
    cmdp.setOption("matrixFreeSweepDiagnose", "noMatrixFreeSweepDiagnose", &matrixFreeSolveOptions.sweepDiagnose,
                   "With --matrixFreeMultiplicativeSchwarz: power iteration for the top eigenvector of the sweep-preconditioned operator");
    cmdp.setOption("matrixFreeCharacteristicTolerance", &matrixFreeSolveOptions.characteristicTolerance,
                   "Transport sweep: faces with |beta . n| <= this times max |beta| are characteristic (face blocks, outside the sweep)");
    cmdp.setOption("matrixFreeSweepDiagnoseVariant", &matrixFreeSolveOptions.sweepDiagnoseVariant,
                   "--matrixFreeSweepDiagnose: 0 the plain sweep, 1 with additive characteristic face blocks, 2 multiplicative");
    cmdp.setOption("matrixFreeWeightedCycleBreaking", "matrixFreeCountCycleBreaking", &matrixFreeSolveOptions.weightedCycleBreaking,
                   "Transport sweep: on cycles, lag the weakest couplings |beta . n| / h_n (or the fewest faces)");
    cmdp.setOption("matrixFreeMixedFaceTolerance", &matrixFreeSolveOptions.mixedFaceTolerance,
                   "Merged-block sweep (the one-level comparison): merge cells across faces where beta . n changes sign (beyond this "
                   "times max |beta|)");
    cmdp.setOption("matrixFreeSmootherMixedFaceTolerance", &matrixFreeSolveOptions.smootherMixedFaceTolerance,
                   "The sweep smoother: if positive, merge cells across mixed-sign faces (as --matrixFreeMixedFaceTolerance); 0 (the "
                   "default) sweeps cells");
    cmdp.setOption("matrixFreeMaxSweepBlockCells", &matrixFreeSolveOptions.maxSweepBlockCells,
                   "Component block sweep: the largest strongly connected component (cells) to factor densely");
    cmdp.setOption("matrixFreeSweepOnly", "noMatrixFreeSweepOnly", &matrixFreeSolveOptions.sweepOnly,
                   "With --matrixFreeMultiplicativeSchwarz: only the transport-sweep preconditioner");
    cmdp.setOption("matrixFreeTolerance", &matrixFreeSolveOptions.tolerance,
                   "--checkMatrixFreeOperator: relative residual reduction of the one-level and multigrid PCG solves (default 1e-10)");
    cmdp.setOption("matrixFreeWarmStart", "matrixFreeColdStart", &matrixFreeSolveOptions.warmStart,
                   "--checkMatrixFreeOperator: start the PCG solves from the production solution (solved with the fields before their "
                   "last update, as a previous substep's solution) instead of zero; the tolerance is then a reduction of its residual");
    cmdp.setOption("matrixFreeCoarseGMG", "matrixFreeCoarseDirect", &matrixFreeSolveOptions.coarseGMG,
                   "Matrix-free multigrid: below the fine level, the conventional GMG on the lowest-order h-hierarchy (needs "
                   "--numUniformRefinements > 0), or an exact solve of the lowest order on the fine mesh");
    bool matrixFreeCheckBeforeSolve = false;
    int matrixFreeCheckSlab = 0;
    cmdp.setOption("matrixFreeCheckSlab", &matrixFreeCheckSlab,
                   "--checkMatrixFreeOperator: the time slab whose operator is checked (the earlier slabs are solved as usual)");
    cmdp.setOption("matrixFreeCheckBeforeSolve", "matrixFreeCheckAfterSolve", &matrixFreeCheckBeforeSolve,
                   "With --checkMatrixFreeOperator: run the check before the first slab's solve (the initial fields), then stop");
    bool matrixFreeCheckAssembled = true;
    cmdp.setOption("matrixFreeCheckAssembled", "noMatrixFreeCheckAssembled", &matrixFreeCheckAssembled,
                   "With --checkMatrixFreeOperator: also assemble the operator and solve directly, for comparison (off: matrix-free solves only)");
    cmdp.setOption("matrixFreeQuadratureEnrichment", &matrixFreeQuadratureEnrichment,
                   "Quadrature enrichment of the matrix-free operator: n_k + ceil(enrichment / 2) Gauss points per direction");
    double L2WeightGraphOutflowFaceTheta = 0.0;
    bool L2WeightGraphInheritFromBaseMesh = false;
    cmdp.setOption("L2WeightGraphInheritFromBaseMesh", "L2WeightGraphFromOwnCell", &L2WeightGraphInheritFromBaseMesh,
                   "With L2WeightGraphTransportScale: evaluate the weight (and the separable scales) on each cell's base-mesh cell, "
                   "the mesh before numUniformRefinements (per slab and substep in t), so the test norm does not change under "
                   "the uniform refinements (inherited weight)");
    int L2WeightGraphInheritTimeElements = -1;
    cmdp.setOption("L2WeightGraphInheritTimeElements", &L2WeightGraphInheritTimeElements,
                   "With L2WeightGraphInheritFromBaseMesh, if positive: the reference grid in t has this many elements per slab "
                   "(dividing tElements), so that t can be refined below the base mesh (first slab only; later slabs use tElements)");
    double L2WeightGraphPerCellAccelerationFloor = 0.0;
    int L2WeightGraphPerCellAccelerationNeighborhood = 0;
    double L2WeightGraphPerCellAccelerationMixedSignFactor = 1.0;
    int vlasovCellBatchSize = -1;
    cmdp.setOption("vlasovCellBatchSize", &vlasovCellBatchSize,
                   "Cells per batch in the Vlasov local stiffness computation (-1: Camellia's automatic choice, which bounds the "
                   "element matrices to 128 MB but not the basis caches; a smaller batch lowers the peak memory)");
    cmdp.setOption("L2WeightGraphPerCellAccelerationMixedSignFactor", &L2WeightGraphPerCellAccelerationMixedSignFactor,
                   "Per-cell acceleration scales: multiply a_u(K) by this factor on cells where (q/m) a_u changes sign over the cell");
    cmdp.setOption("L2WeightGraphPerCellAccelerationNeighborhood", &L2WeightGraphPerCellAccelerationNeighborhood,
                   "Per-cell acceleration scales from the cell and its face neighbors: 0 the cell alone, 1 with its neighbors across "
                   "velocity faces, 2 with all face neighbors");
    cmdp.setOption("L2WeightGraphPerCellAccelerationFloor", &L2WeightGraphPerCellAccelerationFloor,
                   "If positive: per-cell acceleration scales a_u(K) = max(max_K |(q/m) a_u|, floor A_u) in the separable graph norm "
                   "and the transport-scale weight, in place of the box-wide bounds A_u (L2WeightGraphAccelerationBounds), "
                   "from each substep's fields");
    cmdp.setOption("L2WeightGraphOutflowFaceTheta", &L2WeightGraphOutflowFaceTheta,
                   "Separable graph norm with the transport-scale weight: if positive, move the weight's x- and t-parts to outflow-face "
                   "terms theta s_d^2 / h_d int_{F+} w^2 (the marching-compatible norm, variant A; theta = L2WeightGraphTransportScale "
                   "keeps the same strength)");
    cmdp.setOption("useFullTensorTestBasis", "useTrialFamilyTestBasis", &useFullTensorTestBasis,
                   "Full tensor-product test space Q_k, also when the trial basis is serendipity.  With --separableGraphTestNorm "
                   "the test Gram matrices are then inverted exactly by fast diagonalization, with nothing formed or factored.");

    int delta_k = 2;
    int H1Order = 2; // this gives f, E (which are in L^2) a polynomial order of 1

    cmdp.setOption("p", &H1Order);
    cmdp.setOption("dp", &delta_k);

    int xElements = 4;
    int vElements = 40;
    int tElements = 5;
    int numUniformRefinements = 0;

    cmdp.setOption("xElements", &xElements);
    cmdp.setOption("tElements", &tElements);
    cmdp.setOption("vElements", &vElements);
    cmdp.setOption("numUniformRefinements", &numUniformRefinements, "number of uniform refinements applied to the base mesh");
    int numSpatialRefinements = 0;
    cmdp.setOption("numSpatialRefinements", &numSpatialRefinements,
                   "bisect every spatial element of the base mesh this many times (x only; before numUniformRefinements)");

    bool gradedVelocityMesh = false;
    double velocityCoreWidthFactor = 1.0, velocityCoreHalfWidthFactor = 3.0, velocityGrowthRatio = 2.0;
    cmdp.setOption("gradedVelocityMesh", "uniformVelocityMesh", &gradedVelocityMesh,
                   "grade the velocity mesh around the inflow beam (ignores vElements); see velocityCore* and velocityGrowthRatio.  "
                   "The graded mesh is the base mesh: combine a coarse grading with numUniformRefinements, since GMG's h-coarsening "
                   "uses only the uniform refinements (otherwise GMG coarsens in p alone).");
    cmdp.setOption("velocityCoreWidthFactor", &velocityCoreWidthFactor, "graded velocity mesh: core element width, in units of sigma");
    cmdp.setOption("velocityCoreHalfWidthFactor", &velocityCoreHalfWidthFactor, "graded velocity mesh: half-width of the uniform core around the beam, in units of sigma");
    cmdp.setOption("velocityGrowthRatio", &velocityGrowthRatio, "graded velocity mesh: geometric growth ratio of element widths outside the core");

    double x0        = 0.0;
    double t0        = 0.0;
    double tWidth    = 1.0;
    
    cmdp.setOption("beta0", &beta0, "minimum speed-of-light fraction in velocity domain");
    cmdp.setOption("betaMax", &betaMax, "maximum speed-of-light fraction in velocity domain");
    cmdp.setOption("cScaleFactor", &cScaleFactor, "velocity scaling, specified as a fraction of the speed of light (i.e., 1.0 value corresponds to velocity scaling of c).");
    
    bool useTimeSlabs = true;
    int numTimeSlabs = 1;

    cmdp.setOption("numTimeSlabs", &numTimeSlabs);
    cmdp.setOption("tWidth", &tWidth);
    
    double temporalRampDuration = 0.0; // default value (<= 0 indicates no ramp)
    cmdp.setOption("temporalRampDuration", &temporalRampDuration, "Duration of temporal ramp for injection BC");

    double sigma        = -1.0;  // if negative (i.e. left unset by user), set using sigmaFactor
    cmdp.setOption("sigma", &sigma, "(proper) thermal velocity at inflow, in mesh proper velocity units");
    double sigmaFactor  = 0.25; // (proper) thermal velocity = sigmaFactor * u0
    cmdp.setOption("sigmaFactor", &sigmaFactor, "(proper) thermal velocity at inflow as a fraction of u0");
    
    bool useAdaptivity = false;
    int maxRefinements = 3;
    int maxRefinementsFinalSlab = -1; // defaults to same as maxRefinements
    double refinementThreshold = 0.80; // refine elements with at least 80% of the maximum per-element error
    int maxElements = 100000; // do unrefinements to keep total mesh size smaller than this
    bool gateRefinements = true;
    double doerflerTarget = 0; // if set to positive value by user, use Doerfler instead of greedy strategy
    bool useEnergyForUnrefinements = false;
    double relErrorTarget = 0.01; // can stop adaptivity one refinement after this is met
    double relErrorTargetFinalSlab = -1.0; // defaults to same as relErrorTarget

    cmdp.setOption("useAdaptivity", "useFixedMesh", &useAdaptivity);
    // Box phase-space mesh (BoxMeshTopology): supports anisotropic refinement.  See notes/anisotropic-refinement-design.md.
    bool useBoxMesh = false;
    int boxVelocityRefinements = 0;       // rounds of u_x-only bisection applied to the first slab
    double boxVelocityBandCenter = 0.0;   // cells whose u_x interval meets [center - halfWidth, center + halfWidth] are bisected;
    double boxVelocityBandHalfWidth = 0.0; // the half-width halves each round.  A non-positive half-width selects every cell.
    bool timeMonitorSummary = false;
    cmdp.setOption("timeMonitorSummary", "noTimeMonitorSummary", &timeMonitorSummary, "print the Teuchos::TimeMonitor summary (all TEUCHOS_FUNC_TIME_MONITOR timers) at the end of the run");
    cmdp.setOption("useBoxMesh", "useExtrudedMesh", &useBoxMesh, "phase-space mesh on a BoxMeshTopology (anisotropic refinement; no unrefinement)");
    bool boxAnisotropicAdaptivity = true;
    double boxAnisotropyThreshold = 0.5;
    cmdp.setOption("boxAnisotropicAdaptivity", "boxIsotropicAdaptivity", &boxAnisotropicAdaptivity,
                   "with --useBoxMesh --useAdaptivity: bisect each marked cell only in the directions in which f is least resolved (and, when resolving boundary data, only tangentially to the boundary)");
    cmdp.setOption("boxAnisotropyThreshold", &boxAnisotropyThreshold,
                   "with --boxAnisotropicAdaptivity: bisect in direction k if its indicator is at least this fraction of the largest direction's (0: all directions; near 1: only the worst)");
    bool anisotropicP = true;
    cmdp.setOption("anisotropicP", "isotropicP", &anisotropicP,
                   "with --hpAdaptivity: raise a cell's order only in the directions chosen for it (where it may not be bisected), "
                   "rather than in all four");
    bool replayBCRefinement = true;
    cmdp.setOption("replayBCRefinement", "measureBCRefinement", &replayBCRefinement,
                   "with --useBoxMesh --useAdaptivity: start each later slab from slab 0's boundary-data mesh (cells and orders), "
                   "applied before matching to the previous slab; the per-slab check of the boundary data still runs");
    bool hpAdaptivity = false;
    int hpInitialH1Order = 1;
    std::string hpMinWidthsString = "0,0,0,0";
    cmdp.setOption("hpAdaptivity", "hAdaptivity", &hpAdaptivity,
                   "with --useBoxMesh --useAdaptivity: start the phase-space mesh at --hpInitialH1Order; bisect a marked cell in its chosen directions "
                   "while half its width there is at least --hpMinWidths, else raise its order (up to --p); neighbors' orders differ by at most one");
    cmdp.setOption("hpInitialH1Order", &hpInitialH1Order, "with --hpAdaptivity: the phase-space mesh's starting H^1 order (1: f piecewise constant)");
    cmdp.setOption("hpMinWidths", &hpMinWidthsString,
                   "with --hpAdaptivity: minimum cell widths in x, t, u_x, u_z (computational units, comma-separated; 0: no limit)");
    cmdp.setOption("boxVelocityRefinements", &boxVelocityRefinements, "with --useBoxMesh: rounds of u_x-only bisection of the first slab's cells within a band of u_x");
    cmdp.setOption("boxVelocityBandCenter", &boxVelocityBandCenter);
    cmdp.setOption("boxVelocityBandHalfWidth", &boxVelocityBandHalfWidth);
    cmdp.setOption("maxRefinements", &maxRefinements);
    cmdp.setOption("maxRefinementsFinalSlab", &maxRefinementsFinalSlab);
    int maxRefinementsFirstSlab = -1; // defaults to maxRefinements
    cmdp.setOption("maxRefinementsFirstSlab", &maxRefinementsFirstSlab,
                   "adaptive runs: refinement steps on the first slab (default: maxRefinements).  Later slabs start from a mesh matched to the previous slab at the interface, and usually need fewer.");
    long long maxVlasovDofs = -1; // adaptive runs: no limit
    cmdp.setOption("maxVlasovDofs", &maxVlasovDofs,
                   "adaptive runs: a slab stops refining once its phase-space mesh has at least this many dofs (the solve on that mesh is its last); -1 for no limit");
    cmdp.setOption("relErrorTarget", &relErrorTarget);
    cmdp.setOption("relErrorTargetFinalSlab", &relErrorTargetFinalSlab);
    cmdp.setOption("refinementThreshold", &refinementThreshold);
    cmdp.setOption("maxElements", &maxElements);
    cmdp.setOption("gateRefinements", "dontGateRefinements", &gateRefinements);
    cmdp.setOption("doerflerTarget", &doerflerTarget);
    cmdp.setOption("useEnergyForUnrefinements", "useL2ProjectionForUnrefinements", &useEnergyForUnrefinements);

    std::string outputDir = "/tmp";
    bool saveViz = true; // Changed from false to true
    std::string resultsFilePrefix = "";

    cmdp.setOption("outputDir", &outputDir);
    cmdp.setOption("viz", "noViz", &saveViz);
    cmdp.setOption("resultsFilePrefix", &resultsFilePrefix);

    int solutionOutputFrequency = 1;                    // only used if runOverkillVersusAdaptiveComparison is true
    int solutionComparisonFrequency = 1;                // only used if runOverkillVersusAdaptiveComparison is true
    
    cmdp.setOption("solutionOutputFrequency", &solutionOutputFrequency);
    cmdp.setOption("solutionComparisonFrequency", &solutionComparisonFrequency);
    
    int maxDofsForDirectSolve = 20000;
    int iterativeSolveOutputLevel = 100; // output every one hundred CG iterations
    double iterativeSolveTolerance = 1e-9;
    int iterativeSolveMaxIters  = 10000;

    cmdp.setOption("maxDofsForDirectSolve", &maxDofsForDirectSolve);
    cmdp.setOption("iterativeSolveOutputLevel", &iterativeSolveOutputLevel);
    cmdp.setOption("iterativeSolveTolerance", &iterativeSolveTolerance);
    cmdp.setOption("iterativeSolveMaxIters", &iterativeSolveMaxIters);

    int minSubsteps = 5;  // for fixed-point iteration.
    int maxSubsteps = 50; // for fixed-point iteration.
    double fixedPointTol = 1e-8;
    
    cmdp.setOption("minSubsteps", &minSubsteps);
    cmdp.setOption("maxSubsteps", &maxSubsteps);
    cmdp.setOption("fixedPointTol", &fixedPointTol);
    
    // in the context of adaptivity, we can use looser tolerances for fixed point and iterative solves, prior to final solution
    double coarseIterativeSolveTolerance = 1e-4;
    int coarseIterativeSolveMaxIters  = 2000;
    cmdp.setOption("coarseIterativeSolveTolerance", &coarseIterativeSolveTolerance);
    cmdp.setOption("coarseIterativeSolveMaxIters",  &coarseIterativeSolveMaxIters);
    
    int coarseMinSubsteps = 2;
    int coarseMaxSubsteps = 10;
    double coarseFixedPointTol = 1e-2;
    
    cmdp.setOption("coarseMinSubsteps",   &coarseMinSubsteps);
    cmdp.setOption("coarseMaxSubsteps",   &coarseMaxSubsteps);
    cmdp.setOption("coarseFixedPointTol", &coarseFixedPointTol);

    cmdp.setOption("enforcePositivity", "noEnforcePositivity", &gEnforcePositivity,
                   "Use proximal Galerkin positivity enforcement for the Vlasov unknown.");
    cmdp.setOption("proximalGalerkinAlpha0", &gProximalGalerkinAlpha0,
                   "Initial alpha parameter for proximal Galerkin positivity enforcement.");
    cmdp.setOption("proximalGalerkinAlphaMultiplier", &gProximalGalerkinAlphaMultiplier,
                   "Alpha multiplier for proximal Galerkin positivity enforcement between slabs.");

    double bcResolutionTolerance = 1e-1;  // only applies if doing an adaptive solve
    cmdp.setOption("bcResolutionTolerance", &bcResolutionTolerance);
    
    double initialTimeDivision = 0;
    cmdp.setOption("initialTimeDivision", &initialTimeDivision);

    bool timingLogEnabled = false;
    std::string timingFile = "";
    int momentVelocityQuadratureDegree = -1;
    cmdp.setOption("timingLog", "noTimingLog", &timingLogEnabled,
                   "Emit grep-friendly timing lines (TIMING event=...) for setup, assembly, solve, and moment phases.");
    std::string emissionModel = "spaceChargeLimited";
    cmdp.setOption("emissionModel", &emissionModel,
                   "cathode emission: spaceChargeLimited (adjust the emitted density within each slab's fixed-point iteration so "
                   "that E(0) = 0 at the slab's final time), taper (fixed per-slab injection with the E(0) taper), or constant");
    int sclEmissionDegree = -1;
    cmdp.setOption("sclEmissionDegree", &sclEmissionDegree,
                   "spaceChargeLimited: -1 (default) holds the emitted density constant within each slab and drives E(0) to zero "
                   "at the slab's final time; m >= 0 lets the emitted density be a nonnegative degree-m polynomial in time within "
                   "each slab (Bernstein coefficients a_j >= 0) and imposes the complementarity condition a_j >= 0, g_j <= 0, "
                   "a_j g_j = 0 on the Bernstein-weighted means g_j of E(0,t)/E0 (with every a_j > 0, the first m+1 Legendre "
                   "moments of E(0,t) vanish; m = 0: the slab-mean of E(0)).");
    int sclEmissionQuadraturePoints = 6;
    cmdp.setOption("sclEmissionQuadraturePoints", &sclEmissionQuadraturePoints,
                   "spaceChargeLimited with sclEmissionDegree >= 0: Gauss-Legendre points in time for the weighted means of E(0,t)");
    double sclEmissionTolerance = 1e-3;
    cmdp.setOption("sclEmissionTolerance", &sclEmissionTolerance,
                   "spaceChargeLimited: converged when |E(0)| at the slab's final time (or, for sclEmissionDegree >= 0, each "
                   "weighted mean of E(0,t)/E0 off its bound) is below this fraction of |E0|");
    double sclNewtonStepFactor = 0.0;
    cmdp.setOption("sclNewtonStepFactor", &sclNewtonStepFactor,
                   "spaceChargeLimited (constant emission per slab): kappa > 0 lets the emitted density fall by the damped "
                   "Newton step kappa E(0)/(dE(0)/dn), floored at 1e-3 n0, once the slope estimate is established, instead of "
                   "by at most half per substep (0: halving only)");
    bool taperInjection = true;
    double taperUpperThreshold = 0.50, taperLowerThreshold = 0.10;
    cmdp.setOption("taperInjection", "noTaperInjection", &taperInjection,
                   "reduce the inflow current as E(0) falls (to mitigate virtual cathode formation); see taperUpperThreshold and taperLowerThreshold");
    cmdp.setOption("taperUpperThreshold", &taperUpperThreshold, "injection taper starts when E(0)/E0 falls below this fraction");
    cmdp.setOption("taperLowerThreshold", &taperLowerThreshold, "injection is off when E(0)/E0 falls below this fraction");
    bool accuracyDiagnostics = false;
    cmdp.setOption("accuracyDiagnostics", "noAccuracyDiagnostics", &accuracyDiagnostics,
                   "At the end of each time slab, print integral quantities (f, E^2, Jx over the slab) for comparing discretizations.");
    std::string coarseSolver = "default";
    cmdp.setOption("coarseSolver", &coarseSolver,
                   "Direct solver for the coarsest GMG level: default (KLU2, or MUMPS if available), KLU, SuperLUDist, or MUMPS.  SuperLUDist distributes the coarse factorization and uses nested-dissection ordering (requires Trilinos built with SuperLU_DIST).");
    bool densityDiagnostic = false;
    int densityDiagnosticPointsPerDim = 16;
    cmdp.setOption("densityDiagnostic", "noDensityDiagnostic", &densityDiagnostic,
                   "At the end of each time slab, write the electron density (exact velocity moment of f), Jx, and E_x on a dense grid of points per (x,t) cell to <outputDir>/density_slab<N>.csv; plot with plot_density.py.");
    bool phaseSpaceDiagnostic = false;
    std::string phaseSpaceDiagnosticSlabsString = "";
    int phaseSpaceDiagnosticPointsPerDim = -1;
    double phaseSpaceDiagnosticXNear = 0.0625;
    cmdp.setOption("phaseSpaceDiagnostic", "noPhaseSpaceDiagnostic", &phaseSpaceDiagnostic,
                   "At the end of each time slab, append integrals of f at the slab end (total, u_x < 0, near the cathode, negative "
                   "part) to <outputDir>/phase_reductions.csv, and the same at the slab start to phase_reductions_start.csv; for the slabs in phaseSpaceDiagnosticSlabs, also write samples of f "
                   "on every phase-space cell to <outputDir>/phase_slab<N>_part<rank>.npy (plot with plot_phase_space.py).");
    cmdp.setOption("phaseSpaceDiagnosticSlabs", &phaseSpaceDiagnosticSlabsString,
                   "Comma-separated slab ordinals at whose end f is sampled for phaseSpaceDiagnostic (e.g. 0,1,2,5,10,19); 'all' for every slab.");
    cmdp.setOption("phaseSpaceDiagnosticPointsPerDim", &phaseSpaceDiagnosticPointsPerDim,
                   "Sample points per dimension (x, u_x, u_y) on each phase-space cell for phaseSpaceDiagnostic; -1 (default): degree + 1, "
                   "the fewest that determine the polynomial.");
    cmdp.setOption("phaseSpaceDiagnosticXNear", &phaseSpaceDiagnosticXNear,
                   "phaseSpaceDiagnostic: the near-cathode integrals are over phase-space cells with center x below this.");
    cmdp.setOption("densityDiagnosticPointsPerDim", &densityDiagnosticPointsPerDim,
                   "Points per dimension (x and t, including cell boundaries) on each configuration cell for densityDiagnostic.");
    cmdp.setOption("timingFile", &timingFile,
                   "Optional rank-0 file for the timing lines; stdout is always used when the timing log is enabled.");
    cmdp.setOption("momentVelocityQuadratureDegree", &momentVelocityQuadratureDegree,
                   "Velocity quadrature degree for tensor-native moment sampling; negative uses each phase-space cell's own cubature degree (lowered in velocity directions of lower order).");
    
    if (cmdp.parse(argc,argv) != Teuchos::CommandLineProcessor::PARSE_SUCCESSFUL)
    {
      return -1;
    }
    auto parseCommaSeparatedDoubles = [](const std::string &listString)
    {
      std::vector<double> list;
      std::istringstream listStream(listString);
      std::string entry;
      while (std::getline(listStream, entry, ','))
      {
        list.push_back(std::stod(entry));
      }
      return list;
    };
    const std::vector<double> L2WeightGraphDirectionScales    = parseCommaSeparatedDoubles(L2WeightGraphDirectionScalesString);
    const std::vector<double> L2WeightGraphAccelerationBounds = parseCommaSeparatedDoubles(L2WeightGraphAccelerationBoundsString);
    const bool phaseSpaceDiagnosticAllSlabs = (phaseSpaceDiagnosticSlabsString == "all");
    std::set<int> phaseSpaceDiagnosticSlabs;
    if (!phaseSpaceDiagnosticAllSlabs)
    {
      for (double slab : parseCommaSeparatedDoubles(phaseSpaceDiagnosticSlabsString)) phaseSpaceDiagnosticSlabs.insert(int(slab));
    }
    if (momentVelocityQuadratureDegree == 0)
    {
      if (rank == 0)
      {
        std::cout << "momentVelocityQuadratureDegree must be nonzero (negative selects the phase-space cubature degree).\n";
      }
      return -1;
    }

    TimingLog timing(timingLogEnabled, rank, timingFile);
    const auto timingTotalStart = timing.now();
    timing.logDuration("start", 0.0,
                       {{"mpi_ranks", std::to_string(mpiSession.getNProc())},
                        {"x_elements", std::to_string(xElements)},
                        {"v_elements", gradedVelocityMesh ? std::string("graded") : std::to_string(vElements)},
                        {"t_elements", std::to_string(tElements)},
                        {"uniform_refinements", std::to_string(numUniformRefinements)},
                        {"spatial_refinements", std::to_string(numSpatialRefinements)},
                        {"p", std::to_string(H1Order)},
                        {"dp", std::to_string(delta_k)},
                        {"num_time_slabs", std::to_string(numTimeSlabs)},
                        {"serendipity", useSerendipityBasis ? "1" : "0"},
                        {"full_tensor_test", useFullTensorTestBasis ? "1" : "0"}});
    
    using TestIP = RelativisticVlasovSpaceTimeFormulation::TestSpaceInnerProduct;
    const TestIP testIP = useL2TestSpace ? TestIP::L2TestSpaceInnerProduct : TestIP::GraphTestSpaceInnerProduct;
    
    if (maxRefinementsFinalSlab < 0)
    {
      maxRefinementsFinalSlab = maxRefinements;
    }
    if (relErrorTargetFinalSlab < 0)
    {
      relErrorTargetFinalSlab = relErrorTarget;
    }
    
    if (rank == 0)
    {
      std::cout << "Proximal Galerkin positivity enforcement: " << (gEnforcePositivity ? "enabled" : "disabled") << "\n";
      if (gEnforcePositivity)
      {
        std::cout << "  proximalGalerkinAlpha0 = " << gProximalGalerkinAlpha0 << "\n";
        std::cout << "  proximalGalerkinAlphaMultiplier = " << gProximalGalerkinAlphaMultiplier << "\n";
      }
    }
    
    // scalings found in Lau et al. eqns (1.1) - (1.10)
    const double velocityScaling = c; // 3.0 x 10^8 [m/s]
    const double voltageScaling  = m_e * c * c / e; // 511 [kV]
    const double vectorPotentialScaling = m_e * c / e; // 1.706 x 10^-3 [T-m]
    const double currentScaling = (m_e * c) / (e * permeability); // 1.358 [kA]
    const double spatialScaling = D; // .01 [m]
    const double timeScaling    = spatialScaling / velocityScaling;
    const double EScaling       = voltageScaling / spatialScaling;
    const double JScaling       = currentScaling / (spatialScaling*spatialScaling);
    const double nScaling       = permittivity * m_e * c * c / (e * e * spatialScaling * spatialScaling); // Eq. (1.10)
    
    const double cScaled = c / velocityScaling;
    
    const double gamma_beam       = 1 + W * e / (m_e * c * c);
    const double beta_beam        = sqrt(1. - 1./(gamma_beam * gamma_beam));
    const double v_beam           = c * beta_beam;

    const double q                = -1.0;
    const double m                =  1.0;
    
    const double J0 = J_initial / JScaling;
    
    double v0     = v_beam / velocityScaling;
    double ux0    = v0 * gamma_beam; // drift velocity in x direction
    double uy0    = 0.0;             // drift velocity in y direction
    double n0     = J0 / ux0;
    
    if (sigma < 0)
    {
      sigma = sigmaFactor * ux0;
    }
    else
    {
      sigmaFactor = sigma / ux0;
    }
    
    const double V_scaled = V / voltageScaling;
    
    const double A_min    = sqrt(V_scaled * V_scaled + 2. * V_scaled);
    
    const double A_a      = A_min * minMagneticFluxRatio;
    const double omega_p  = sqrt( e * e * nScaling / (m_e * permittivity));
    const double eps0     =  1.0 / (omega_p * omega_p * timeScaling * timeScaling);
        
    double xWidth = D / spatialScaling;
    
    const double uMin = beta0   * cScaled / sqrt(1-beta0*beta0);
    const double uMax = betaMax * cScaled / sqrt(1-betaMax*betaMax);
    
    const double uxMin = uMin;
    const double uxMax = uMax;
    
    // the beam is centered at uy0 = 0, so the uy domain is symmetric about 0
    const double uyMin = -uMax;
    const double uyMax =  uMax;
    
    std::vector<double> velocitySpaceVertices_x, velocitySpaceVertices_y;
    if (gradedVelocityMesh)
    {
      velocitySpaceVertices_x = gradedVertices(uxMin, uxMax, ux0, velocityCoreWidthFactor * sigma, velocityCoreHalfWidthFactor * sigma, velocityGrowthRatio);
      velocitySpaceVertices_y = gradedVertices(uyMin, uyMax, uy0, velocityCoreWidthFactor * sigma, velocityCoreHalfWidthFactor * sigma, velocityGrowthRatio);
    }
    else
    {
      velocitySpaceVertices_x = uniformVertices(uxMin, uxMax - uxMin, vElements);
      velocitySpaceVertices_y = uniformVertices(uyMin, uyMax - uyMin, vElements);
    }
    ensureVertexAt(velocitySpaceVertices_x, 0.0);
    ensureVertexAt(velocitySpaceVertices_y, 0.0);
    const int vxElements = int(velocitySpaceVertices_x.size()) - 1;
    const int vyElements = int(velocitySpaceVertices_y.size()) - 1;
    
    const double E0 = -V_scaled / xWidth;
    
    if (rank == 0)
    {
      std::cout << "Running relativistic planar MITL problem.\n";
      std::cout << "A_min:              " << A_min << " [units]\n";
      std::cout << "A_a:                " << A_a << " [units]\n";
      std::cout << "J:                  " << J_initial << " [A/m^2]\n";
      std::cout << "gap voltage:        " << V << " [V]\n";
      std::cout << "E scaling :         " << EScaling << std::endl;
      std::cout << "potential scaling : " << voltageScaling << std::endl;
      std::cout << "spatial scaling :   " << spatialScaling << std::endl;
      std::cout << "n scaling :         " << nScaling << std::endl;
      std::cout << "temporal scaling :  " << timeScaling << std::endl;
      std::cout << "velocity scaling :  " << velocityScaling << std::endl;
      std::cout << "c scaled:           " << cScaled  << std::endl;
      std::cout << "computational domain width: " << xWidth << std::endl;
      std::cout << "physical domain width: " << xWidth * spatialScaling << std::endl;
      std::cout << "initial time division: " << initialTimeDivision << std::endl;
      
      std::cout << "v_beam:   " << v_beam << " [m/s] (" << v_beam / c  << " c)" << std::endl;
      std::cout << "uMin:     " << uMin << " (" << beta0 << " c)\n";
      std::cout << "uMax:     " << uMax << " (" << betaMax << " c)\n";
      std::cout << "uy range: [" << uyMin << ", " << uyMax << "]\n";
      auto printVertices = [](const std::string &name, const std::vector<double> &vertices) {
        std::cout << name << " vertices (" << vertices.size() - 1 << " elements):";
        for (double v : vertices) std::cout << " " << v;
        std::cout << std::endl;
      };
      printVertices("ux", velocitySpaceVertices_x);
      printVertices("uy", velocitySpaceVertices_y);
      std::cout << "sigma:    " << sigma << std::endl;
      std::cout << "u0:       " << ux0 << std::endl;
      std::cout << "v0:       " << v0 << std::endl;
      std::cout << "gamma0:   " << gamma_beam << std::endl;
      std::cout << "n0:       " << n0 << std::endl;
      std::cout << "omega_p:  " << omega_p << std::endl;
    }
    
    const bool useGeometricGradedSpatialMesh = true;
    
    auto timingFormulationSetupStart = timing.now();
    VlasovSpaceTimeFormulation::setUseBoxMeshForPhaseSpace(useBoxMesh);
    s_boxAnisotropicAdaptivity = useBoxMesh && boxAnisotropicAdaptivity;
    s_boxAnisotropyThreshold = boxAnisotropyThreshold;
    s_hpAdaptivity = useBoxMesh && useAdaptivity && hpAdaptivity;
    TEUCHOS_TEST_FOR_EXCEPTION(hpAdaptivity && !s_hpAdaptivity, std::invalid_argument, "--hpAdaptivity requires --useBoxMesh --useAdaptivity");
    if (s_hpAdaptivity)
    {
      s_hpMinWidths.clear();
      std::istringstream widthStream(hpMinWidthsString);
      std::string entry;
      while (std::getline(widthStream, entry, ',')) s_hpMinWidths.push_back(std::stod(entry));
      TEUCHOS_TEST_FOR_EXCEPTION(s_hpMinWidths.size() != 4, std::invalid_argument, "--hpMinWidths takes four widths: x, t, u_x, u_z");
      TEUCHOS_TEST_FOR_EXCEPTION((hpInitialH1Order < 1) || (hpInitialH1Order > H1Order), std::invalid_argument, "--hpInitialH1Order must be in [1, p]");
      s_hpMaxH1Order = H1Order;
      s_anisotropicP = anisotropicP;
      if (rank == 0)
      {
        std::cout << "hp-adaptivity" << (anisotropicP ? " (orders raised per direction)" : " (orders raised in all directions)")
                  << ": phase-space mesh starts at H1 order " << hpInitialH1Order << ", maximum " << H1Order
                  << "; minimum widths (x, t, u_x, u_z) = (" << s_hpMinWidths[0] << ", " << s_hpMinWidths[1] << ", "
                  << s_hpMinWidths[2] << ", " << s_hpMinWidths[3] << ")\n";
      }
    }
    VlasovSpaceTimeFormulation::setBoxMeshInitialH1Order(s_hpAdaptivity ? hpInitialH1Order : 0);
    RelativisticVlasovSpaceTimeFormulation::setPerCellAccelerationScales(L2WeightGraphPerCellAccelerationFloor);
    RelativisticVlasovSpaceTimeFormulation::setPerCellAccelerationNeighborhood(L2WeightGraphPerCellAccelerationNeighborhood);
    RelativisticVlasovSpaceTimeFormulation::setPerCellAccelerationMixedSignFactor(L2WeightGraphPerCellAccelerationMixedSignFactor);
    auto form = getFormulation1D1T2V(cScaled, x0, xWidth, t0, tWidth, velocitySpaceVertices_x, velocitySpaceVertices_y, xElements, tElements,
                                     q, eps0, m, H1Order, delta_k, testIP, L2WeightGraph, usePeriodicBCs,
                                     useSerendipityBasis, useGeometricGradedSpatialMesh, numUniformRefinements,
                                     L2WeightGraphMeshScale, L2WeightGraphDirectionScales,
                                     L2WeightGraphTransportScale, L2WeightGraphAccelerationBounds, separableGraphTestNorm,
                                     numSpatialRefinements, L2WeightGraphConstantModeRatio, useFullTensorTestBasis,
                                     L2WeightGraphOutflowFaceTheta, L2WeightGraphInheritFromBaseMesh, L2WeightGraphInheritTimeElements);
    if (useBoxMesh && (boxVelocityRefinements > 0))
    {
      // anisotropic refinement of the first slab: bisect in u_x only, within a band of u_x that narrows each round.
      // (Later slabs are refined to match at the slab interface.)  The configuration-space mesh is unaffected.
      auto boxTopology = dynamic_cast<BoxMeshTopology*>(form->vlasovMesh()->getTopology().get());
      TEUCHOS_TEST_FOR_EXCEPTION(boxTopology == NULL, std::invalid_argument, "expected a BoxMeshTopology");
      const int uxDirection = 2; // (x, t, u_x, u_z)
      double halfWidth = boxVelocityBandHalfWidth;
      for (int round=0; round<boxVelocityRefinements; round++, halfWidth /= 2)
      {
        std::map<GlobalIndexType,unsigned> masks;
        for (GlobalIndexType cellID : form->vlasovMesh()->getActiveCellIDsGlobal())
        {
          const auto extents = boxTopology->cellExtents(cellID);
          const bool inBand = (boxVelocityBandHalfWidth <= 0)
                            || ((extents[uxDirection].second > boxVelocityBandCenter - halfWidth) && (extents[uxDirection].first < boxVelocityBandCenter + halfWidth));
          if (inBand) masks[cellID] = 1u << uxDirection;
        }
        form->vlasovMesh()->hRefine(masks, false);
      }
      form->vlasovMesh()->enforceOneIrregularity(false);
      form->vlasovMesh()->repartitionAndRebuild();
      if (rank == 0)
      {
        std::cout << "Box mesh: after " << boxVelocityRefinements << " round(s) of u_x-only refinement, "
                  << form->vlasovMesh()->numActiveElements() << " phase-space cells; "
                  << form->configurationSpaceMesh()->numActiveElements() << " configuration-space cells.\n";
      }
    }
    form->setEnforceQuasiNeutrality(enforceQuasiNeutrality);
    timing.logDuration("formulation_setup", timing.elapsedSince(timingFormulationSetupStart), timingMeshStats(form));

    // Per-substep Vlasov solve breakdown.  G/B/K come from the BF's optimal-test timing callback (rank-local; summed over
    // ranks below to match the Solution timers): G = Gram matrix assembly, B = enriched stiffness assembly,
    // K = per-element Cholesky solve of G and formation of B^T G^{-1} B.
    double timingTimeG = 0, timingTimeB = 0, timingTimeK = 0;
    int timingOptimalTestElementCount = 0;
    std::function<void(int, double, double, double, double, ElementTypePtr)> timingOptimalTestTimingCallback =
      [&](int numElements, double timeG, double timeB, double timeT, double timeK, ElementTypePtr elemType) {
        timingOptimalTestElementCount += numElements;
        timingTimeG += timeG;
        timingTimeB += timeB;
        timingTimeK += timeT + timeK;
      };
    if (timing.enabled())
    {
      form->vlasovBF()->setOptimalTestTimingCallback(timingOptimalTestTimingCallback);
      form->setSubstepSolveProfileCallback([&](const VlasovSpaceTimeFormulation::SubstepSolveProfile &profile) {
        auto comm = MPIWrapper::TeuchosCommWorld();
        TimingFields fields;
        fields.push_back({"substep",               std::to_string(profile.substepOrdinal)});
        fields.push_back({"solver",                profile.usedGeometricMultigrid ? "gmg" : "direct"});
        fields.push_back({"iterations",            std::to_string(profile.iterationCount)});
        fields.push_back({"global_dofs",           std::to_string(profile.numGlobalDofs)});
        fields.push_back({"optimal_test_elements", std::to_string(MPIWrapper::sum(comm, timingOptimalTestElementCount))});
        fields.push_back({"sum_G",                 timingString(MPIWrapper::sum(comm, timingTimeG))});
        fields.push_back({"sum_B",                 timingString(MPIWrapper::sum(comm, timingTimeB))});
        fields.push_back({"sum_K",                 timingString(MPIWrapper::sum(comm, timingTimeK))});
        fields.push_back({"sum_local_stiffness",   timingString(profile.totalTimeLocalStiffness)});
        fields.push_back({"sum_global_assembly",   timingString(profile.totalTimeGlobalAssembly)});
        fields.push_back({"sum_bc_imposition",     timingString(profile.totalTimeBCImposition)});
        fields.push_back({"sum_linear_solve",      timingString(profile.totalTimeSolve)});
        fields.push_back({"gmg_construction",      timingString(profile.wallTimeGMGConstruction)});
        fields.push_back({"moment_update",         timingString(profile.wallTimeMomentUpdate)});
        fields.push_back({"configuration_solve",   timingString(profile.wallTimeConfigurationSolve)});
        fields.push_back({"configuration_update",  timingString(profile.wallTimeConfigurationUpdate)});
        for (const auto &entry : profile.gmgTimings)
        {
          std::string key = "gmg_" + entry.first;
          std::replace(key.begin(), key.end(), ' ', '_');
          fields.push_back({key, timingString(entry.second)});
        }
        timing.logDuration("vlasov_substep", profile.wallTimeVlasovSolve, fields);
        // memory at phase boundaries of the Vlasov solve: max and sum of current resident size over ranks, and max high-water mark
        const int numCheckpoints = profile.memoryCheckpoints.size();
        if (MPIWrapper::min(comm, numCheckpoints) == MPIWrapper::max(comm, numCheckpoints))
        {
          for (int i=0; i<numCheckpoints; i++)
          {
            const auto &checkpoint = profile.memoryCheckpoints[i];
            TimingFields memoryFields;
            memoryFields.push_back({"substep",       std::to_string(profile.substepOrdinal)});
            memoryFields.push_back({"checkpoint",    checkpoint.name});
            memoryFields.push_back({"max_rss_gb",    timingString(MPIWrapper::max(comm, checkpoint.currentGB))});
            memoryFields.push_back({"sum_rss_gb",    timingString(MPIWrapper::sum(comm, checkpoint.currentGB))});
            memoryFields.push_back({"max_hwm_gb",    timingString(MPIWrapper::max(comm, checkpoint.highWaterMarkGB))});
            memoryFields.push_back({"max_footprint_gb", timingString(MPIWrapper::max(comm, checkpoint.footprintGB))});
            memoryFields.push_back({"sum_footprint_gb", timingString(MPIWrapper::sum(comm, checkpoint.footprintGB))});
            timing.logDuration("vlasov_memory", 0.0, memoryFields);
          }
        }
        timingTimeG = timingTimeB = timingTimeK = 0;
        timingOptimalTestElementCount = 0;
      });
    }
    
//    form->setExportViz(true, "/tmp"); // DEBUGGING
    
    std::vector<std::pair<std::pair<FunctionPtr,FunctionPtr>,int> > bcFunctionsToResolve; // < <exact function, solution function>, tag> -- only used when useAdaptivity is true
    
    // we'll use this function to allow labeling of visualization output
    FunctionPtr cellIDFunction = Teuchos::rcp(new CellIDFunction);
    
    //    form->setUseGeometricMultigrid(useGeometricMultigrid);
    form->setIterativeSolveOutputLevel(iterativeSolveOutputLevel);
    //    form->setIterativeSolveTolerance(iterativeSolveTolerance);
    std::vector<double> cgTols(maxSubsteps,iterativeSolveTolerance);
    if ((maxSubsteps > 3) && !useAdaptivity) // for adaptive solves, after the 0 refinement, we'll already be pretty close to the right solution, and looser tolerances will tend to push us away.  Not worth it to special-case the 0 refinement, I think.  So we only use the looser CG tolerances below for non-adaptive solves.
    {
      // use looser tolerances for the first couple steps
      cgTols[0] = iterativeSolveTolerance * 10000.0;
      cgTols[1] = iterativeSolveTolerance * 100.0;
    }
    form->setIterativeSolveTolerances(cgTols);
    form->setIterativeSolveMaxIterations(iterativeSolveMaxIters);
    
    std::vector<double> cgTolsCoarse(coarseMaxSubsteps,coarseIterativeSolveTolerance);
    if ((coarseMaxSubsteps > 3) && !useAdaptivity) // for adaptive solves, after the 0 refinement, we'll already be pretty close to the right solution, and looser tolerances will tend to push us away.  Not worth it to special-case the 0 refinement, I think.  So we only use the looser CG tolerances below for non-adaptive solves.
    {
      // use looser tolerances for the first couple steps
      cgTolsCoarse[0] = coarseIterativeSolveTolerance * 100.0;
      cgTolsCoarse[1] = coarseIterativeSolveTolerance * 10.0;
    }
    
    FunctionPtr f0 = Function::zero(); // start with vacuum
    FunctionPtr f_leftInflow;
    
    Teuchos::RCP<Maxwellian1T2V> fM_u0;
    Teuchos::RCP<EmissionTimeProfile> emissionProfile; // spaceChargeLimited with sclEmissionDegree >= 0
    
    {
      {
        // pin potential to zero at left, 1 megavolt at right:
        SpatialFilterPtr fullBoundaryFilter  = SpatialFilter::allSpace();
        bool restrictToBoundary = true; // cold diode: not periodic
        SpatialFilterPtr  leftBoundaryFilter = SpatialFilter::matchingX(x0);
        SpatialFilterPtr rightBoundaryFilter = SpatialFilter::matchingX(x0+xWidth);
        auto  leftBoundaryTag = form->createConfigurationMeshSideSetTag( leftBoundaryFilter, restrictToBoundary);
        auto rightBoundaryTag = form->createConfigurationMeshSideSetTag(rightBoundaryFilter, restrictToBoundary);
        auto VE_traceVar = form->VE_configurationSpaceTrace();
        form->addConfigurationSpaceBC( leftBoundaryTag, VE_traceVar, Function::zero());
        const double V_scaled = V / voltageScaling;
        form->addConfigurationSpaceBC(rightBoundaryTag, VE_traceVar, Function::constant(V_scaled));
        auto A_traceVar = form->configurationSpaceFormulation()->A_hat(1); // A_y is the one enabled for 1D2V Maxwell
        form->addConfigurationSpaceBC( leftBoundaryTag, A_traceVar, Function::zero());
        form->addConfigurationSpaceBC(rightBoundaryTag, A_traceVar, Function::constant(A_a)); // A_a is already scaled (dimensionless).
        
        // set a Maxwellian at the inflow:
        fM_u0 = Teuchos::rcp(new Maxwellian1T2V( ux0, uy0, sigma, n0) );
        if ((emissionModel == "spaceChargeLimited") && (sclEmissionDegree >= 0))
        {
          // the Maxwellian has unit amplitude; the (time-varying) emitted density is carried by the profile
          emissionProfile = Teuchos::rcp(new EmissionTimeProfile(sclEmissionDegree, n0));
          emissionProfile->setSlab(t0, t0 + tWidth);
          fM_u0->set_n(1.0);
        }
        FunctionPtr positiveRestriction = Function::heaviside(0,2); // don't impose right-going conditions for negative velocities, even when Maxwellian extends past v=0
        
        if (temporalRampDuration > 0)
        {
          FunctionPtr temporalRamp = Teuchos::rcp(new TemporalRamp1D1T(temporalRampDuration));
          f_leftInflow = FunctionPtr(fM_u0) * positiveRestriction * temporalRamp;
        }
        else
        {
          f_leftInflow = FunctionPtr(fM_u0) * positiveRestriction;
        }
        if (emissionProfile != Teuchos::null) f_leftInflow = f_leftInflow * FunctionPtr(emissionProfile);
        
        form->setInitialAndInflowConditions(f0, f_leftInflow, initialTimeDivision); // no right BC is only for negative velocity, so won't actually get triggered on our mesh
        
        if (useAdaptivity)
        {
          bcFunctionsToResolve = bcFunctions(form, f_leftInflow);
        }
      }
    }
    
    auto timingInitialBCRefinementStart = timing.now();
    refineForBC(form->vlasovSolutionPreviousSubstep(), form->t_n_hat(), bcFunctionsToResolve, maxElements, bcResolutionTolerance);
    // need to repartition and rebuild the physical mesh now (RefStrategy was repartitioning and rebuilding phase space mesh without giving physical mesh a chance to do so).
    form->configurationSpaceMesh()->repartitionAndRebuild();
    if (useBoxMesh && useAdaptivity && replayBCRefinement)
    {
      // The inflow data have the same shape on every slab: give each later slab the mesh just built to resolve them
      // (before it is matched to the previous slab at the interface).  refineForBC() still checks each slab.
      const std::vector<BoxGDA::CellRecord> bcMeshRecords = BoxGDA::cellRecords(form->vlasovMesh());
      form->setNextSlabPreRefinement([bcMeshRecords](MeshPtr nextSlabMesh) { BoxGDA::refineToContain(nextSlabMesh, bcMeshRecords); });
      if (rank == 0)
      {
        std::cout << "Each later slab will start from slab 0's boundary-data mesh (" << bcMeshRecords.size() << " cells).\n";
      }
    }
    if (rank == 0)
    {
      std::cout << "Physical mesh has " << form->configurationSpaceMesh()->numActiveElements() << " elements.\n";
    }
    timing.logDuration("initial_bc_refinement", timing.elapsedSince(timingInitialBCRefinementStart), timingMeshStats(form));
    
    std::ostringstream suffix;
    if (!useL2Trace)
    {
      suffix << "_H1Trace";
    }
    {
      suffix << "_relSigma" << sigmaFactor;
    }
    {
      suffix << "_J" << J_initial;
    }
    if (useSerendipityBasis)
    {
      suffix << "_serendipity";
      if (useFullTensorTestBasis) suffix << "_fullTensorTest";
      if (L2WeightGraphOutflowFaceTheta > 0.0) suffix << "_outflowTheta" << L2WeightGraphOutflowFaceTheta;
      if (L2WeightGraphPerCellAccelerationFloor > 0.0) suffix << "_perCellA" << L2WeightGraphPerCellAccelerationFloor;
      if (L2WeightGraphPerCellAccelerationNeighborhood > 0) suffix << "_nbhd" << L2WeightGraphPerCellAccelerationNeighborhood;
      if (L2WeightGraphPerCellAccelerationMixedSignFactor != 1.0) suffix << "_mixedSign" << L2WeightGraphPerCellAccelerationMixedSignFactor;
    }
    else
    {
      suffix << "_fullTensorBasis";
    }
    suffix << "_p" << H1Order;
    if (s_hpAdaptivity) suffix << "_hp" << VlasovSpaceTimeFormulation::boxMeshInitialH1Order();
    suffix << "_dp" << delta_k;
    suffix << "_" << xElements << "x" << tElements << "x" << vxElements << "x" << vyElements;
    suffix << "_ratio" << minMagneticFluxRatio;
    if (initialTimeDivision > 0)
    {
      suffix << "_timeRamp" << initialTimeDivision;
    }
    if (useL2TestSpace)
    {
      suffix << "_L2Test";
    }
    else
    {
      suffix << "_GraphL2" << L2WeightGraph;
      if (L2WeightGraphMeshScale > 0) suffix << "_hScale" << L2WeightGraphMeshScale;
      if (!L2WeightGraphDirectionScales.empty())
      {
        suffix << "_hScales";
        for (double scale : L2WeightGraphDirectionScales) suffix << "_" << scale;
      }
      if (L2WeightGraphTransportScale > 0)
      {
        suffix << "_transportScale" << L2WeightGraphTransportScale;
        for (double bound : L2WeightGraphAccelerationBounds) suffix << "_a" << bound;
        if (L2WeightGraphInheritFromBaseMesh) suffix << "_inherited";
        if (L2WeightGraphInheritFromBaseMesh && (L2WeightGraphInheritTimeElements > 0)) suffix << "_refT" << L2WeightGraphInheritTimeElements;
      }
    }
    
    const std::string problemPrefix = "relativistic-planar-MITL";
    
    std::string AMR_suffix = "";
    if (useAdaptivity)
    {
      std::ostringstream AMR_suffix_ss;
      AMR_suffix_ss << "_AMR_";
      if (doerflerTarget > 0)
      {
        AMR_suffix_ss << "Doerfler" << doerflerTarget << "_";
      }
      else
      {
        AMR_suffix_ss << "theta" << refinementThreshold << "_";
      }
      AMR_suffix = AMR_suffix_ss.str();
    }
    
    auto getAMRSuffixForRefNumber = [&](int refNumber = -1) {
      std::ostringstream AMR_suffix_ss;
      AMR_suffix_ss << AMR_suffix;
      if (useAdaptivity)
      {
        AMR_suffix_ss << refNumber << "_refs";
      }
      return AMR_suffix_ss.str();
    };
    
    auto getResultsFilePath = [&](int refNumber = -1) {
      std::ostringstream resultsFileStream;
      resultsFileStream << outputDir << "/";
      if (resultsFilePrefix == "")
      {
        resultsFileStream << "results_" << problemPrefix << "_" << suffix.str();
      }
      else
      {
        resultsFileStream << resultsFilePrefix;
      }
      resultsFileStream << getAMRSuffixForRefNumber(refNumber);
      resultsFileStream << ".dat";
      
      return resultsFileStream.str();
    };
    
    auto getSpatialMeshFilePath = [&](int refNumber = -1) {
      std::ostringstream spatialMeshInfoPathStringStream;
      spatialMeshInfoPathStringStream << outputDir << "/";
      spatialMeshInfoPathStringStream << problemPrefix << "_mesh1D" << suffix.str();
      
      spatialMeshInfoPathStringStream << getAMRSuffixForRefNumber(refNumber);
      spatialMeshInfoPathStringStream << ".dat";
      
      return spatialMeshInfoPathStringStream.str();
    };
    
    auto getRefinementReportFilePath = [&]() {
      std::ostringstream refReportPathStringStream;
      refReportPathStringStream << outputDir << "/";
      refReportPathStringStream << problemPrefix << "_refReport" << suffix.str();
      
      refReportPathStringStream << getAMRSuffixForRefNumber(maxRefinements);
      refReportPathStringStream << ".dat";
      
      return refReportPathStringStream.str();
    };
    
    std::ostringstream vlasovSS;
    vlasovSS << problemPrefix << "Vlasov" << suffix.str();
    
    std::ostringstream maxwellSS;
    maxwellSS << problemPrefix << "Maxwell" << suffix.str();
    
    if (useAdaptivity)
    {
      vlasovSS  << getAMRSuffixForRefNumber(maxRefinements);
      maxwellSS << getAMRSuffixForRefNumber(maxRefinements);
    }
    
    const std::string directoryPath = outputDir;
    // Open MPI's shared-file-pointer component copies the path of each HDF5 file it opens into a fixed-size (256-byte)
    // buffer, and the process is killed if the path does not fit (signal 6 on Linux, "Trace/BPT trap: 5" on macOS).  The
    // visualization names carry the whole parameter suffix, so a long --outputDir takes the path past that.  When
    // directory + name would be too long, keep the start of the name and its slab suffix, with a hash of the rest between.
    bool vizNameShorteningReported = false;
    auto vizName = [&directoryPath, &vizNameShorteningReported, rank](const std::string &name) -> std::string
    {
      const size_t maxLength = 160; // for directory + "/" + name; exporters append some 40 characters more
      if (directoryPath.size() + 1 + name.size() <= maxLength) return name;
      unsigned long long hash = 1469598103934665603ULL; // FNV-1a
      for (unsigned char c : name) { hash ^= c; hash *= 1099511628211ULL; }
      std::ostringstream hashStream;
      hashStream << "_" << std::hex << (hash & 0xffffffffULL);
      const size_t slabPos = name.rfind("_slab");
      const std::string tail = hashStream.str() + ((slabPos == std::string::npos) ? std::string() : name.substr(slabPos));
      const size_t budget = (maxLength > directoryPath.size() + 1) ? maxLength - directoryPath.size() - 1 : 0;
      const size_t headLength = std::max(budget, tail.size() + 24) - tail.size(); // always keep 24 characters of the name
      const std::string shortName = name.substr(0, std::min(headLength, name.size())) + tail;
      if ((rank == 0) && !vizNameShorteningReported)
      {
        vizNameShorteningReported = true; // the first is enough to show the pattern
        std::cout << "Visualization name shortened to keep paths within Open MPI's limit:\n  " << name << "\n  -> " << shortName << std::endl;
      }
      return shortName;
    };
    
    if (coarseSolver != "default") form->setCoarseSolverChoice(Solver::solverChoiceFromString(coarseSolver)); // carried to later slabs by nextTimeSlab()
    if (gmgSmootherApplications != 1) form->setGMGSmootherApplicationCount(gmgSmootherApplications); // carried to later slabs

    // Space-charge-limited emission: within each slab's fixed-point iteration, after each configuration-space solve, adjust
    // the emitted density so that the cathode field at the slab's final time vanishes.  Newton iteration on E(0)(n_emit),
    // with a slope s = dE(0)/dn_emit that is
    //   - estimated from the last two (n_emit, E(0)) pairs only when n_emit changed appreciably between them (a secant step
    //     between equal densities is undefined; this is what stalled the previous secant iteration),
    //   - kept, rather than replaced, when the estimate is unavailable or non-positive (E(0) increases with n_emit), and
    //   - carried from slab to slab, since the sheath's response changes slowly.
    // The density is held while |E(0)| is within tolerance (so that the slab's final f is consistent with the final
    // density), and updated whenever it is not -- including after an earlier substep converged, since E(0) can drift as f
    // relaxes -- limited per substep as described below.  The fixed-point iteration does not stop until |E(0)| < sclEmissionTolerance |E0|.  The emitted density
    // persists into the next slab as its starting value.
    const bool spaceChargeLimitedEmission = (emissionModel == "spaceChargeLimited");
    TEUCHOS_TEST_FOR_EXCEPTION(!spaceChargeLimitedEmission && (emissionModel != "taper") && (emissionModel != "constant"),
                               std::invalid_argument, "emissionModel must be spaceChargeLimited, taper, or constant");
    if (emissionModel == "constant") taperInjection = false;
    if (spaceChargeLimitedEmission)
    {
      struct SCLState
      {
        double slope = -1;                      // dE(0)/dn_emit; negative until first estimated
        bool havePrevious = false;              // previous substep's (n, E) available (within this slab)
        double nPrevious = 0, EPrevious = 0;
      };
      auto sclState = std::make_shared<SCLState>();
      if (emissionProfile != Teuchos::null)
      {
        // Time-varying emission: n_emit(t) = sum_j a_j B_j(s) on each slab (Bernstein basis, a_j >= 0).  Space-charge-
        // limited emission is a complementarity condition: n_emit >= 0, the cathode field not accelerating electrons off
        // the cathode (E(0)/E0 <= 0), and n_emit E(0) = 0 -- where the field has reversed, no emission.  Weakly, with
        //   g_j = (m+1) int_0^1 (E(0, t(s)) / E0) B_j(s) ds,
        // a weighted mean of E(0)/E0 near the time of coefficient j,
        //   a_j >= 0,  g_j <= 0,  a_j g_j = 0,  j = 0..m.
        // When every a_j > 0 this is the vanishing of the first m+1 Legendre moments of E(0, t).  Solved with a semismooth
        // (active-set) Newton step on min(sigma a_j, -g_j) = 0, with a Jacobian dg/da carried from substep to substep and
        // slab to slab, initialized as sigma W (W the normalized Bernstein Gram matrix: the field responding locally in time
        // to the emitted density, with gain sigma estimated from the mean) and refined by Broyden updates.
        std::vector<double> gaussPoints, gaussWeights;
        {
          CubatureFactory cubatureFactory;
          auto cubature = cubatureFactory.create(CellTopology::line(), std::vector<int>{2 * sclEmissionQuadraturePoints - 1});
          auto refPoints = cubature->allocateCubaturePoints();
          auto refWeights = cubature->allocateCubatureWeights();
          cubature->getCubature(refPoints, refWeights);
          auto refPointsFC  = FieldContainerConversion<double>::fromTensorPoints(refPoints);
          auto refWeightsFC = FieldContainerConversion<double>::fromTensorData(refWeights);
          for (int i=0; i<refPointsFC.dimension(0); i++) { gaussPoints.push_back(refPointsFC(i,0)); gaussWeights.push_back(refWeightsFC(i)); }
        }
        struct SCLProfileState
        {
          std::vector<double> J;                  // dg/d(a/n0), row major; empty until the gain is first estimated
          bool havePrevious = false;              // previous substep's (a, g) available (within this slab)
          std::vector<double> aPrevious, gPrevious;
        };
        auto profileState = std::make_shared<SCLProfileState>();
        auto profile = emissionProfile;
        form->setSubstepConfigurationCallback([=](VlasovSpaceTimeFormulation &slabForm, int substepOrdinal) -> bool {
          if (substepOrdinal == 0) profileState->havePrevious = false;
          const int m = profile->degree();
          const int N = m + 1;
          FunctionPtr E = Function::solution(slabForm.configurationSpaceFormulation()->E_fieldVar(0), slabForm.configurationSpaceSolution());
          const double t0Slab = slabForm.t0(), t1Slab = slabForm.t1();
          std::vector<double> g(N, 0.0);
          double maxAbsE = 0;
          for (size_t q=0; q<gaussPoints.size(); q++)
          {
            const double s = 0.5 * (gaussPoints[q] + 1.0);
            const double Eq = E->evaluate(slabForm.configurationSpaceMesh(), x0, t0Slab + s * (t1Slab - t0Slab)); // collective
            maxAbsE = std::max(maxAbsE, std::abs(Eq));
            for (int j=0; j<N; j++) g[j] += 0.5 * N * gaussWeights[q] * (Eq / E0) * EmissionTimeProfile::bernstein(m, j, s);
          }
          std::vector<double> a = profile->coefficients();
          for (double &aj : a) aj /= n0;
          const double tol = sclEmissionTolerance;
          bool converged = true;
          for (int j=0; j<N; j++) converged = converged && ((a[j] > 0) ? (std::abs(g[j]) < tol) : (g[j] < tol));

          // Jacobian: initialized from the gain of the mean, then Broyden updates (accepted only for appreciable changes in
          // a, since g also moves as f relaxes independently of a, and only if the mean-mode gain stays within a factor of
          // four of its previous value and negative).
          auto meanGain = [N](const std::vector<double> &J) { double sum = 0; for (double Jij : J) sum += Jij; return sum / N; };
          if (profileState->havePrevious)
          {
            std::vector<double> da(N), dg(N);
            double daNorm2 = 0, aMax = 1e-3;
            for (int j=0; j<N; j++)
            {
              da[j] = a[j] - profileState->aPrevious[j];
              dg[j] = g[j] - profileState->gPrevious[j];
              daNorm2 += da[j] * da[j];
              aMax = std::max(aMax, std::max(a[j], profileState->aPrevious[j]));
            }
            if (std::sqrt(daNorm2) > 0.02 * aMax)
            {
              std::vector<double> JNew = profileState->J;
              if (JNew.empty())
              {
                double daSum = 0, dgSum = 0;
                for (int j=0; j<N; j++) { daSum += da[j]; dgSum += dg[j]; }
                const double sigma = (std::abs(daSum) > 0) ? dgSum / daSum : 0.0;
                if (sigma < 0)
                {
                  JNew.assign(N * N, 0.0);
                  for (int i=0; i<N; i++)
                    for (int j=0; j<N; j++)
                    {
                      // (m+1) int_0^1 B_i B_j ds = (m+1) C(m,i) C(m,j) / ((2m+1) C(2m, i+j))
                      auto binomial = [](int n, int k) { double b = 1; for (int l=1; l<=k; l++) b = b * (n - k + l) / l; return b; };
                      JNew[i*N+j] = sigma * N * binomial(m,i) * binomial(m,j) / ((2*m + 1) * binomial(2*m, i+j));
                    }
                }
              }
              else
              {
                for (int i=0; i<N; i++)
                {
                  double predicted = 0;
                  for (int j=0; j<N; j++) predicted += JNew[i*N+j] * da[j];
                  for (int j=0; j<N; j++) JNew[i*N+j] += (dg[i] - predicted) * da[j] / daNorm2;
                }
                const double oldGain = meanGain(profileState->J), newGain = meanGain(JNew);
                if (!((newGain < 0) && (newGain > 4.0 * oldGain) && (newGain < 0.25 * oldGain))) JNew = profileState->J;
              }
              profileState->J = JNew;
            }
          }
          profileState->havePrevious = true;
          profileState->aPrevious = a;
          profileState->gPrevious = g;

          std::vector<double> aNext = a;
          std::vector<bool> active(N, false);
          if (!converged)
          {
            if (profileState->J.empty())
            {
              // no gain yet: a proportional step.  g_j is 1 in vacuum (emit more), 0 when space-charge limited, and
              // negative when the field has reversed (emit less).
              for (int j=0; j<N; j++) aNext[j] = ((a[j] > 0) ? a[j] : 1e-3) * (1.0 + g[j]);
            }
            else
            {
              // Newton step for the complementarity problem, with the linear model g' = g + J (a' - a): the linear
              // complementarity problem a' >= 0, g' <= 0, a'_j g'_j = 0, solved exactly by trying each active set
              // (2^N of them; N <= 3 or so).  Choosing the active set from the sign of the unconstrained step instead
              // can fix the wrong coefficient at zero: the field responds mainly to the slab's total emitted charge,
              // so J is nearly singular and the unconstrained step can make an early coefficient negative even when
              // the solution needs it positive (and a late one zero).
              auto solveFree = [&](const std::vector<bool> &isActive, std::vector<double> &aTrial) -> bool {
                // solve J_FF a'_F = J_FF a_F - g_F + J_FA a_A, with a'_A = 0
                std::vector<int> F;
                for (int j=0; j<N; j++) if (!isActive[j]) F.push_back(j);
                const int nF = int(F.size());
                aTrial.assign(N, 0.0);
                if (nF == 0) return true;
                std::vector<double> A(nF * nF), b(nF);
                for (int r=0; r<nF; r++)
                {
                  const int i = F[r];
                  b[r] = -g[i];
                  for (int j=0; j<N; j++) b[r] += profileState->J[i*N+j] * a[j];
                  for (int c=0; c<nF; c++) A[r*nF+c] = profileState->J[i*N+F[c]];
                }
                // Gaussian elimination with partial pivoting
                for (int k=0; k<nF; k++)
                {
                  int pivot = k;
                  for (int r=k+1; r<nF; r++) if (std::abs(A[r*nF+k]) > std::abs(A[pivot*nF+k])) pivot = r;
                  if (std::abs(A[pivot*nF+k]) < 1e-14) return false;
                  for (int c=0; c<nF; c++) std::swap(A[k*nF+c], A[pivot*nF+c]);
                  std::swap(b[k], b[pivot]);
                  for (int r=k+1; r<nF; r++)
                  {
                    const double factor = A[r*nF+k] / A[k*nF+k];
                    for (int c=k; c<nF; c++) A[r*nF+c] -= factor * A[k*nF+c];
                    b[r] -= factor * b[k];
                  }
                }
                std::vector<double> x(nF);
                for (int r=nF-1; r>=0; r--)
                {
                  double sum = b[r];
                  for (int c=r+1; c<nF; c++) sum -= A[r*nF+c] * x[c];
                  x[r] = sum / A[r*nF+r];
                }
                for (int r=0; r<nF; r++) aTrial[F[r]] = x[r];
                return true;
              };
              // among the active sets satisfying the linearized conditions (there is one when -J is a P-matrix), take
              // the one with the smallest step; if none does (J inaccurate), the one with the smallest violation
              std::vector<double> best;
              double bestViolation = std::numeric_limits<double>::max(), bestStep = std::numeric_limits<double>::max();
              const double scale = std::max(1e-3, *std::max_element(a.begin(), a.end()));
              for (int mask=0; mask<(1<<N); mask++)
              {
                std::vector<bool> isActive(N);
                for (int j=0; j<N; j++) isActive[j] = (mask >> j) & 1;
                std::vector<double> aTrial;
                if (!solveFree(isActive, aTrial)) continue;
                double violation = 0, step = 0;
                for (int j=0; j<N; j++)
                {
                  double gPredicted = g[j];
                  for (int k=0; k<N; k++) gPredicted += profileState->J[j*N+k] * (aTrial[k] - a[k]);
                  if (isActive[j]) violation = std::max(violation, gPredicted);        // need g'_j <= 0
                  else             violation = std::max(violation, -aTrial[j] / scale); // need a'_j >= 0
                  step += (aTrial[j] - a[j]) * (aTrial[j] - a[j]);
                }
                const bool better = (violation <= 1e-12) ? ((bestViolation > 1e-12) || (step < bestStep))
                                                         : ((bestViolation > 1e-12) && (violation < bestViolation));
                if (better)
                {
                  best = aTrial; bestViolation = violation; bestStep = step;
                  active = isActive;
                }
              }
              std::vector<double> da(N, 0.0);
              if (!best.empty()) for (int j=0; j<N; j++) da[j] = std::max(0.0, best[j]) - a[j];
              // Step limits as in the constant-in-slab controller: a coefficient can rise by up to half of n0 (or double)
              // per substep; never negative.
              for (int j=0; j<N; j++)
              {
                const double aBase = (a[j] > 0) ? a[j] : 1e-3;
                aNext[j] = std::max(0.0, std::min(a[j] + std::max(aBase, 0.5), a[j] + da[j]));
              }
            }
            std::vector<double> aNextScaled = aNext;
            for (double &aj : aNextScaled) aj *= n0;
            profile->setCoefficients(aNextScaled);
          }
          if (rank == 0)
          {
            std::cout << "space-charge-limited emission (degree " << m << "): substep " << substepOrdinal+1 << ", g =";
            for (int j=0; j<N; j++) std::cout << " " << g[j];
            std::cout << ", max |E(0,t)|/|E0| = " << maxAbsE / std::abs(E0) << ", n_emit coefficients/n0 =";
            for (int j=0; j<N; j++) std::cout << " " << a[j];
            if (!converged)
            {
              std::cout << " ->";
              for (int j=0; j<N; j++) std::cout << " " << aNext[j] << (active[j] ? "*" : "");
            }
            std::cout << ", dg/dn = ";
            if (profileState->J.empty()) std::cout << "(not yet estimated)";
            else for (int i=0; i<N*N; i++) std::cout << (i == 0 ? "[" : (i % N == 0 ? "; " : " ")) << profileState->J[i] << (i == N*N-1 ? "]" : "");
            std::cout << " per n0"
                      << (converged ? " (converged)\n" : "\n");
          }
          return converged;
        });
      }
      else
      form->setSubstepConfigurationCallback([=](VlasovSpaceTimeFormulation &slabForm, int substepOrdinal) -> bool {
        if (substepOrdinal == 0) sclState->havePrevious = false; // the slope is kept across slabs
        FunctionPtr E = Function::solution(slabForm.configurationSpaceFormulation()->E_fieldVar(0), slabForm.configurationSpaceSolution());
        const double tEval = std::nextafter(slabForm.t1(), slabForm.t0());
        const double E_cathode = E->evaluate(slabForm.configurationSpaceMesh(), x0, tEval); // collective
        const double nCurrent = fM_u0->get_n();
        // Space-charge-limited emission is a complementarity condition: n_emit >= 0, the cathode field not accelerating
        // electrons off the cathode, and n_emit E(0) = 0.  So the state with emission (effectively) off and the field
        // reversed (E(0)/E0 < 0: more electron charge near the cathode than emission would put there) is converged, as is
        // E(0) = 0 with emission on.
        const double nOff = 1e-3 * n0; // emission at or below this is "off"
        const bool emissionOffFieldReversed = (nCurrent <= nOff) && (E_cathode / E0 < 0);
        const bool converged = (std::abs(E_cathode) < sclEmissionTolerance * std::abs(E0)) || emissionOffFieldReversed;

        // slope estimate from the last two substeps, if the density changed appreciably between them
        if (sclState->havePrevious)
        {
          // Accept a slope only from an appreciable change in n_emit (E(0) also moves as f relaxes, independent of n_emit, so
          // small changes give noise-dominated estimates), and, once a slope is known, only within a factor of four of it.
          const double dn = nCurrent - sclState->nPrevious;
          if (std::abs(dn) > 0.02 * std::max(std::max(nCurrent, sclState->nPrevious), 1e-3 * n0))
          {
            const double measuredSlope = (E_cathode - sclState->EPrevious) / dn;
            const bool plausible = (measuredSlope > 0) &&
                                   ((sclState->slope <= 0) || ((measuredSlope > 0.25 * sclState->slope) && (measuredSlope < 4.0 * sclState->slope)));
            if (plausible) sclState->slope = measuredSlope;
          }
        }
        sclState->havePrevious = true;
        sclState->nPrevious = nCurrent;
        sclState->EPrevious = E_cathode;

        // E0 < 0; too little emitted charge leaves E(0) < 0 (same sign as E0), too much reverses it.
        double nNext;
        const double nBase = (nCurrent > 0) ? nCurrent : 1e-3 * n0;
        if (sclState->slope > 0)
        {
          nNext = nCurrent - E_cathode / sclState->slope;
        }
        else
        {
          // no slope yet: a proportional step.  E(0)/E0 is 1 in vacuum (emit more), 0 when space-charge limited, and negative
          // when the cathode field has reversed (emit less).
          nNext = nBase * (1.0 + E_cathode / E0);
        }
        // Step limits, relative to n0 rather than to the current density (which can be far below its target): the density
        // can fall by half, or to the "off" level nOff, per substep, or rise by up to half of n0; never negative.  (A
        // geometric limit alone, e.g. a factor of ten per substep, lets the density collapse to 1e-30 n0 and below over a
        // few slabs while the field stays reversed; from there it cannot restart.)
        const double nMax = nCurrent + std::max(nBase, 0.5 * n0);
        double nMin = std::min(nCurrent, std::max(0.5 * nCurrent, nOff));
        // --sclNewtonStepFactor: with an established slope, the downward step may be the damped Newton step (floored at
        // nOff, which also prevents the collapse described above): the emission falls to its target in a few substeps
        // after the slab-0 overfill instead of halving for 8-9
        if ((sclNewtonStepFactor > 0) && (sclState->slope > 0) && (E_cathode / sclState->slope > 0))
          nMin = std::min(nCurrent, std::max(nOff, nCurrent - sclNewtonStepFactor * E_cathode / sclState->slope));
        nNext = std::max(nMin, std::min(nMax, nNext));
        if (converged) nNext = nCurrent;
        fM_u0->set_n(nNext);
        if (rank == 0)
        {
          std::cout << "space-charge-limited emission: substep " << substepOrdinal+1 << ", E(0) = " << E_cathode
                    << " (" << E_cathode / E0 << " E0), n_emit = " << nCurrent / n0 << " n0 -> " << nNext / n0 << " n0"
                    << ", dE(0)/dn = " << ((sclState->slope > 0) ? sclState->slope * n0 : 0.0) << " per n0"
                    << (converged ? " (converged)\n" : "\n");
        }
        return converged;
      });
    }
    form->setFixedPointTolerance(fixedPointTol);
    form->setFixedPointMinSubsteps(minSubsteps);
    form->setFixedPointMaxSubsteps(maxSubsteps);
    if (vlasovCellBatchSize > 0) form->vlasovSolution()->setCellBatchSize(vlasovCellBatchSize);
    
    //  form->vlasovSolution()->setWriteMatrixToFile(true, "/tmp/A_Vlasov.dat");
    
    FunctionPtr potential = Function::solution(form->configurationSpaceFormulation()->VE_fieldVar(), form->configurationSpaceSolution());
    FunctionPtr density = Teuchos::null;
    FunctionPtr velocity = Teuchos::null;
    FunctionPtr velocity_z = Teuchos::null;
    FunctionPtr Jx = Teuchos::null;
    FunctionPtr Jz = Teuchos::null;
    FunctionPtr vx_rel_mean = Teuchos::null;
    FunctionPtr vz_rel_mean = Teuchos::null;
    FunctionPtr vx_rel_mean_clipped = Teuchos::null;
    FunctionPtr vz_rel_mean_clipped = Teuchos::null;
    
    const int speciesOrdinal = 0;
    auto f_soln = Function::solution(form->f(speciesOrdinal), form->vlasovSolution());
        
    if (!useAdaptivity)
    {
      for (int timeSlabOrdinal=0; timeSlabOrdinal<numTimeSlabs; timeSlabOrdinal++)
      {
        if (rank == 0)
        {
          std::cout << "*******************************************************************\n";
          std::cout << "*                     Starting Time Slab " << timeSlabOrdinal;
          if      (timeSlabOrdinal < 10)   std::cout << "                        *\n";
          else if (timeSlabOrdinal < 100)  std::cout << "                       *\n";
          else if (timeSlabOrdinal < 1000) std::cout << "                      *\n";
          else                             std::cout << "                     *\n";
          std::cout << "*******************************************************************\n";
        }
        auto numVlasovDofs = form->vlasovSolution()->mesh()->numGlobalDofs();
        if (numVlasovDofs > maxDofsForDirectSolve)
        {
          if (rank == 0)
          {
            std::cout << "numVlasovDofs = " << numVlasovDofs << "; setting useGeometricMultigrid to true.\n";
          }
          form->setUseGeometricMultigrid(true);
        }
        else
        {
          if (rank == 0)
          {
            std::cout << "numVlasovDofs = " << numVlasovDofs << "; setting useGeometricMultigrid to false.\n";
          }
          form->setUseGeometricMultigrid(false);
        }
        
        if (checkMatrixFreeOperator && matrixFreeCheckBeforeSolve && (timeSlabOrdinal == matrixFreeCheckSlab))
        {
          checkMatrixFreeVlasovOperator(form, matrixFreeQuadratureEnrichment, matrixFreeCheckAssembled, matrixFreeSolveOptions, rank);
          break; // stop after the check (and shut down normally)
        }
        auto timingSlabSolveStart = timing.now();
        form->solve();
        if (checkMatrixFreeOperator && (timeSlabOrdinal == matrixFreeCheckSlab)) checkMatrixFreeVlasovOperator(form, matrixFreeQuadratureEnrichment, matrixFreeCheckAssembled, matrixFreeSolveOptions, rank);
        {
          auto fields = timingMeshStats(form);
          fields.push_back({"slab", std::to_string(timeSlabOrdinal)});
          fields.push_back({"memory_hwm_gb", timingString(memoryHighWaterMarkInGigabytes())});
          timing.logDuration("slab_solve", timing.elapsedSince(timingSlabSolveStart), fields);
        }
        
        if (rank == 0)
        {
          double memoryHWM_GB = memoryHighWaterMarkInGigabytes();
          std::cout << "Time slab " << timeSlabOrdinal << ", memory HWM: " << memoryHWM_GB << " GB\n";
        }
        
        {
          int quadratureEnrichment = 5;
          const double f_min = f_soln->minimumValue(form->vlasovMesh(), quadratureEnrichment);
          const double f_max = f_soln->maximumValue(form->vlasovMesh(), quadratureEnrichment);
          
          if (rank == 0)
          {
            std::cout << "Time slab " << timeSlabOrdinal << ", f min: " << f_min << std::endl;
            std::cout << "Time slab " << timeSlabOrdinal << ", f max: " << f_max << std::endl;
          }
        }
        
        if (rank == 0)
        {
          std::cout << "Updating tensor-native moment diagnostics.\n";
        }
        
        auto timingMomentUpdateStart = timing.now();
        const auto &configurationCellIDSet = form->configurationSpaceMesh()->cellIDsInPartition();
        std::vector<GlobalIndexType> configurationCellIDs(configurationCellIDSet.begin(), configurationCellIDSet.end());
        const int velocityQuadratureDegree = (momentVelocityQuadratureDegree > 0) ? momentVelocityQuadratureDegree : 0; // 0: per cell
        auto vlasovMoments = computeVlasovMomentsByPhaseSpaceCell1D2V(configurationCellIDs,
                                                                      form->configurationSpaceMesh(),
                                                                      form->vlasovSolution(),
                                                                      form->f(speciesOrdinal),
                                                                      velocityQuadratureDegree,
                                                                      true,
                                                                      cScaled);
        const int numTensorEntries = vlasovMoments.numConfigurationCells * vlasovMoments.numPointsPerConfigurationCell;
        std::vector<double> n0Values(numTensorEntries, n0);
        auto tensorMomentData = TensorMaxwell1D2VMomentAdapter::buildRHSMomentData(vlasovMoments.numConfigurationCells,
                                                                                  vlasovMoments.numPointsPerConfigurationCell,
                                                                                  {q},
                                                                                  eps0,
                                                                                  {vlasovMoments.moments},
                                                                                  n0Values);
        auto rhoRHS = TensorMaxwellRHSFunctionAdapter::rhoRHSFunction(tensorMomentData);
        density = (eps0 / q) * rhoRHS + Function::constant(n0);
        Jx = TensorMaxwellRHSFunctionAdapter::JxFunction(tensorMomentData);
        Jz = TensorMaxwellRHSFunctionAdapter::JzFunction(tensorMomentData);
        vx_rel_mean = Jx / (q * density);
        vz_rel_mean = Jz / (q * density);
        velocity = vx_rel_mean;
        velocity_z = vz_rel_mean;
        vx_rel_mean_clipped = vx_rel_mean;
        vz_rel_mean_clipped = vz_rel_mean;

        timing.logDuration("moment_update", timing.elapsedSince(timingMomentUpdateStart),
                           {{"slab", std::to_string(timeSlabOrdinal)},
                            {"moment_backend", "tensor_native"},
                            {"local_config_cells", std::to_string(vlasovMoments.numConfigurationCells)},
                            {"points_per_cell", std::to_string(vlasovMoments.numPointsPerConfigurationCell)},
                            {"velocity_points", std::to_string(vlasovMoments.numVelocityPoints)},
                            {"velocity_quadrature_degree", (velocityQuadratureDegree > 0) ? std::to_string(velocityQuadratureDegree) : std::string("per_cell")}});
        
        if (rank == 0)
        {
          std::cout << "Tensor-native moment diagnostics updated.\n";
        }
        
        if (saveViz)
        {
          std::string  vlasovSlabStr = vizName( vlasovSS.str() + "_slab" + to_string(timeSlabOrdinal));
          std::string maxwellSlabStr = vizName(maxwellSS.str() + "_slab" + to_string(timeSlabOrdinal));
          
          //            auto vlasovVizSlab  = Teuchos::rcp(new HDF5Exporter(form->vlasovMesh(), vlasovSlabStr, directoryPath));
          auto maxwellVizSlab = Teuchos::rcp(new HDF5Exporter (form->configurationSpaceMesh(), maxwellSlabStr, directoryPath) );
          
          if (rank == 0)
          {
            std::cout << "Exporting Maxwell solution.\n";
          }
          double vizTimeValue = 0.0;
          int num1DPoints = 20; // hardcoded, fine resolution for now.
          //            maxwellVizSlab->exportSolution(form->configurationSpaceSolution(),{density}, {"n_e"}, vizTimeValue, num1DPoints);
          //            maxwellVizSlab->exportSolution(form->configurationSpaceSolution());
          // The tensor-native moment functions (density, Jx, Jz, and the mean velocities derived from them) are defined
          // only at the configuration-space cubature points of the rank-local cells they were sampled on, so the exporter
          // cannot evaluate them at its own points; export the Maxwell solution fields only.
          maxwellVizSlab->exportSolution(form->configurationSpaceSolution(), {cellIDFunction}, {"cell ID (Maxwell)"}, vizTimeValue, num1DPoints);
          //            vlasovVizSlab->exportSolution(form->vlasovSolution(), {cellIDFunction}, {"cell ID (Vlasov)"});
          
          const bool exportVlasov = false; // PhaseSpaceVisualization is not working in 1D1T2V -- unclear where the issue lies.
          if (exportVlasov)
          {
            if (rank == 0)
            {
              std::cout << "Exporting Vlasov solution.\n";
            }
            PhaseSpaceVisualization vlasovViz( form->vlasovSolution(), form->f(0), vlasovSlabStr, directoryPath);
            vlasovViz.exportTimeStep(vizTimeValue, num1DPoints);
          }
        }
        
        if (densityDiagnostic)
        {
          const std::string densityPath = outputDir + "/density_slab" + to_string(timeSlabOrdinal) + ".csv";
          writeDensityDiagnostic(densityPath, form, speciesOrdinal, densityDiagnosticPointsPerDim, velocityQuadratureDegree, cScaled, q);
          if (rank == 0) std::cout << "Wrote density diagnostic to " << densityPath << ".\n";
        }
        if (phaseSpaceDiagnostic)
        {
          int pointsPerDim = phaseSpaceDiagnosticPointsPerDim;
          if (pointsPerDim < 2)
          {
            int fDegree = 0;
            for (GlobalIndexType cellID : form->vlasovMesh()->cellIDsInPartition())
            {
              fDegree = std::max(fDegree, form->vlasovMesh()->getElementType(cellID)->trialOrderPtr->getBasis(form->f(speciesOrdinal)->ID())->getDegree());
            }
            pointsPerDim = MPIWrapper::max(form->vlasovMesh()->Comm(), fDegree) + 1;
          }
          const bool writeSamples = phaseSpaceDiagnosticAllSlabs || (phaseSpaceDiagnosticSlabs.count(timeSlabOrdinal) > 0);
          writePhaseSpaceDiagnostic(form, speciesOrdinal, pointsPerDim, writeSamples,
                                    outputDir + "/phase_slab" + to_string(timeSlabOrdinal), outputDir + "/phase_reductions.csv",
                                    timeSlabOrdinal, phaseSpaceDiagnosticXNear);
          // f at the slab's initial time, to compare with the previous slab's final f: charge lost in the transfer shows here
          writePhaseSpaceDiagnostic(form, speciesOrdinal, pointsPerDim, false, "", outputDir + "/phase_reductions_start.csv",
                                    timeSlabOrdinal, phaseSpaceDiagnosticXNear, true);
        }

        auto configMesh = form->configurationSpaceMesh();
        FunctionPtr E_soln = Function::solution(form->configurationSpaceFormulation()->E_fieldVar(0), form->configurationSpaceSolution());
        
        // Evaluate just inside the slab end, rather than exactly at t1(), to avoid
        // floating-point / point-location boundary ambiguity at the time-slab boundary.
        const double tEval = std::nextafter(form->t1(), form->t0());
        double E_left = E_soln->evaluate(configMesh, x0, tEval); // when called with mesh arg, evaluate() locates the owning rank, evaluates there, and then MPI-communicates the result to all (without mesh arg, it will silently get a wrong (0.0) answer on some ranks!)

        if (accuracyDiagnostics)
        {
          // integrals over the slab (phase space for f; configuration space-time for E^2, Jx); all collective
          const int cubatureEnrichment = 2;
          const double fIntegral   = f_soln->integrate(form->vlasovMesh(), cubatureEnrichment);
          const double E2Integral  = (E_soln * E_soln)->integrate(configMesh, cubatureEnrichment);
          // the tensor-native moment functions are only defined at the configuration cubature points they were sampled on
          const double JxIntegral  = Jx->integrate(configMesh, 0);
          const double nIntegral   = density->integrate(configMesh, 0);
          if (rank == 0)
          {
            std::cout << std::setprecision(10);
            std::cout << "ACCURACY slab=" << timeSlabOrdinal << " int_f=" << fIntegral << " int_E2=" << E2Integral
                      << " int_Jx=" << JxIntegral << " int_n=" << nIntegral << " E0_end=" << E_left << std::endl;
            std::cout << std::setprecision(6);
          }
          reportChargeBalance(form, speciesOrdinal, timeSlabOrdinal);
        }
        
//        {
//          // DEBUGGING:
//          std::cout << "On rank " << rank << ", E_left: " << E_left << std::endl;
//        }
        
        if (spaceChargeLimitedEmission)
        {
          if (rank == 0)
          {
            if (emissionProfile == Teuchos::null)
            {
              std::cout << "E(0) at final time is " << E_left << " (" << E_left / E0 << " E0); emitted density "
                        << fM_u0->get_n() / n0 << " n0 (space-charge-limited emission).\n";
            }
            else
            {
              // slab-start, slab-mean, and slab-end emitted density, and the slab-end field
              std::cout << "E(0) at final time is " << E_left << " (" << E_left / E0 << " E0); emitted density "
                        << emissionProfile->valueAtS(0.0) / n0 << " -> " << emissionProfile->valueAtS(1.0) / n0
                        << " n0 (mean " << emissionProfile->mean() / n0 << " n0; space-charge-limited emission, degree " << emissionProfile->degree() << ").\n";
            }
          }
        }
        else
        {
        // reduce the inflow current when E_left / E0 gets small -- want to avoid/mitigate virtual cathode creation.
        const double lowerThreshold = taperLowerThreshold; // turn off once we get here
        const double upperThreshold = taperUpperThreshold; // start tapering here
        double ratio = E_left / E0; // E0 is negative -> if E_left is negative, ratio will be positive
        if (!taperInjection)
        {
          ratio = 1.0;
        }
        else if (ratio < lowerThreshold)
        {
          ratio = 0;
        }
        else if (ratio > upperThreshold)
        {
          ratio = 1;
        }
        else
        {
          // shift and scale so that ratio will be 1 at upperThreshold, and 0 at lower
          ratio = (ratio - lowerThreshold) / (upperThreshold - lowerThreshold);
        }
        double n = n0 * ratio;
        
        fM_u0->set_n(n);
        
        if (rank == 0)
        {
          double percent = int(ratio * 10000) / 100.0; // keep two digits after the decimal point
          double upperThresholdPercent = int(upperThreshold * 100);
          double lowerThresholdPercent = int(lowerThreshold * 100);
          std::cout << "E(0) at final time is " << E_left << "; setting injection current to " << percent << "%";
          std::cout << (taperInjection ? ".\n" : " (injection taper disabled).\n");
          double EPercent = int(E_left / E0 * 100);
          if (!taperInjection)
          {
            // no taper messages
          }
          else if (ratio >= 1)
          {
            std::cout << "Will begin reducing injection current once E(0) is at " << upperThresholdPercent << "% of initial E(0) value (now at ";
            std::cout << EPercent << "%)\n";
          }
          else if (ratio > 0)
          {
            std::cout << "Will turn off injection once E(0) is at " << lowerThresholdPercent << "% of initial E(0) value (now at ";
            std::cout << EPercent << "%)\n";
          }
          else
          {
            std::cout << "Injection is off: E(0) is below " << lowerThresholdPercent << "% of initial E(0) value (now at " << EPercent << "%)\n";
          }
        }
        } // !spaceChargeLimitedEmission
        
        // clear solution-backed diagnostic functions before advancing slabs to avoid stale listener / solution lifetimes
        Jx = Teuchos::null;
        Jz = Teuchos::null;
        vx_rel_mean = Teuchos::null;
        vz_rel_mean = Teuchos::null;
        vx_rel_mean_clipped = Teuchos::null;
        vz_rel_mean_clipped = Teuchos::null;
        density = Teuchos::null;
        velocity = Teuchos::null;
        velocity_z = Teuchos::null;
        potential = Teuchos::null;
        f_soln = Teuchos::null;

        // next time slab
        auto timingNextTimeSlabStart = timing.now();
        if (emissionProfile != Teuchos::null) emissionProfile->advanceToNextSlab(form->t1(), form->t1() + tWidth);
        form = form->nextTimeSlab(tWidth, tElements);
        if (vlasovCellBatchSize > 0) form->vlasovSolution()->setCellBatchSize(vlasovCellBatchSize); // the new slab has new solutions
        timing.logDuration("next_time_slab", timing.elapsedSince(timingNextTimeSlabStart),
                           {{"completed_slab", std::to_string(timeSlabOrdinal)}});
        if (timing.enabled()) form->vlasovBF()->setOptimalTestTimingCallback(timingOptimalTestTimingCallback); // the substep profile callback is carried by nextTimeSlab()
        
        {
          // solutions have been recreated for the new slab.  We need to update anything that depends on the solution.
          potential = Function::solution(form->configurationSpaceFormulation()->VE_fieldVar(), form->configurationSpaceSolution());
          density = Teuchos::null;
          velocity = Teuchos::null;
          velocity_z = Teuchos::null;
          Jx = Teuchos::null;
          Jz = Teuchos::null;
          vx_rel_mean = Teuchos::null;
          vz_rel_mean = Teuchos::null;
          vx_rel_mean_clipped = Teuchos::null;
          vz_rel_mean_clipped = Teuchos::null;
          f_soln = Function::solution(form->f(speciesOrdinal), form->vlasovSolution());
        }
      }
    }
    else // useAdaptivity = true
    {
      for (int timeSlabOrdinal=0; timeSlabOrdinal<numTimeSlabs; timeSlabOrdinal++)
      {
        Teuchos::RCP<HDF5Exporter> maxwellVizSlab, maxwellVizSlabFinalRef;
        
        Teuchos::RCP<PhaseSpaceVisualization> vlasovVizSlab, vlasovVizSlabFinalRef;
        
        const bool exportVlasov = false; // PhaseSpaceVisualization is not working in 1D1T2V -- unclear where the issue lies.
        
        if (saveViz)
        {
          std::string  vlasovSlabStr = vizName( vlasovSS.str() + "_slab" + to_string(timeSlabOrdinal));
          std::string maxwellSlabStr = vizName(maxwellSS.str() + "_slab" + to_string(timeSlabOrdinal));
          
          if (exportVlasov)
          {
            vlasovVizSlab = Teuchos::rcp( new PhaseSpaceVisualization( form->vlasovSolution(), form->f(0), vlasovSlabStr, directoryPath));
          }
          maxwellVizSlab = Teuchos::rcp(new HDF5Exporter (form->configurationSpaceMesh(), maxwellSlabStr, directoryPath) );
        }
        
        if (rank == 0)
        {
          std::cout << "*******************************************************************\n";
          std::cout << "*                     Starting Time Slab " << timeSlabOrdinal;
          if      (timeSlabOrdinal < 10)   std::cout << "                        *\n";
          else if (timeSlabOrdinal < 100)  std::cout << "                       *\n";
          else if (timeSlabOrdinal < 1000) std::cout << "                      *\n";
          else                             std::cout << "                     *\n";
          std::cout << "*******************************************************************\n";
        }
        RefinementStrategyPtr refStrategy;
        
        if (doerflerTarget <= 0)
        {
          refStrategy = Teuchos::rcp(new RefinementStrategy(form->vlasovSolution(), refinementThreshold));
          if (!useBoxMesh) refStrategy->setMaxElements(maxElements); // allow unrefinements (not supported on box meshes)
        }
        else
        {
          ErrorIndicatorPtr errorIndicator = ErrorIndicator::energyErrorIndicator(form->vlasovSolution());
          
          refStrategy = Teuchos::rcp(new DoerflerRefinementStrategy(errorIndicator, doerflerTarget) );
        }
        
        if (s_boxAnisotropicAdaptivity)
        {
          // bisect each marked cell only in the directions in which f is least resolved there
          MeshPtr vlasovMesh = form->vlasovMesh();
          FunctionPtr fSolution = Function::solution(form->f(), form->vlasovSolution());
          const double anisotropyThreshold = s_boxAnisotropyThreshold;
          // At the slab's initial time the incoming f is the data (minus the outward flux t_n there): on piecewise-constant
          // cells the indicator measures the jump in t against it, without which a cell spanning the slab in t would have
          // no jump in t at all.
          const int timeDirection = 1; // (x, t, u_x, u_z)
          const bool weightFluxesBySideParity = true;
          const std::map<int,FunctionPtr> boundaryData = {{2 * timeDirection, -Function::solution(form->t_n_hat(0), form->vlasovSolution(), weightFluxesBySideParity)}};
          refStrategy->setCellRefiner([vlasovMesh, fSolution, anisotropyThreshold, boundaryData](std::vector<GlobalIndexType> &cellIDs) {
            fSolution->importCellData(cellIDs);
            refineInDirections(vlasovMesh, BoxGDA::anisotropicRefinementMasks(vlasovMesh, fSolution, cellIDs, anisotropyThreshold, ~0u, boundaryData));
            return static_cast<int>(cellIDs.size());
          });
          if (s_hpAdaptivity)
          {
            refStrategy->setIneligibleCells([vlasovMesh, fSolution, anisotropyThreshold, boundaryData]() {
              return hpSaturatedCells(vlasovMesh, [&](const std::vector<GlobalIndexType> &cells) {
                return BoxGDA::anisotropicRefinementMasks(vlasovMesh, fSolution, cells, anisotropyThreshold, ~0u, boundaryData);
              });
            });
          }
        }
        
        double energyError;
        auto energyErrorFunction = EnergyErrorFunction::energyErrorFunction(form->vlasovSolution());
        
        const int maxRefinementsLaterSlabs = maxRefinements;
        if ((timeSlabOrdinal == 0) && (maxRefinementsFirstSlab >= 0))
        {
          maxRefinements = maxRefinementsFirstSlab; // restored after this slab's refinement loop
        }
        if (timeSlabOrdinal == numTimeSlabs - 1)
        {
          // final time slab
          maxRefinements = maxRefinementsFinalSlab;
          relErrorTarget = relErrorTargetFinalSlab;
        }
        
        const int maxRefinementsBeforeDofLimit = maxRefinements; // restored after this slab's refinement loop
        for (int refinementNumber=0; refinementNumber<=maxRefinements; refinementNumber++)
        {
          auto numVlasovDofs = form->vlasovSolution()->mesh()->numGlobalDofs();
          if ((maxVlasovDofs >= 0) && (refinementNumber < maxRefinements) && ((long long)numVlasovDofs >= maxVlasovDofs))
          {
            // this solve is the slab's last (with the final tolerances)
            if (rank == 0)
            {
              std::cout << "Time slab " << timeSlabOrdinal << ": " << numVlasovDofs << " Vlasov dofs reaches --maxVlasovDofs=" << maxVlasovDofs
                        << "; no further refinement in this slab.\n";
            }
            maxRefinements = refinementNumber;
          }
          if (numVlasovDofs > maxDofsForDirectSolve)
          {
            if (rank == 0)
            {
              std::cout << "numVlasovDofs = " << numVlasovDofs << "; setting useGeometricMultigrid to true.\n";
            }
            form->setUseGeometricMultigrid(true);
          }
          else
          {
            if (rank == 0)
            {
              std::cout << "numVlasovDofs = " << numVlasovDofs << "; setting useGeometricMultigrid to false.\n";
            }
            form->setUseGeometricMultigrid(false);
          }
          if (refinementNumber < maxRefinements)
          {
            // at least one refinement left; use coarse tolerances
            form->setIterativeSolveTolerances(cgTolsCoarse);
            form->setIterativeSolveMaxIterations(coarseIterativeSolveMaxIters);
            form->setFixedPointTolerance(coarseFixedPointTol);
            form->setFixedPointMinSubsteps(coarseMinSubsteps);
            form->setFixedPointMaxSubsteps(coarseMaxSubsteps);
          }
          else
          {
            form->setIterativeSolveTolerances(cgTols);
            form->setIterativeSolveMaxIterations(iterativeSolveMaxIters);
            form->setFixedPointTolerance(fixedPointTol);
            form->setFixedPointMinSubsteps(minSubsteps);
            form->setFixedPointMaxSubsteps(maxSubsteps);
          }
          
          auto timingAdaptiveSolveStart = timing.now();
          form->solve();
          {
            auto fields = timingMeshStats(form);
            fields.push_back({"slab", std::to_string(timeSlabOrdinal)});
            fields.push_back({"refinement", std::to_string(refinementNumber)});
            fields.push_back({"memory_hwm_gb", timingString(memoryHighWaterMarkInGigabytes())});
            timing.logDuration("adaptive_slab_solve", timing.elapsedSince(timingAdaptiveSolveStart), fields);
          }
          
          if (rank == 0)
          {
            double memoryHWM_GB = memoryHighWaterMarkInGigabytes();
            std::cout << "Time slab " << timeSlabOrdinal << ", refinement " << refinementNumber << ", memory HWM (rank 0): " << memoryHWM_GB << " GB\n";
          }
          
          auto timingAdaptiveMomentUpdateStart = timing.now();
          const auto &configurationCellIDSet = form->configurationSpaceMesh()->cellIDsInPartition();
          std::vector<GlobalIndexType> configurationCellIDs(configurationCellIDSet.begin(), configurationCellIDSet.end());
          const int velocityQuadratureDegree = (momentVelocityQuadratureDegree > 0) ? momentVelocityQuadratureDegree : 0; // 0: per cell
          auto vlasovMoments = computeVlasovMomentsByPhaseSpaceCell1D2V(configurationCellIDs,
                                                                        form->configurationSpaceMesh(),
                                                                        form->vlasovSolution(),
                                                                        form->f(speciesOrdinal),
                                                                        velocityQuadratureDegree,
                                                                        true,
                                                                        cScaled);
          const int numTensorEntries = vlasovMoments.numConfigurationCells * vlasovMoments.numPointsPerConfigurationCell;
          std::vector<double> n0Values(numTensorEntries, n0);
          auto tensorMomentData = TensorMaxwell1D2VMomentAdapter::buildRHSMomentData(vlasovMoments.numConfigurationCells,
                                                                                    vlasovMoments.numPointsPerConfigurationCell,
                                                                                    {q},
                                                                                    eps0,
                                                                                    {vlasovMoments.moments},
                                                                                    n0Values);
          auto rhoRHS = TensorMaxwellRHSFunctionAdapter::rhoRHSFunction(tensorMomentData);
          density = (eps0 / q) * rhoRHS + Function::constant(n0);
          Jx = TensorMaxwellRHSFunctionAdapter::JxFunction(tensorMomentData);
          Jz = TensorMaxwellRHSFunctionAdapter::JzFunction(tensorMomentData);
          vx_rel_mean = Jx / (q * density);
          vz_rel_mean = Jz / (q * density);
          velocity = vx_rel_mean;
          velocity_z = vz_rel_mean;
          vx_rel_mean_clipped = vx_rel_mean;
          vz_rel_mean_clipped = vz_rel_mean;
          timing.logDuration("adaptive_moment_update", timing.elapsedSince(timingAdaptiveMomentUpdateStart),
                             {{"slab", std::to_string(timeSlabOrdinal)},
                              {"refinement", std::to_string(refinementNumber)},
                              {"moment_backend", "tensor_native"},
                              {"local_config_cells", std::to_string(vlasovMoments.numConfigurationCells)},
                              {"points_per_cell", std::to_string(vlasovMoments.numPointsPerConfigurationCell)},
                              {"velocity_points", std::to_string(vlasovMoments.numVelocityPoints)},
                              {"velocity_quadrature_degree", (velocityQuadratureDegree > 0) ? std::to_string(velocityQuadratureDegree) : std::string("per_cell")}});
          
          energyError = refStrategy->computeTotalEnergyError(); // forces update to energyErrorFunction
          
          RieszRepPtr f_rieszRep;
          
          {
            std::map<int, FunctionPtr> f_map;
            auto f_var = form->f(0); // 0: species ordinal
            f_map[f_var->ID()] = Function::solution(f_var, form->vlasovSolution());
            auto f_functional = form->vlasovBF()->testFunctional(f_map); // bilinear form evaluated at the f solution
            f_rieszRep  = RieszRep::rieszRep(form->vlasovMesh(), form->vlasovSolution()->ip(),  f_functional);
          }
          
          RieszRepPtr tn_rieszRep;
          {
            std::map<int, FunctionPtr> tn_map;
            auto tn_var = form->t_n_hat(0); // 0: species ordinal
            const bool weightFluxesBySideParity = true;
            tn_map[tn_var->ID()] = Function::solution(tn_var, form->vlasovSolution(), weightFluxesBySideParity);
            auto tn_functional = form->vlasovBF()->testFunctional(tn_map); // bilinear form evaluated at the tn solution
            tn_rieszRep = RieszRep::rieszRep(form->vlasovMesh(), form->vlasovSolution()->ip(), tn_functional);
          }
          double  f_norm =  f_rieszRep->getNorm();
          double tn_norm = tn_rieszRep->getNorm();
          double total_norm = sqrt(f_norm * f_norm + tn_norm * tn_norm);
          double relEnergyError = energyError / total_norm;
          
          bool errorTargetMet = (relEnergyError < relErrorTarget);
          
          if (rank == 0)
          {
            std::cout << "\n********************************************************************************\n";
            std::cout << "Time slab " << timeSlabOrdinal << ", ";
            std::cout << "solution after refinement " << refinementNumber << ": relative error " << relEnergyError * 100.0 << "%" << std::endl;
            if (errorTargetMet && (refinementNumber < maxRefinements))
            {
              std::cout << "Energy error target met; will perform one more solve with tightened tolerances.\n";
            }
            std::cout << "********************************************************************************\n\n";
          }
          if (accuracyDiagnostics) reportChargeBalance(form, speciesOrdinal, timeSlabOrdinal, refinementNumber); // the trend as the mesh adapts
          
          if (errorTargetMet && (refinementNumber < maxRefinements))
          {
            form->setIterativeSolveTolerances(cgTols);
            form->setIterativeSolveMaxIterations(iterativeSolveMaxIters);
            form->setFixedPointTolerance(fixedPointTol);
            form->setFixedPointMinSubsteps(minSubsteps);
            form->setFixedPointMaxSubsteps(maxSubsteps);
            auto timingAdaptiveResolveStart = timing.now();
            form->solve();
            timing.logDuration("adaptive_slab_resolve", timing.elapsedSince(timingAdaptiveResolveStart),
                               {{"slab", std::to_string(timeSlabOrdinal)},
                                {"refinement", std::to_string(refinementNumber)}});
            
            energyError = refStrategy->computeTotalEnergyError(); // forces update to energyErrorFunction
            f_rieszRep->computeRieszRep(); // recompute now that we've solved to tighter tolerance
            f_norm = f_rieszRep->getNorm();
            tn_rieszRep->computeRieszRep();
            tn_norm = tn_rieszRep->getNorm();
            total_norm = sqrt(f_norm * f_norm + tn_norm * tn_norm);
            relEnergyError = energyError / total_norm;
            errorTargetMet = (relEnergyError < relErrorTarget);
            
            if (rank == 0)
            {
              std::cout << "\n*******************************************************************\n";
              std::cout << "After re-solve, relative error " << relEnergyError * 100.0 << "%" << std::endl;
              if ( !errorTargetMet )
              {
                std::cout << "New error does not meet target; will not yet exit refinement loop early.\n";
              }
              std::cout << "*******************************************************************\n\n";
            }
          }
                    
          if (saveViz)
          {
            // (moment-derived functions cannot be evaluated by the exporter; see the uniform-mesh export above)
            maxwellVizSlab->exportSolution(form->configurationSpaceSolution(), {cellIDFunction}, {"cell ID (Maxwell)"}, refinementNumber);
            if (exportVlasov)
            {
              vlasovVizSlab->exportTimeStep(refinementNumber);
            }
          }
          
          if (!errorTargetMet && (refinementNumber < maxRefinements))
          {
            auto timingAdaptiveRefinementStart = timing.now();
            refStrategy->refine(rank==0);
            
            // need to repartition and rebuild the physical mesh now (RefStrategy was repartitioning and rebuilding phase space mesh without giving physical mesh a chance to do so).
            form->configurationSpaceMesh()->repartitionAndRebuild();
            timing.logDuration("adaptive_refinement", timing.elapsedSince(timingAdaptiveRefinementStart),
                               {{"slab", std::to_string(timeSlabOrdinal)},
                                {"refinement", std::to_string(refinementNumber)}});
            auto maxwellElementCount = form->configurationSpaceMesh()->numActiveElements();
            auto maxwellDofCount     = form->configurationSpaceMesh()->numGlobalDofs();
            if (rank == 0)
            {
              std::cout << "Maxwell mesh has " << maxwellElementCount << " active elements and " << maxwellDofCount << " global degrees of freedom.\n";
            }
          }
          else
          {
            if (saveViz)
            {
              std::string  vlasovSlabStr = vizName("finalRef" + vlasovSS.str() + "_slab" + to_string(timeSlabOrdinal));
              std::string maxwellSlabStr = vizName("finalRef" + maxwellSS.str() + "_slab" + to_string(timeSlabOrdinal));
              
              if (exportVlasov)
              {
                vlasovVizSlabFinalRef = Teuchos::rcp( new PhaseSpaceVisualization( form->vlasovSolution(), form->f(0), vlasovSlabStr, directoryPath));
              }
              maxwellVizSlabFinalRef = Teuchos::rcp(new HDF5Exporter (form->configurationSpaceMesh(), maxwellSlabStr, directoryPath) );
              
              const int refNumber = 0; // "time" for ParaView
              const int defaultNum1DPoints = 2 * H1Order;
              // As for the uniform-mesh export above: the tensor-native moment functions are defined only at the
              // configuration-space cubature points of the rank-local cells they were sampled on, so the exporter cannot
              // evaluate them; export the Maxwell solution fields only.
              maxwellVizSlabFinalRef->exportSolution(form->configurationSpaceSolution(), {cellIDFunction}, {"cell ID (Maxwell)"}, refNumber, defaultNum1DPoints);
              
              if (exportVlasov)
              {
                vlasovVizSlabFinalRef->exportTimeStep(refNumber, defaultNum1DPoints);
              }
            }
            break; // exits loop early if error target met
          }
        } // refinement loop
        maxRefinements = maxRefinementsBeforeDofLimit;
        if ((timeSlabOrdinal == 0) && (timeSlabOrdinal < numTimeSlabs - 1)) maxRefinements = maxRefinementsLaterSlabs;
        {
          // The same per-slab diagnostics as the uniform-mesh branch writes, on the slab's final (adapted) mesh.
          const int diagnosticVelocityQuadratureDegree = (momentVelocityQuadratureDegree > 0) ? momentVelocityQuadratureDegree : 0; // 0: per cell
          if (densityDiagnostic)
          {
            const std::string densityPath = outputDir + "/density_slab" + to_string(timeSlabOrdinal) + ".csv";
            writeDensityDiagnostic(densityPath, form, speciesOrdinal, densityDiagnosticPointsPerDim, diagnosticVelocityQuadratureDegree, cScaled, q);
            if (rank == 0) std::cout << "Wrote density diagnostic to " << densityPath << ".\n";
          }
          if (phaseSpaceDiagnostic)
          {
            int pointsPerDim = phaseSpaceDiagnosticPointsPerDim;
            if (pointsPerDim < 2)
            {
              int fDegree = 0;
              for (GlobalIndexType cellID : form->vlasovMesh()->cellIDsInPartition())
              {
                fDegree = std::max(fDegree, form->vlasovMesh()->getElementType(cellID)->trialOrderPtr->getBasis(form->f(speciesOrdinal)->ID())->getDegree());
              }
              pointsPerDim = MPIWrapper::max(form->vlasovMesh()->Comm(), fDegree) + 1;
            }
            const bool writeSamples = phaseSpaceDiagnosticAllSlabs || (phaseSpaceDiagnosticSlabs.count(timeSlabOrdinal) > 0);
            writePhaseSpaceDiagnostic(form, speciesOrdinal, pointsPerDim, writeSamples,
                                      outputDir + "/phase_slab" + to_string(timeSlabOrdinal), outputDir + "/phase_reductions.csv",
                                      timeSlabOrdinal, phaseSpaceDiagnosticXNear);
            // f at the slab's initial time, to compare with the previous slab's final f: charge lost in the transfer shows here
            writePhaseSpaceDiagnostic(form, speciesOrdinal, pointsPerDim, false, "", outputDir + "/phase_reductions_start.csv",
                                      timeSlabOrdinal, phaseSpaceDiagnosticXNear, true);
          }
          if (accuracyDiagnostics)
          {
            auto diagnosticConfigMesh = form->configurationSpaceMesh();
            FunctionPtr E_diagnostic = Function::solution(form->configurationSpaceFormulation()->E_fieldVar(0), form->configurationSpaceSolution());
            FunctionPtr f_diagnostic = Function::solution(form->f(speciesOrdinal), form->vlasovSolution());
            const double tEval = std::nextafter(form->t1(), form->t0());
            const double E_left = E_diagnostic->evaluate(diagnosticConfigMesh, x0, tEval);
            const int cubatureEnrichment = 2;
            const double fIntegral  = f_diagnostic->integrate(form->vlasovMesh(), cubatureEnrichment);
            const double E2Integral = (E_diagnostic * E_diagnostic)->integrate(diagnosticConfigMesh, cubatureEnrichment);
            // the tensor-native moment functions are only defined at the configuration cubature points they were sampled on
            const double JxIntegral = (Jx != Teuchos::null) ? Jx->integrate(diagnosticConfigMesh, 0) : 0.0;
            const double nIntegral  = (density != Teuchos::null) ? density->integrate(diagnosticConfigMesh, 0) : 0.0;
            if (rank == 0)
            {
              std::cout << std::setprecision(10);
              std::cout << "ACCURACY slab=" << timeSlabOrdinal << " int_f=" << fIntegral << " int_E2=" << E2Integral
                        << " int_Jx=" << JxIntegral << " int_n=" << nIntegral << " E0_end=" << E_left
                        << " vlasov_elements=" << form->vlasovMesh()->numActiveElements() << " vlasov_dofs=" << form->vlasovMesh()->numGlobalDofs() << std::endl;
              std::cout << std::setprecision(6);
            }
            reportChargeBalance(form, speciesOrdinal, timeSlabOrdinal);
          }
        }
        
        if (timeSlabOrdinal < numTimeSlabs - 1)
        {
          // clear solution-backed diagnostic functions before advancing slabs to avoid stale listener / solution lifetimes
          Jx = Teuchos::null;
          Jz = Teuchos::null;
          vx_rel_mean = Teuchos::null;
          vz_rel_mean = Teuchos::null;
          vx_rel_mean_clipped = Teuchos::null;
          vz_rel_mean_clipped = Teuchos::null;
          density = Teuchos::null;
          velocity = Teuchos::null;
          velocity_z = Teuchos::null;
          potential = Teuchos::null;
          f_soln = Teuchos::null;

          // next time slab
          auto timingNextTimeSlabStart = timing.now();
          form = form->nextTimeSlab(tWidth, tElements);
          if (vlasovCellBatchSize > 0) form->vlasovSolution()->setCellBatchSize(vlasovCellBatchSize); // the new slab has new solutions
          timing.logDuration("next_time_slab", timing.elapsedSince(timingNextTimeSlabStart),
                             {{"completed_slab", std::to_string(timeSlabOrdinal)}});
          if (timing.enabled()) form->vlasovBF()->setOptimalTestTimingCallback(timingOptimalTestTimingCallback); // the substep profile callback is carried by nextTimeSlab()
          
          {
            // solutions have been recreated for the new slab.  We need to update anything that depends on the solution.
            potential = Function::solution(form->configurationSpaceFormulation()->VE_fieldVar(), form->configurationSpaceSolution());
            density = Teuchos::null;
            velocity = Teuchos::null;
            velocity_z = Teuchos::null;
            Jx = Teuchos::null;
            Jz = Teuchos::null;
            vx_rel_mean = Teuchos::null;
            vz_rel_mean = Teuchos::null;
            vx_rel_mean_clipped = Teuchos::null;
            vz_rel_mean_clipped = Teuchos::null;
            f_soln = Function::solution(form->f(speciesOrdinal), form->vlasovSolution());
            
            bcFunctionsToResolve = bcFunctions(form, f_leftInflow);
          }
          
          // refine the new slab to ensure resolution of the BC.
          auto timingAdaptiveBCRefinementStart = timing.now();
          refineForBC(form->vlasovSolutionPreviousSubstep(), form->t_n_hat(), bcFunctionsToResolve, maxElements, bcResolutionTolerance);
          // need to repartition and rebuild the physical mesh now (RefStrategy was repartitioning and rebuilding phase space mesh without giving physical mesh a chance to do so).
          form->configurationSpaceMesh()->repartitionAndRebuild();
          timing.logDuration("adaptive_bc_refinement", timing.elapsedSince(timingAdaptiveBCRefinementStart),
                             {{"slab", std::to_string(timeSlabOrdinal + 1)}});
          if (rank == 0)
          {
            std::cout << "Physical mesh has " << form->configurationSpaceMesh()->numActiveElements() << " elements.\n";
          }
        }
      } // timeSlabOrdinal loop
      
    } // end time slab + useAdaptivity

    timing.logDuration("total", timing.elapsedSince(timingTotalStart));
    if (timeMonitorSummary)
    {
      Teuchos::TimeMonitor::summarize(std::cout, false, true, false, Teuchos::Union);
    }
  }
  
  const bool printAllocationReport = (rank == 0);
  Camellia::finalize(printAllocationReport);
  
  return 0;
}
