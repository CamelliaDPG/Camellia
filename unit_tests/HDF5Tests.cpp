//
// HDF5Tests: the Camellia::HDF5 wrapper.
//

#include "Teuchos_UnitTestHarness.hpp"

#include "Camellia_HDF5.hpp"
#include "MPIWrapper.h"

#include <cstdio>
#include <string>

using namespace Camellia;

namespace
{
TEUCHOS_UNIT_TEST( HDF5, LongStringRoundTrip )
{
  // Read(std::string) used a 160-byte stack buffer; longer strings overflowed it
  Teuchos_CommPtr comm = MPIWrapper::TeuchosCommWorld();
  const std::string filename = "HDF5Tests_LongStringRoundTrip.h5";
  std::string longString;
  for (int i = 0; i < 300; i++) longString += (char)('a' + (i % 26));
  const std::string shortString = "short";
  {
    HDF5 file(comm);
    file.Create(filename);
    file.Write("strings", "long", longString);
    file.Write("strings", "short", shortString);
    file.Close();
  }
  {
    HDF5 file(comm);
    file.Open(filename, H5F_ACC_RDONLY);
    std::string longRead, shortRead;
    file.Read("strings", "long", longRead);
    file.Read("strings", "short", shortRead);
    file.Close();
    TEST_EQUALITY(longRead, longString);
    TEST_EQUALITY(shortRead, shortString);
  }
  comm->barrier();
  if (comm->getRank() == 0) std::remove(filename.c_str());
}
} // namespace
