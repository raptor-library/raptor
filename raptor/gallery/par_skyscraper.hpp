// Copyright (c) 2015-2017, RAPtor Developer Team
// License: Simplified BSD, http://opensource.org/licenses/BSD-2-Clause

#ifndef RAPTOR_GALLERY_PAR_SKYSCRAPER_HPP_
#define RAPTOR_GALLERY_PAR_SKYSCRAPER_HPP_

#include "raptor/core/par_matrix.hpp"

namespace raptor
{

// Build an n-by-n grid-size Poisson problem with Dirichlet boundaries and
// a 20-by-20 block field of coefficients from 10^-p to 10^p
ParCSRMatrix* par_skyscraper(int n, int p = 3);

} // namespace raptor

#endif
