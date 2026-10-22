// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-License-Identifier: Apache-2.0

//@HEADER
// ***************************************************
//
// HPCG: High Performance Conjugate Gradient Benchmark
//
// Contact:
// Michael A. Heroux ( maherou@sandia.gov)
// Jack Dongarra     (dongarra@eecs.utk.edu)
// Piotr Luszczek    (luszczek@eecs.utk.edu)
//
// ***************************************************
//@HEADER

/*!
  @file GenerateProblem.cpp

  HPCG routine
  */

#ifndef HPCG_NO_MPI
#include <mpi.h>
#endif

#ifndef HPCG_NO_OPENMP
#include <omp.h>
#endif

#include "GenerateProblem.hpp"
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#ifdef HPCG_DETAILED_DEBUG
#include "hpcg.hpp"
#endif

template <typename T>
static std::unique_ptr<T, void (*)(void *)> AllocateAligned(std::size_t count) {
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
    throw std::bad_alloc();
  void * memory = nullptr;
  if (posix_memalign(&memory, 16, count * sizeof(T)) != 0)
    throw std::bad_alloc();
  return std::unique_ptr<T, void (*)(void *)>(static_cast<T *>(memory), &std::free);
}


/*!
  Routine to generate a sparse matrix, right hand side, initial guess, and exact solution.

  @param[in]  A        The generated system matrix
  @param[inout] b      The newly allocated and generated right hand side vector (if b!=0 on entry)
  @param[inout] x      The newly allocated solution vector with entries set to 0.0 (if x!=0 on entry)
  @param[inout] xexact The newly allocated solution vector with entries set to the exact solution (if the xexact!=0 non-zero on entry)

  @see GenerateGeometry
  */

void GenerateProblem(SparseMatrix & A, Vector * b, Vector * x, Vector * xexact) {
	// Make local copies of geometry information.  Use global_int_t since the RHS products in the calculations
	// below may result in global range values.
	global_int_t nx = A.geom->nx;
	global_int_t ny = A.geom->ny;
	global_int_t nz = A.geom->nz;
	global_int_t gnx = A.geom->gnx;
	global_int_t gny = A.geom->gny;
	global_int_t gnz = A.geom->gnz;
	global_int_t gix0 = A.geom->gix0;
	global_int_t giy0 = A.geom->giy0;
	global_int_t giz0 = A.geom->giz0;

	local_int_t localNumberOfRows = nx*ny*nz; // This is the size of our subblock
	// If this assert fails, it most likely means that the local_int_t is set to int and should be set to long long
	assert(localNumberOfRows>0); // Throw an exception of the number of rows is less than zero (can happen if int overflow)
	local_int_t numberOfNonzerosPerRow = 27; // We are approximating a 27-point finite element/volume/difference 3D stencil

	global_int_t totalNumberOfRows = gnx*gny*gnz; // Total number of grid points in mesh
	// If this assert fails, it most likely means that the global_int_t is set to int and should be set to long long
	assert(totalNumberOfRows>0); // Throw an exception of the number of rows is less than zero (can happen if int overflow)

	// Allocate arrays that are of length localNumberOfRows
	const std::size_t rows = static_cast<std::size_t>(localNumberOfRows);
	const std::size_t width = static_cast<std::size_t>(numberOfNonzerosPerRow);
	if (rows > std::numeric_limits<std::size_t>::max() / width)
		throw std::bad_alloc();
	const std::size_t entries = rows * width;
	auto nonzerosOwner = AllocateAligned<char>(rows);
	auto mtxIndGOwner = AllocateAligned<global_int_t *>(rows);
	auto mtxIndLOwner = AllocateAligned<local_int_t *>(rows);
	auto matrixValuesOwner = AllocateAligned<double *>(rows);
	auto matrixDiagonalOwner = AllocateAligned<double *>(rows);
	char * nonzerosInRow = nonzerosOwner.get();
	global_int_t ** mtxIndG = mtxIndGOwner.get();
	local_int_t ** mtxIndL = mtxIndLOwner.get();
	double ** matrixValues = matrixValuesOwner.get();
	double ** matrixDiagonal = matrixDiagonalOwner.get();

	auto mtxIndLData = AllocateAligned<local_int_t>(entries);
	auto matrixValuesData = AllocateAligned<double>(entries);
	auto mtxIndGData = AllocateAligned<global_int_t>(entries);

	A.localToGlobalMap.resize(localNumberOfRows);
	if (b!=0) InitializeVector(*b, localNumberOfRows);
	if (x!=0) InitializeVector(*x, localNumberOfRows);
	if (xexact!=0) InitializeVector(*xexact, localNumberOfRows);
	double * bv = 0;
	double * xv = 0;
	double * xexactv = 0;
	if (b!=0) bv = b->values; // Only compute exact solution if requested
	if (x!=0) xv = x->values; // Only compute exact solution if requested
	if (xexact!=0) xexactv = xexact->values; // Only compute exact solution if requested
	// Use a parallel loop to do initial assignment:
	// distributes the physical placement of arrays of pointers across the memory system
#ifndef HPCG_NO_OPENMP
#pragma omp parallel for
#endif
	for (local_int_t i=0; i< localNumberOfRows; ++i) {
		matrixValues[i] = 0;
		matrixDiagonal[i] = 0;
		mtxIndG[i] = 0;
		mtxIndL[i] = 0;
	}

	mtxIndL[0] = mtxIndLData.get();
	matrixValues[0] = matrixValuesData.get();
	mtxIndG[0] = mtxIndGData.get();
	for (local_int_t i=1; i< localNumberOfRows; ++i) {
		const std::size_t offset = static_cast<std::size_t>(i) * width;
		mtxIndL[i] = mtxIndL[0] + offset;
		matrixValues[i] = matrixValues[0] + offset;
		mtxIndG[i] = mtxIndG[0] + offset;
	}

	local_int_t localNumberOfNonzeros = 0;
#ifndef HPCG_NO_OPENMP
#pragma omp parallel for reduction(+:localNumberOfNonzeros)
#endif
	for ( local_int_t i = 0; i < localNumberOfRows; i++ ) {
		local_int_t ix = i % nx;
		local_int_t iz = i / (nx*ny);
		local_int_t iy = (i / nx) - (iz*ny);

		global_int_t giz = giz0 + iz;
		global_int_t giy = giy0 + iy;
		global_int_t gix = gix0 + ix;

		global_int_t currentGlobalRow = gix + giy*gnx + giz*gnx*gny;
		local_int_t currentLocalRow = i;

		// GenerateProblem avoids constructing the synchronized global-to-local map.
		// When MPI is enabled, SetupHalo calculates the needed local indices from
		// the fixed grid order.
		A.localToGlobalMap[currentLocalRow] = currentGlobalRow;

#ifdef HPCG_DETAILED_DEBUG
		HPCG_fout << " rank, globalRow, localRow = " << A.geom->rank << " " << currentGlobalRow << " " << currentLocalRow << std::endl;
#endif

		char numberOfNonzerosInRow = 0;
		double *currentValuePointer = matrixValues[currentLocalRow]; // Pointer to current value in current row
		global_int_t * currentIndexPointerG = mtxIndG[currentLocalRow]; // Pointer to current index in current row

		// Check all the neighbours (max of 27, or numberOfNonzerosPerRow). Do NOT do it with a three-level loop for x,y,z
		// We do this by creating an imaginary 3x3x3 cube with currentLocalRow on position (0,0,0)
		const local_int_t nSizeX = 3;
		const local_int_t nSizeY = 3;
		for ( local_int_t j = 0; j < numberOfNonzerosPerRow; j++ ) {
			local_int_t sx = j % nSizeX;
			local_int_t sz = j / (nSizeX*nSizeY);
			local_int_t sy = (j / nSizeX) - (sz*nSizeY);
			// Convert to [-1,1] displacements on each axis
			sx--; sy--; sz--;

			// Check boundaries before doing anything:
			// 	sx+gix cannot be less than 0 or more than gnx
			// 	sy+giy cannot be less than 0 or more than gny
			// 	sz+giz cannot be less than 0 or more than gnz
			global_int_t xx = sx+gix;
			global_int_t yy = sy+giy;
			global_int_t zz = sz+giz;
			if ( zz >= 0 && yy >= 0 && xx >= 0 && zz < gnz && yy < gny && xx < gnx ) {
				global_int_t curCol = currentGlobalRow + sx + sy*gnx + sz*gnx*gny;
				if ( curCol == currentGlobalRow ) {
					matrixDiagonal[currentLocalRow] = currentValuePointer;
					*currentValuePointer++ = 26.0;
				} else {
					*currentValuePointer++ = -1.0;
				}
				*currentIndexPointerG++ = curCol;
				numberOfNonzerosInRow++;
			}
		}
		nonzerosInRow[currentLocalRow] = numberOfNonzerosInRow;

		localNumberOfNonzeros += numberOfNonzerosInRow;
		if (b!=0) bv[currentLocalRow] = 26.0 - ((double) (numberOfNonzerosInRow-1));
		if (x!=0) xv[currentLocalRow] = 0.0;
		if (xexact!=0) xexactv[currentLocalRow] = 1.0;
	}

#ifdef HPCG_DETAILED_DEBUG
	HPCG_fout     << "Process " << A.geom->rank << " of " << A.geom->size <<" has " << localNumberOfRows    << " rows."     << std::endl
		<< "Process " << A.geom->rank << " of " << A.geom->size <<" has " << localNumberOfNonzeros<< " nonzeros." <<std::endl;
#endif

	global_int_t totalNumberOfNonzeros = 0;
#ifndef HPCG_NO_MPI
	// Use MPI's reduce function to sum all nonzeros
#ifdef HPCG_NO_LONG_LONG
	MPI_Allreduce(&localNumberOfNonzeros, &totalNumberOfNonzeros, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#else
	long long lnnz = localNumberOfNonzeros, gnnz = 0; // convert to 64 bit for MPI call
	MPI_Allreduce(&lnnz, &gnnz, 1, MPI_LONG_LONG_INT, MPI_SUM, MPI_COMM_WORLD);
	totalNumberOfNonzeros = gnnz; // Copy back
#endif
#else
	totalNumberOfNonzeros = localNumberOfNonzeros;
#endif
	// If this assert fails, it most likely means that the global_int_t is set to int and should be set to long long
	// This assert is usually the first to fail as problem size increases beyond the 32-bit integer range.
	assert(totalNumberOfNonzeros>0); // Throw an exception of the number of nonzeros is less than zero (can happen if int overflow)

	A.title = 0;
	A.totalNumberOfRows = totalNumberOfRows;
	A.totalNumberOfNonzeros = totalNumberOfNonzeros;
	A.localNumberOfRows = localNumberOfRows;
	A.localNumberOfColumns = localNumberOfRows;
	A.localNumberOfNonzeros = localNumberOfNonzeros;
	A.nonzerosInRow = nonzerosInRow;
	A.mtxIndG = mtxIndG;
	A.mtxIndL = mtxIndL;
	A.matrixValues = matrixValues;
	A.matrixDiagonal = matrixDiagonal;
	nonzerosOwner.release();
	mtxIndGOwner.release();
	mtxIndLOwner.release();
	matrixValuesOwner.release();
	matrixDiagonalOwner.release();
	mtxIndLData.release();
	matrixValuesData.release();
	mtxIndGData.release();

	return;
}
