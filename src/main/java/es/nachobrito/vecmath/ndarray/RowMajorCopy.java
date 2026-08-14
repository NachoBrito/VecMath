/*
 *    Copyright 2025 Nacho Brito
 *
 *    Licensed under the Apache License, Version 2.0 (the "License");
 *    you may not use this file except in compliance with the License.
 *    You may obtain a copy of the License at
 *
 *        http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS,
 *    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *    See the License for the specific language governing permissions and
 *    limitations under the License.
 */

package es.nachobrito.vecmath.ndarray;

import static es.nachobrito.vecmath.ndarray.RowMajor.calculateStridesInBytes;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.stream.LongStream;

/**
 * @author nacho
 */
interface RowMajorCopy {
  int MIN_CONTIGUOUS_BLOCKS_FOR_PARALLEL_COPY = 64;
  int MIN_ELEMENTS_FOR_PARALLEL_COPY = 100_000;

  /**
   * iterates sequentially through outer coordinates using an odometer-like counter (currentCoords),
   * computes srcOffset using the strides, and bulk-copies contiguousBytes into the destination
   * segment.
   *
   * @param source the source MemorySegment to copy elements from
   * @param destination the destination MemorySegment to copy elements to
   * @param min the array with minimum per-dimension indices to copy
   * @param max the array with maximum per-dimension indices to copy
   * @param rank the number of dimensions in the source array
   * @param outerCount the total number of contiguous blocks (or rows) that need to be copied across
   *     the remaining outer dimensions
   * @param sourceStrides the byte offset required to advance by 1 step per dimension
   * @param contiguousBytes the number of bytes to copy per block
   * @param outerDimsCount the number of varying dimensions
   */
  static void copyFrom_Sequential(
      MemorySegment source,
      MemorySegment destination,
      long[] min,
      long[] max,
      int rank,
      long outerCount,
      long[] sourceStrides,
      long contiguousBytes,
      int outerDimsCount) {
    long[] currentCoords = new long[rank];

    System.arraycopy(min, 0, currentCoords, 0, rank);

    long dstOffset = 0;
    for (long outer = 0; outer < outerCount; outer++) {
      long srcOffset = 0;
      for (int i = 0; i < rank; i++) {
        srcOffset += currentCoords[i] * sourceStrides[i];
      }

      MemorySegment.copy(source, srcOffset, destination, dstOffset, contiguousBytes);
      dstOffset += contiguousBytes;

      for (int i = outerDimsCount - 1; i >= 0; i--) {
        if (min[i] == max[i]) {
          continue;
        }
        currentCoords[i]++;
        if (currentCoords[i] < max[i]) {
          break;
        }
        currentCoords[i] = min[i];
      }
    }
  }

  /**
   * Splits the outer iterations across multiple CPU worker threads. Each thread converts its
   * iteration index outerIdx back into coordinate components, calculates its own srcOffset, and
   * copies its slice chunk concurrently.
   *
   * @param source the source MemorySegment to copy elements from
   * @param destination the source MemorySegment to copy elements to
   * @param min the array with minimum per-dimension indices to copy
   * @param max the array with maximum per-dimension indices to copy
   * @param outerCount the total number of contiguous blocks (or rows) that need to be copied across
   *     the remaining outer dimensions
   * @param outerDimsCount the number of varying dimensions
   * @param sourceStrides the byte offset required to advance by 1 step per dimension
   * @param isInnermostContiguous whether the innermost (last) dimension is varying
   * @param rank the number of dimensions in the source array
   * @param contiguousBytes the number of bytes to copy per block
   */
  static void copyFrom_Parallel(
      MemorySegment source,
      MemorySegment destination,
      long[] min,
      long[] max,
      long outerCount,
      int outerDimsCount,
      long[] sourceStrides,
      boolean isInnermostContiguous,
      int rank,
      long contiguousBytes) {
    LongStream.range(0, outerCount)
        .parallel()
        .forEach(
            outerIdx -> {
              long tempIdx = outerIdx;
              long srcOffset = 0;

              for (int i = outerDimsCount - 1; i >= 0; i--) {
                if (min[i] == max[i]) {
                  srcOffset += min[i] * sourceStrides[i];
                } else {
                  long dimSize = max[i] - min[i];
                  long coordInDim = min[i] + (tempIdx % dimSize);
                  tempIdx /= dimSize;
                  srcOffset += coordInDim * sourceStrides[i];
                }
              }

              if (isInnermostContiguous) {
                srcOffset += min[rank - 1] * sourceStrides[rank - 1];
              }

              long dstOffset = outerIdx * contiguousBytes;
              MemorySegment.copy(source, srcOffset, destination, dstOffset, contiguousBytes);
            });
  }

  /**
   * Copies elements from one MemorySegment to another, assuming they are row-major sorted
   * multidimensional array elements.
   *
   * @param source the MemorySegment to copy elements from
   * @param sourceShape the source array shape
   * @param destination the MemorySegment to copy elements to
   * @param destinationShape the destination shape
   * @param min the minimum index values to copy
   * @param max the maximum index values to copy
   */
  static void copyFrom(
      MemorySegment source,
      long[] sourceShape,
      MemorySegment destination,
      long[] destinationShape,
      long[] min,
      long[] max) {
    if (min.length != max.length) {
      throw new IllegalArgumentException("Arrays min and max have to be of the same size.");
    }
    if (sourceShape.length != min.length) {
      throw new IllegalArgumentException(
          "Arrays min and max have to be of the same size as the NDArray.");
    }

    int rank = min.length;
    for (int i = 0; i < rank; i++) {
      if (min[i] < 0 || max[i] < min[i] || max[i] > sourceShape[i]) {
        throw new IndexOutOfBoundsException(
            "Slice bounds [%d, %d] out of range for dimension %d of size %d"
                .formatted(min[i], max[i], i, sourceShape[i]));
      }
    }

    long totalElements = LongStream.of(destinationShape).reduce(1L, (a, b) -> a * b);
    if (totalElements == 0) {
      return;
    }

    long[] sourceStrides = calculateStridesInBytes(sourceShape, Float.BYTES);

    int lastVaryingDim = -1;
    for (int i = rank - 1; i >= 0; i--) {
      if (max[i] > min[i]) {
        lastVaryingDim = i;
        break;
      }
    }

    // scalar case
    if (lastVaryingDim == -1) {
      long srcOffset = 0;
      for (int i = 0; i < rank; i++) {
        srcOffset += min[i] * sourceStrides[i];
      }
      destination.set(ValueLayout.JAVA_FLOAT, 0, source.get(ValueLayout.JAVA_FLOAT, srcOffset));
      return;
    }

    boolean isInnermostContiguous = (lastVaryingDim == rank - 1);
    long contiguousElements = isInnermostContiguous ? (max[rank - 1] - min[rank - 1]) : 1L;
    long contiguousBytes = contiguousElements * Float.BYTES;

    int outerDimsCount = isInnermostContiguous ? rank - 1 : rank;
    long outerCount = 1;
    for (int i = 0; i < outerDimsCount; i++) {
      if (max[i] > min[i]) {
        outerCount *= (max[i] - min[i]);
      }
    }

    if (outerCount >= MIN_CONTIGUOUS_BLOCKS_FOR_PARALLEL_COPY
        || totalElements >= MIN_ELEMENTS_FOR_PARALLEL_COPY) {
      copyFrom_Parallel(
          source,
          destination,
          min,
          max,
          outerCount,
          outerDimsCount,
          sourceStrides,
          isInnermostContiguous,
          rank,
          contiguousBytes);
    } else {
      copyFrom_Sequential(
          source,
          destination,
          min,
          max,
          rank,
          outerCount,
          sourceStrides,
          contiguousBytes,
          outerDimsCount);
    }
  }
}
