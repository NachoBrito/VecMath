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

import static es.nachobrito.vecmath.ndarray.RowMajor.calculateStrides;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/**
 * Index permutation implies rearranging axes/dimensions in a multidimensional data array
 *
 * @author nacho
 */
public class RowMajorIndexPermutation {
  /**
   * Permutes an N-dimensional float tensor in 1D row-major layout.
   *
   * @param src the MemorySegment containing the original tensor, in row-major layout
   * @param srcShape the original tensor shape
   * @param perm the index order permutation
   * @param dst the MemorySegment that will contain the new 1D array
   */
  public static void permuteTensor(
      MemorySegment src, long[] srcShape, int[] perm, MemorySegment dst) {
    int ndim = srcShape.length;
    long totalElements = src.byteSize() / Float.BYTES;
    if (totalElements == 0) return;

    long[] dstShape = new long[ndim];
    for (int i = 0; i < ndim; i++) {
      dstShape[i] = srcShape[perm[i]];
    }

    long[] srcStrides = calculateStrides(srcShape);
    long[] dstStrides = calculateStrides(dstShape);

    long[] dstStrideForSrcAxis = new long[ndim];
    for (int dstAxis = 0; dstAxis < ndim; dstAxis++) {
      int srcAxis = perm[dstAxis];
      dstStrideForSrcAxis[srcAxis] = dstStrides[dstAxis];
    }

    int trailingContiguous = 0;
    while (trailingContiguous < ndim
        && perm[ndim - 1 - trailingContiguous] == ndim - 1 - trailingContiguous) {
      trailingContiguous++;
    }

    long blockElements = 1;
    for (int i = ndim - trailingContiguous; i < ndim; i++) {
      blockElements *= srcShape[i];
    }
    int outerRank = ndim - trailingContiguous;

    if (outerRank == 0) {
      MemorySegment.copy(src, ValueLayout.JAVA_FLOAT, 0, dst, ValueLayout.JAVA_FLOAT, 0, totalElements);
      return;
    }

    boolean parallel = (totalElements >= 100_000) && (srcShape[0] > 1);

    if (parallel) {
      final long finalBlockElements = blockElements;
      java.util.stream.LongStream.range(0, srcShape[0])
          .parallel()
          .forEach(
              i0 -> {
                long srcByteOffset = i0 * srcStrides[0] * Float.BYTES;
                long dstByteOffset = i0 * dstStrideForSrcAxis[0] * Float.BYTES;
                permuteRecursive(
                    src,
                    dst,
                    srcShape,
                    srcStrides,
                    dstStrideForSrcAxis,
                    1,
                    outerRank,
                    srcByteOffset,
                    dstByteOffset,
                    finalBlockElements);
              });
    } else {
      permuteRecursive(
          src,
          dst,
          srcShape,
          srcStrides,
          dstStrideForSrcAxis,
          0,
          outerRank,
          0,
          0,
          blockElements);
    }
  }

  private static void permuteRecursive(
      MemorySegment src,
      MemorySegment dst,
      long[] srcShape,
      long[] srcStrides,
      long[] dstStrideForSrcAxis,
      int currentDim,
      int outerRank,
      long srcByteOffset,
      long dstByteOffset,
      long blockElements) {

    if (currentDim == outerRank) {
      if (blockElements == 1) {
        float val = src.get(ValueLayout.JAVA_FLOAT, srcByteOffset);
        dst.set(ValueLayout.JAVA_FLOAT, dstByteOffset, val);
      } else {
        MemorySegment.copy(
            src,
            ValueLayout.JAVA_FLOAT,
            srcByteOffset,
            dst,
            ValueLayout.JAVA_FLOAT,
            dstByteOffset,
            blockElements);
      }
      return;
    }

    long dimLength = srcShape[currentDim];
    long srcStrideBytes = srcStrides[currentDim] * Float.BYTES;
    long dstStrideBytes = dstStrideForSrcAxis[currentDim] * Float.BYTES;

    for (long i = 0; i < dimLength; i++) {
      permuteRecursive(
          src,
          dst,
          srcShape,
          srcStrides,
          dstStrideForSrcAxis,
          currentDim + 1,
          outerRank,
          srcByteOffset + i * srcStrideBytes,
          dstByteOffset + i * dstStrideBytes,
          blockElements);
    }
  }
}
