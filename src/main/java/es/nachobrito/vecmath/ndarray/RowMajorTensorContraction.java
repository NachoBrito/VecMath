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

import static es.nachobrito.vecmath.operations.DotProduct.SPECIES;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/**
 * @author nacho
 */
interface RowMajorTensorContraction {

  int MIN_ELEMENTS_FOR_PARALLEL = 50_000;
  int BLOCK_M = 64;
  int BLOCK_K = 256;
  int BLOCK_N = 256;

  ThreadLocal<float[]> PACKED_B_BUFFER =
      ThreadLocal.withInitial(() -> new float[BLOCK_K * BLOCK_N]);

  /**
   * Helper class to map flat indices within a subspace (free or contracted)
   * to byte offsets within the original multidimensional array.
   */
  final class SubspaceIndexer {
    final int rank;
    final long[] subStrides;
    final long[] origStrides;
    final boolean isSingleDim;

    SubspaceIndexer(long[] fullShape, long[] fullStrides, int[] axes) {
      this.rank = axes.length;
      if (rank == 0) {
        this.subStrides = new long[0];
        this.origStrides = new long[0];
        this.isSingleDim = false;
        return;
      }
      this.subStrides = new long[rank];
      this.origStrides = new long[rank];
      long[] subShape = new long[rank];
      for (int i = 0; i < rank; i++) {
        subShape[i] = fullShape[axes[i]];
        this.origStrides[i] = fullStrides[axes[i]];
      }
      long cur = 1;
      for (int i = rank - 1; i >= 0; i--) {
        this.subStrides[i] = cur;
        cur *= subShape[i];
      }
      this.isSingleDim = (rank == 1);
    }

    long getOffset(long flatIdx) {
      if (rank == 0) return 0;
      if (isSingleDim) return flatIdx * origStrides[0];
      long offset = 0;
      long rem = flatIdx;
      for (int i = 0; i < rank; i++) {
        long coord = rem / subStrides[i];
        rem = rem % subStrides[i];
        offset += coord * origStrides[i];
      }
      return offset;
    }
  }

  /**
   * Calculates tensor contraction between two tensors A and B, assuming they are stored on
   * MemorySegment instances using row major order.
   *
   * <p>This method <b>does not</b> validate the input values. Client code is expected to invoke
   * {@link #validateShapes(long[], int[], long[], int[])} before this.
   *
   * <p><b>Algorithm details</b>
   *
   * <p>Implements Cache-Blocked Panel-Packed Contraction (BLIS-style):
   * <ol>
   *   <li>Computes 2D logical dimensions M = &prod;(freeA), K = &prod;(contractA), N = &prod;(freeB).
   *   <li>Short-circuits to zero-copy when index permutations match row-major order.
   *   <li>Otherwise packs cache-sized panels (e.g. 256x256) on-the-fly into thread-local scratch buffers.
   *   <li>Executes 4x unrolled SIMD FMA Vector API micro-kernels directly on packed/contiguous panels.
   * </ol>
   *
   * @param arena the Java FFM {@link Arena} to use in the operation
   * @param A the MemorySegment containing items in A
   * @param shapeA the shape of A
   * @param contractA the shared A indices to contract
   * @param freeA the free A indices
   * @param B the MemorySegment containing items in B
   * @param shapeB the shape of B
   * @param contractB the shared B indices to contract
   * @param freeB the free B indices
   * @param result the result MemorySegment
   * @param resultShape the result shape
   */
  static void contract(
      Arena arena,
      MemorySegment A,
      long[] shapeA,
      int[] contractA,
      int[] freeA,
      MemorySegment B,
      long[] shapeB,
      int[] contractB,
      int[] freeB,
      MemorySegment result,
      long[] resultShape) {
    var ndimA = shapeA.length;
    var ndimB = shapeB.length;
    int numContracted = contractA.length;

    // 1. Build Permutation Orders
    int[] permA = new int[ndimA];
    System.arraycopy(freeA, 0, permA, 0, freeA.length);
    System.arraycopy(contractA, 0, permA, freeA.length, numContracted);

    int[] permB = new int[ndimB];
    System.arraycopy(contractB, 0, permB, 0, numContracted);
    System.arraycopy(freeB, 0, permB, numContracted, freeB.length);

    // 2. Compute GEMM 2D Dimensions (M, K, N)
    long mVal = 1;
    for (int axis : freeA) mVal *= shapeA[axis];
    long kVal = 1;
    for (int axis : contractA) kVal *= shapeA[axis];
    long nVal = 1;
    for (int axis : freeB) nVal *= shapeB[axis];

    final long M = mVal;
    final long K = kVal;
    final long N = nVal;

    boolean isIdentityA = isIdentity(permA);
    boolean isIdentityB = isIdentity(permB);

    long[] stridesA = RowMajor.calculateStrides(shapeA);
    long[] stridesB = RowMajor.calculateStrides(shapeB);

    SubspaceIndexer indexerFreeA = new SubspaceIndexer(shapeA, stridesA, freeA);
    SubspaceIndexer indexerContractA = new SubspaceIndexer(shapeA, stridesA, contractA);
    SubspaceIndexer indexerContractB = new SubspaceIndexer(shapeB, stridesB, contractB);
    SubspaceIndexer indexerFreeB = new SubspaceIndexer(shapeB, stridesB, freeB);

    long numMBlocks = (M + BLOCK_M - 1) / BLOCK_M;
    boolean parallel = (M * K * N >= MIN_ELEMENTS_FOR_PARALLEL) && (M > 1 || N > 1);

    if (parallel && M > 1) {
      java.util.stream.LongStream.range(0, numMBlocks)
          .parallel()
          .forEach(
              mBlockIdx -> {
                long i0 = mBlockIdx * BLOCK_M;
                long curM = Math.min(BLOCK_M, M - i0);
                computeMBlock(
                    A, B, result, i0, curM, M, K, N,
                    indexerFreeA, indexerContractA,
                    indexerContractB, indexerFreeB,
                    isIdentityA, isIdentityB);
              });
    } else if (parallel && M == 1 && N > 1) {
      long numNBlocks = (N + BLOCK_N - 1) / BLOCK_N;
      java.util.stream.LongStream.range(0, numNBlocks)
          .parallel()
          .forEach(
              nBlockIdx -> {
                long j0 = nBlockIdx * BLOCK_N;
                long curN = Math.min(BLOCK_N, N - j0);
                computeSingleNBlock(
                    A, B, result, 0, 1, j0, curN, M, K, N,
                    indexerFreeA, indexerContractA,
                    indexerContractB, indexerFreeB,
                    isIdentityA, isIdentityB);
              });
    } else {
      for (long mBlockIdx = 0; mBlockIdx < numMBlocks; mBlockIdx++) {
        long i0 = mBlockIdx * BLOCK_M;
        long curM = Math.min(BLOCK_M, M - i0);
        computeMBlock(
            A, B, result, i0, curM, M, K, N,
            indexerFreeA, indexerContractA,
            indexerContractB, indexerFreeB,
            isIdentityA, isIdentityB);
      }
    }
  }

  private static void computeMBlock(
      MemorySegment A,
      MemorySegment B,
      MemorySegment C,
      long i0,
      long curM,
      long M,
      long K,
      long N,
      SubspaceIndexer indexerFreeA,
      SubspaceIndexer indexerContractA,
      SubspaceIndexer indexerContractB,
      SubspaceIndexer indexerFreeB,
      boolean isIdentityA,
      boolean isIdentityB) {

    long[] offsetFreeA = isIdentityA ? null : new long[(int) curM];
    if (!isIdentityA) {
      for (int i = 0; i < curM; i++) {
        offsetFreeA[i] = indexerFreeA.getOffset(i0 + i);
      }
    }

    for (long k0 = 0; k0 < K; k0 += BLOCK_K) {
      long curK = Math.min(BLOCK_K, K - k0);
      long[] offsetContractA = isIdentityA ? null : new long[(int) curK];
      if (!isIdentityA) {
        for (int k = 0; k < curK; k++) {
          offsetContractA[k] = indexerContractA.getOffset(k0 + k);
        }
      }

      for (long j0 = 0; j0 < N; j0 += BLOCK_N) {
        long curN = Math.min(BLOCK_N, N - j0);

        float[] packedB = null;
        if (!isIdentityB) {
          packedB = PACKED_B_BUFFER.get();
          packBBlock(B, indexerContractB, indexerFreeB, k0, curK, j0, curN, packedB);
        }

        for (int i = 0; i < curM; i++) {
          long rowIdx = i0 + i;
          long aFreeOffset = isIdentityA ? (rowIdx * K) : offsetFreeA[i];
          computeMicroKernelRow(
              A, B, C, packedB, isIdentityA, isIdentityB,
              rowIdx, aFreeOffset, offsetContractA,
              k0, curK, j0, curN, N);
        }
      }
    }
  }

  private static void computeSingleNBlock(
      MemorySegment A,
      MemorySegment B,
      MemorySegment C,
      long i0,
      long curM,
      long j0,
      long curN,
      long M,
      long K,
      long N,
      SubspaceIndexer indexerFreeA,
      SubspaceIndexer indexerContractA,
      SubspaceIndexer indexerContractB,
      SubspaceIndexer indexerFreeB,
      boolean isIdentityA,
      boolean isIdentityB) {

    long[] offsetFreeA = isIdentityA ? null : new long[(int) curM];
    if (!isIdentityA) {
      for (int i = 0; i < curM; i++) {
        offsetFreeA[i] = indexerFreeA.getOffset(i0 + i);
      }
    }

    for (long k0 = 0; k0 < K; k0 += BLOCK_K) {
      long curK = Math.min(BLOCK_K, K - k0);
      long[] offsetContractA = isIdentityA ? null : new long[(int) curK];
      if (!isIdentityA) {
        for (int k = 0; k < curK; k++) {
          offsetContractA[k] = indexerContractA.getOffset(k0 + k);
        }
      }

      float[] packedB = null;
      if (!isIdentityB) {
        packedB = PACKED_B_BUFFER.get();
        packBBlock(B, indexerContractB, indexerFreeB, k0, curK, j0, curN, packedB);
      }

      for (int i = 0; i < curM; i++) {
        long rowIdx = i0 + i;
        long aFreeOffset = isIdentityA ? (rowIdx * K) : offsetFreeA[i];
        computeMicroKernelRow(
            A, B, C, packedB, isIdentityA, isIdentityB,
            rowIdx, aFreeOffset, offsetContractA,
            k0, curK, j0, curN, N);
      }
    }
  }

  private static void packBBlock(
      MemorySegment B,
      SubspaceIndexer indexerContractB,
      SubspaceIndexer indexerFreeB,
      long k0,
      long curK,
      long j0,
      long curN,
      float[] packedB) {

    long[] offsetFreeB = new long[(int) curN];
    for (int j = 0; j < curN; j++) {
      offsetFreeB[j] = indexerFreeB.getOffset(j0 + j);
    }

    for (int k = 0; k < curK; k++) {
      long baseB = indexerContractB.getOffset(k0 + k);
      int rowOffset = k * (int) curN;
      for (int j = 0; j < curN; j++) {
        packedB[rowOffset + j] = B.getAtIndex(ValueLayout.JAVA_FLOAT, baseB + offsetFreeB[j]);
      }
    }
  }

  private static void computeMicroKernelRow(
      MemorySegment A,
      MemorySegment B,
      MemorySegment C,
      float[] packedB,
      boolean isIdentityA,
      boolean isIdentityB,
      long i,
      long aFreeOffset,
      long[] offsetContractA,
      long k0,
      long curK,
      long j0,
      long curN,
      long totalN) {

    int laneCount = SPECIES.length();
    int unrollLanes = 4 * laneCount;
    long unrollBoundN = curN - (curN % unrollLanes);
    long upperBoundN = SPECIES.loopBound(curN);

    long cRowByteOffset = (i * totalN + j0) * Float.BYTES;
    long j = 0;

    // 1. 4x Unrolled SIMD Loop
    for (; j < unrollBoundN; j += unrollLanes) {
      long bOffset0 = j * Float.BYTES;
      long bOffset1 = (j + laneCount) * Float.BYTES;
      long bOffset2 = (j + 2 * laneCount) * Float.BYTES;
      long bOffset3 = (j + 3 * laneCount) * Float.BYTES;

      jdk.incubator.vector.FloatVector acc0 = (k0 == 0)
          ? jdk.incubator.vector.FloatVector.zero(SPECIES)
          : jdk.incubator.vector.FloatVector.fromMemorySegment(SPECIES, C, cRowByteOffset + bOffset0, ByteOrder.nativeOrder());
      jdk.incubator.vector.FloatVector acc1 = (k0 == 0)
          ? jdk.incubator.vector.FloatVector.zero(SPECIES)
          : jdk.incubator.vector.FloatVector.fromMemorySegment(SPECIES, C, cRowByteOffset + bOffset1, ByteOrder.nativeOrder());
      jdk.incubator.vector.FloatVector acc2 = (k0 == 0)
          ? jdk.incubator.vector.FloatVector.zero(SPECIES)
          : jdk.incubator.vector.FloatVector.fromMemorySegment(SPECIES, C, cRowByteOffset + bOffset2, ByteOrder.nativeOrder());
      jdk.incubator.vector.FloatVector acc3 = (k0 == 0)
          ? jdk.incubator.vector.FloatVector.zero(SPECIES)
          : jdk.incubator.vector.FloatVector.fromMemorySegment(SPECIES, C, cRowByteOffset + bOffset3, ByteOrder.nativeOrder());

      if (isIdentityB) {
        for (long k = 0; k < curK; k++) {
          float aVal = isIdentityA
              ? A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + (k0 + k))
              : A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + offsetContractA[(int) k]);
          jdk.incubator.vector.FloatVector vecA = jdk.incubator.vector.FloatVector.broadcast(SPECIES, aVal);

          long bRowBytes = (k0 + k) * totalN * Float.BYTES + j0 * Float.BYTES;
          jdk.incubator.vector.FloatVector vecB0 = jdk.incubator.vector.FloatVector.fromMemorySegment(SPECIES, B, bRowBytes + bOffset0, ByteOrder.nativeOrder());
          jdk.incubator.vector.FloatVector vecB1 = jdk.incubator.vector.FloatVector.fromMemorySegment(SPECIES, B, bRowBytes + bOffset1, ByteOrder.nativeOrder());
          jdk.incubator.vector.FloatVector vecB2 = jdk.incubator.vector.FloatVector.fromMemorySegment(SPECIES, B, bRowBytes + bOffset2, ByteOrder.nativeOrder());
          jdk.incubator.vector.FloatVector vecB3 = jdk.incubator.vector.FloatVector.fromMemorySegment(SPECIES, B, bRowBytes + bOffset3, ByteOrder.nativeOrder());

          acc0 = vecA.fma(vecB0, acc0);
          acc1 = vecA.fma(vecB1, acc1);
          acc2 = vecA.fma(vecB2, acc2);
          acc3 = vecA.fma(vecB3, acc3);
        }
      } else {
        int intJ = (int) j;
        for (int k = 0; k < curK; k++) {
          float aVal = isIdentityA
              ? A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + (k0 + k))
              : A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + offsetContractA[k]);
          jdk.incubator.vector.FloatVector vecA = jdk.incubator.vector.FloatVector.broadcast(SPECIES, aVal);

          int bRowIndex = k * (int) curN;
          jdk.incubator.vector.FloatVector vecB0 = jdk.incubator.vector.FloatVector.fromArray(SPECIES, packedB, bRowIndex + intJ);
          jdk.incubator.vector.FloatVector vecB1 = jdk.incubator.vector.FloatVector.fromArray(SPECIES, packedB, bRowIndex + intJ + laneCount);
          jdk.incubator.vector.FloatVector vecB2 = jdk.incubator.vector.FloatVector.fromArray(SPECIES, packedB, bRowIndex + intJ + 2 * laneCount);
          jdk.incubator.vector.FloatVector vecB3 = jdk.incubator.vector.FloatVector.fromArray(SPECIES, packedB, bRowIndex + intJ + 3 * laneCount);

          acc0 = vecA.fma(vecB0, acc0);
          acc1 = vecA.fma(vecB1, acc1);
          acc2 = vecA.fma(vecB2, acc2);
          acc3 = vecA.fma(vecB3, acc3);
        }
      }

      acc0.intoMemorySegment(C, cRowByteOffset + bOffset0, ByteOrder.nativeOrder());
      acc1.intoMemorySegment(C, cRowByteOffset + bOffset1, ByteOrder.nativeOrder());
      acc2.intoMemorySegment(C, cRowByteOffset + bOffset2, ByteOrder.nativeOrder());
      acc3.intoMemorySegment(C, cRowByteOffset + bOffset3, ByteOrder.nativeOrder());
    }

    // 2. Single SIMD Vector Loop
    for (; j < upperBoundN; j += laneCount) {
      long bOffset = j * Float.BYTES;
      jdk.incubator.vector.FloatVector acc = (k0 == 0)
          ? jdk.incubator.vector.FloatVector.zero(SPECIES)
          : jdk.incubator.vector.FloatVector.fromMemorySegment(SPECIES, C, cRowByteOffset + bOffset, ByteOrder.nativeOrder());

      if (isIdentityB) {
        for (long k = 0; k < curK; k++) {
          float aVal = isIdentityA
              ? A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + (k0 + k))
              : A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + offsetContractA[(int) k]);
          jdk.incubator.vector.FloatVector vecA = jdk.incubator.vector.FloatVector.broadcast(SPECIES, aVal);
          long bRowBytes = (k0 + k) * totalN * Float.BYTES + j0 * Float.BYTES;
          jdk.incubator.vector.FloatVector vecB = jdk.incubator.vector.FloatVector.fromMemorySegment(SPECIES, B, bRowBytes + bOffset, ByteOrder.nativeOrder());
          acc = vecA.fma(vecB, acc);
        }
      } else {
        int intJ = (int) j;
        for (int k = 0; k < curK; k++) {
          float aVal = isIdentityA
              ? A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + (k0 + k))
              : A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + offsetContractA[k]);
          jdk.incubator.vector.FloatVector vecA = jdk.incubator.vector.FloatVector.broadcast(SPECIES, aVal);
          int bRowIndex = k * (int) curN;
          jdk.incubator.vector.FloatVector vecB = jdk.incubator.vector.FloatVector.fromArray(SPECIES, packedB, bRowIndex + intJ);
          acc = vecA.fma(vecB, acc);
        }
      }

      acc.intoMemorySegment(C, cRowByteOffset + bOffset, ByteOrder.nativeOrder());
    }

    // 3. Scalar Tail Loop
    for (; j < curN; j++) {
      long cFlatIdx = i * totalN + (j0 + j);
      float sum = (k0 == 0) ? 0.0f : C.getAtIndex(ValueLayout.JAVA_FLOAT, cFlatIdx);

      if (isIdentityB) {
        for (long k = 0; k < curK; k++) {
          float aVal = isIdentityA
              ? A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + (k0 + k))
              : A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + offsetContractA[(int) k]);
          float bVal = B.getAtIndex(ValueLayout.JAVA_FLOAT, (k0 + k) * totalN + (j0 + j));
          sum += aVal * bVal;
        }
      } else {
        int intJ = (int) j;
        for (int k = 0; k < curK; k++) {
          float aVal = isIdentityA
              ? A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + (k0 + k))
              : A.getAtIndex(ValueLayout.JAVA_FLOAT, aFreeOffset + offsetContractA[k]);
          float bVal = packedB[k * (int) curN + intJ];
          sum += aVal * bVal;
        }
      }

      C.setAtIndex(ValueLayout.JAVA_FLOAT, cFlatIdx, sum);
    }
  }

  private static boolean isIdentity(int[] perm) {
    for (int i = 0; i < perm.length; i++) {
      if (perm[i] != i) return false;
    }
    return true;
  }

  /**
   * Verifies that:
   *
   * <ol>
   *   <li>IndexA and IndexB have the same number of elements
   *   <li>All items in IndexA and IndexB are valid positions within shapeA and shapeB
   *   <li>For each position in IndexA and IndexB, they point to same-length dimensions in A and B
   * </ol>
   *
   * @param shapeA the shape of A
   * @param indexA the indices to contract in A
   * @param shapeB the shape of B
   * @param indexB the indices to contract in B
   */
  static void validateShapes(long[] shapeA, int[] indexA, long[] shapeB, int[] indexB) {
    if (indexA.length != indexB.length) {
      throw new IllegalArgumentException("indexA and indexB must have same length");
    }
    for (int i = 0; i < indexA.length; i++) {
      if (indexA[i] < 0 || indexA[i] >= shapeA.length) {
        throw new IllegalArgumentException("indexA must be between 0 and " + shapeA.length);
      }
      if (indexB[i] < 0 || indexB[i] >= shapeB.length) {
        throw new IllegalArgumentException("indexB must be between 0 and " + shapeB.length);
      }
      if (shapeA[indexA[i]] != shapeB[indexB[i]]) {
        throw new IllegalArgumentException(
            "shapeA[%d]=%d, does not match shapeB[%d]=%d"
                .formatted(indexA[i], shapeA[indexA[i]], indexB[i], shapeB[indexB[i]]));
      }
    }
  }
}
