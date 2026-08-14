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

package es.nachobrito.vecmath.operations;

import es.nachobrito.vecmath.ndarray.NDArray;
import java.util.Arrays;
import java.util.stream.LongStream;

/**
 * @author nacho
 */
public interface TensorContraction {

  interface Calculator {
    float calculateFor(long[] coords, NDArray A, NDArray B, int indexA, int indexB);
  }

  /**
   * Calculates the Tensor Contraction for A and B using a loop
   *
   * @param A the first tensor
   * @param B the second tensor
   * @param indexA index on tensor A
   * @param indexB index on tensor B
   * @return the result of the operation.
   */
  static NDArray loop(NDArray A, NDArray B, int indexA, int indexB) {
    return calculateWith(A, B, indexA, indexB, TensorContraction::calculateWithLoop);
  }

  /**
   * Calculates the Tensor Contraction for A and B using vector API
   *
   * @param A the first tensor
   * @param B the second tensor
   * @param indexA index on tensor A
   * @param indexB index on tensor B
   * @return the result of the operation.
   */
  static NDArray vectorAPI(NDArray A, NDArray B, int indexA, int indexB) {
    return NDArray.contract(A, new int[] {indexA}, B, new int[] {indexB});
  }

  private static NDArray calculateWith(
      NDArray A, NDArray B, int indexA, int indexB, Calculator calculator) {
    var shapeA = A.shape();
    var shapeB = B.shape();
    validateShapes(indexA, indexB, shapeA, shapeB);

    var result = buildResultNDArray(indexA, indexB, shapeA, shapeB);
    var resultShape = result.shape();

    var resultLength = LongStream.of(resultShape).reduce(1, (a, b) -> a * b);
    var coords = new long[resultShape.length];

    for (var i = 0; i < resultLength; i++) {
      var value = calculator.calculateFor(coords, A, B, indexA, indexB);
      result.set(value, coords);
      Coordinates.increment(coords, resultShape);
    }
    return result;
  }

  private static float calculateWithLoop(
      long[] coords, NDArray A, NDArray B, int indexA, int indexB) {
    var shapeA = A.shape();
    var shapeB = B.shape();
    var contractDimSize = shapeB[indexB];
    var coordsA = new long[shapeA.length];
    var coordsB = new long[shapeB.length];
    var position = 0;
    for (int i = 0; i < shapeA.length; i++) {
      if (i != indexA) {
        coordsA[i] = coords[position++];
      }
    }
    for (int i = 0; i < shapeB.length; i++) {
      if (i != indexB) {
        coordsB[i] = coords[position++];
      }
    }
    float sum = 0.0f;
    for (int k = 0; k < contractDimSize; k++) {
      coordsA[indexA] = k;
      coordsB[indexB] = k;
      sum += A.get(coordsA) * B.get(coordsB);
    }
    return sum;
  }

  private static float calculateWithVectorAPI(
      long[] coords, NDArray A, NDArray B, int indexA, int indexB) {
    return 0.0f;
  }

  static NDArray buildResultNDArray(int indexA, int indexB, long[] shapeA, long[] shapeB) {
    long[] resultShape = new long[shapeA.length + shapeB.length - 2];
    int idx = 0;
    for (int i = 0; i < shapeA.length; i++) {
      if (i != indexA) resultShape[idx++] = shapeA[i];
    }
    for (int i = 0; i < shapeB.length; i++) {
      if (i != indexB) resultShape[idx++] = shapeB[i];
    }

    return NDArray.of(resultShape);
  }

  static void validateShapes(int indexA, int indexB, long[] shapeA, long[] shapeB) {
    if (indexA < 0 || indexA >= shapeA.length) {
      throw new IllegalArgumentException(
          "Invalid index for A: %d (shape is %s)".formatted(indexA, Arrays.toString(shapeA)));
    }
    if (indexB < 0 || indexB >= shapeB.length) {
      throw new IllegalArgumentException(
          "Invalid index for B: %d (shape is %s)".formatted(indexB, Arrays.toString(shapeB)));
    }
    if (shapeA[indexA] != shapeB[indexB]) {
      throw new IllegalArgumentException(
          "Incompatible arrays: %d != %d".formatted(shapeA[indexA], shapeB[indexB]));
    }
  }
}
