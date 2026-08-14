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

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * @author nacho
 */
public interface DotProduct {
  /**
   * calculates dot product using for loop
   *
   * @param vector1 first vector parameter
   * @param vector2 second vector parameter
   * @return The sum of the products of the corresponding entries of vector1 and vector2
   */
  static float loop(float[] vector1, float[] vector2) {
    if (vector1.length != vector2.length) {
      throw new IllegalArgumentException("vectors must have same length");
    }
    float result = 0;
    for (int i = 0; i < vector1.length; i++) {
      result += vector1[i] * vector2[i];
    }
    return result;
  }

  VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;

  /**
   * calculates dot product using Vector API
   *
   * @param vector1 first vector parameter
   * @param vector2 second vector parameter
   * @return The sum of the products of the corresponding entries of vector1 and vector2
   */
  static float vectorAPI(float[] vector1, float[] vector2) {
    if (vector1.length != vector2.length) {
      throw new IllegalArgumentException("Arrays must be of equal length.");
    }

    int i = 0;
    int upperBound = SPECIES.loopBound(vector1.length);
    FloatVector accumulator = FloatVector.zero(SPECIES);

    // 1. Main SIMD loop processing chunks in parallel
    for (; i < upperBound; i += SPECIES.length()) {
      FloatVector va = FloatVector.fromArray(SPECIES, vector1, i);
      FloatVector vb = FloatVector.fromArray(SPECIES, vector2, i);

      // Fused Multiply-Add: accumulator = accumulator + (va * vb)
      accumulator = va.fma(vb, accumulator);
    }

    // 2. Reduce the vector lanes down to a single scalar value
    float totalSum = accumulator.reduceLanes(VectorOperators.ADD);

    // 3. Tail cleanup loop for leftover elements
    for (; i < vector1.length; i++) {
      totalSum += vector1[i] * vector2[i];
    }

    return totalSum;
  }
}
