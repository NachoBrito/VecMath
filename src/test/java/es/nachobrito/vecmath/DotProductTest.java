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

package es.nachobrito.vecmath;

import static org.junit.jupiter.api.Assertions.*;

import es.nachobrito.vecmath.operations.DotProduct;
import org.junit.jupiter.api.Test;

/**
 * @author nacho
 */
class DotProductTest {

  @Test
  void expectDotProductWorks() {
    // testDotProduct(new float[] {1, 1}, new float[] {1, 1}, 2);
    // testDotProduct(new float[] {1, 1, 1}, new float[] {1, 1, 1}, 3);
    testDotProduct(new float[] {1, 1, 1, 1, 1, 1, 1, 1}, new float[] {1, 1, 1, 1, 1, 1, 1, 1}, 8);
  }

  private void testDotProduct(float[] vector1, float[] vector2, float expectedResult) {
    long t0 = System.nanoTime();
    var result1 = DotProduct.loop(vector1, vector2);
    long t1 = System.nanoTime();
    var result2 = DotProduct.vectorAPI(vector1, vector2);
    long t2 = System.nanoTime();
    assertEquals(expectedResult, result1);
    assertEquals(expectedResult, result2);
    long tloop = t1 - t0;
    long tvector = t2 - t1;
    float diff = 100.0f * (tvector - tloop) / (float) tloop;
    IO.println(
        "%d elements -> loop: %d nanos, vectorAPI: %d nanos (%.0f%%)"
            .formatted(vector1.length, tloop, tvector, diff));
  }
}
