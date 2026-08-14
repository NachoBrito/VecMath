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

import static es.nachobrito.vecmath.ndarray.NDArrayDebugging.dumpValues;
import static org.junit.jupiter.api.Assertions.*;

import es.nachobrito.vecmath.ndarray.NDArray;
import es.nachobrito.vecmath.util.TimeUtil;
import java.time.LocalDateTime;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

/**
 * @author nacho
 */
class TensorContractionTest {

  @Test
  void expectOperationWorks1D() {
    var A = NDArray.of(new float[] {1, 1, 1});
    assertArrayEquals(new long[] {3}, A.shape());
    var B = NDArray.of(new float[] {1, 1, 1});
    assertArrayEquals(new long[] {3}, B.shape());
    var R = NDArray.of(new float[] {3});
    assertResultMatches(A, B, R, 0, 0);
  }

  @Test
  void expectOperationWorks2D() {
    var A = NDArray.of(new float[][] {{1, 1, 1}, {2, 2, 2}});
    assertArrayEquals(new long[] {2, 3}, A.shape());
    var B = NDArray.of(new float[][] {{1, 1}, {2, 2}, {3, 3}});
    assertArrayEquals(new long[] {3, 2}, B.shape());
    var R = NDArray.of(new float[][] {{6, 6}, {12, 12}});
    assertResultMatches(A, B, R, 1, 0);
  }

  @Test
  void expectOperationWorks3D() {
    // ex: A[0,1,2] = 6, A[2,0,1] = 20
    var A =
        NDArray.of(
            new float[][][] {
              {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}},
              {{10, 11, 12}, {13, 14, 15}, {16, 17, 18}},
              {{19, 20, 21}, {22, 23, 24}, {25, 26, 27}}
            });
    var B = NDArray.of(new float[] {1, 0, 0});
    var R =
        NDArray.of(
            new float[][] {
              {1, 2, 3},
              {4, 5, 6},
              {7, 8, 9}
            });
    assertResultMatches(A, B, R, 0, 0);
  }

  @Test
  void expectOperationWorks3DNonIdentity() {
    // A has shape [2, 3, 4], B has shape [4, 3, 2]
    // Contract axis 1 of A (dim size 3) with axis 1 of B (dim size 3)
    try (var A = NDArray.random(2, 3, 4);
        var B = NDArray.random(4, 3, 2)) {
      var loopResult = TensorContraction.loop(A, B, 1, 1);
      var vecResult = TensorContraction.vectorAPI(A, B, 1, 1);
      assertArrayEquals(loopResult.shape(), vecResult.shape());
      for (int c0 = 0; c0 < 2; c0++) {
        for (int c1 = 0; c1 < 4; c1++) {
          for (int c2 = 0; c2 < 4; c2++) {
            for (int c3 = 0; c3 < 2; c3++) {
              long[] coords = {c0, c1, c2, c3};
              assertEquals(loopResult.get(coords), vecResult.get(coords), 1e-4f);
            }
          }
        }
      }
    }
  }

  @Test
  void expectMultiAxisContractionWorks() {
    // A shape [2, 3, 4], B shape [4, 2, 5]
    // Contract A[0] (size 2) with B[1] (size 2), and A[2] (size 4) with B[0] (size 4)
    try (var A = NDArray.random(2, 3, 4);
        var B = NDArray.random(4, 2, 5)) {
      var result = NDArray.contract(A, new int[] {0, 2}, B, new int[] {1, 0});
      assertArrayEquals(new long[] {3, 5}, result.shape());

      // Validate ground truth
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 5; j++) {
          float expected = 0;
          for (int c0 = 0; c0 < 2; c0++) {
            for (int c2 = 0; c2 < 4; c2++) {
              expected += A.get(c0, i, c2) * B.get(c2, c0, j);
            }
          }
          assertEquals(expected, result.get(i, j), 1e-4f);
        }
      }
    }
  }

  @Test
  void expectLargeTiledContractionWorks() {
    // Matrix size 300x300 exceeds BLOCK_M(64), BLOCK_K(256), and BLOCK_N(256)
    try (var A = NDArray.random(300, 300);
        var B = NDArray.random(300, 300)) {
      var vecResult = TensorContraction.vectorAPI(A, B, 1, 0);
      assertArrayEquals(new long[] {300, 300}, vecResult.shape());

      for (int r = 0; r < 5; r++) {
        int row = r * 60;
        for (int c = 0; c < 5; c++) {
          int col = c * 60;
          float expected = 0;
          for (int k = 0; k < 300; k++) {
            expected += A.get(row, k) * B.get(k, col);
          }
          assertEquals(expected, vecResult.get(row, col), 1e-3f);
        }
      }
    }
  }

  @Test
  void expectAsymmetricShapesWork() {
    try (var A = NDArray.random(2, 600);
        var B = NDArray.random(600, 350)) {
      var vecResult = TensorContraction.vectorAPI(A, B, 1, 0);
      assertArrayEquals(new long[] {2, 350}, vecResult.shape());
      for (int r = 0; r < 2; r++) {
        for (int c = 0; c < 10; c++) {
          int col = c * 35;
          float expected = 0;
          for (int k = 0; k < 600; k++) {
            expected += A.get(r, k) * B.get(k, col);
          }
          assertEquals(expected, vecResult.get(r, col), 1e-3f);
        }
      }
    }
  }

  @Test
  void expectContractionPerforms2D() {
    var t0 = LocalDateTime.now();
    var size = 10;
    for (int i = 0; i < 10; i++) {
      IO.println("Test 1, size=%d".formatted(size));
      try (var A = NDArray.random(size, size)) {
        var t1 = LocalDateTime.now();
        IO.println(
            "A %s created in %s"
                .formatted(Arrays.toString(A.shape()), TimeUtil.getHumanReadableDuration(t0, t1)));
        t0 = LocalDateTime.now();
        try (var B = NDArray.random(size, size)) {
          t1 = LocalDateTime.now();
          IO.println(
              "B %s created in %s"
                  .formatted(
                      Arrays.toString(B.shape()), TimeUtil.getHumanReadableDuration(t0, t1)));

          compareImplementations(A, B);
        }
      }

      size *= 2;
    }
  }

  private static void compareImplementations(NDArray A, NDArray B) {
    LocalDateTime t1;
    LocalDateTime t0;
    t0 = LocalDateTime.now();
    try (var C = TensorContraction.vectorAPI(A, B, 1, 0)) {
      t1 = LocalDateTime.now();
      IO.println(
          "[Vector API] C=A·B %s calculated in %s"
              .formatted(Arrays.toString(C.shape()), TimeUtil.getHumanReadableDuration(t0, t1)));

      t0 = LocalDateTime.now();
      try (var D = TensorContraction.loop(A, B, 1, 0)) {
        t1 = LocalDateTime.now();
        IO.println(
            "[Loop] C=A·B %s calculated in %s"
                .formatted(Arrays.toString(D.shape()), TimeUtil.getHumanReadableDuration(t0, t1)));
        //        assertEquals(
        //            D,
        //            C,
        //            "Vector API -> Expected:\n%s\n\nBut got this instead:\n%s"
        //                .formatted(dumpValues(D), dumpValues(C)));
      }
    }
  }

  private void assertResultMatches(NDArray A, NDArray B, NDArray R, int indexA, int indexB) {
    var t0 = LocalDateTime.now();
    var loopResult = TensorContraction.loop(A, B, indexA, indexB);
    var t1 = LocalDateTime.now();
    IO.println("Loop implementation took %s".formatted(TimeUtil.getHumanReadableDuration(t0, t1)));
    assertEquals(
        R,
        loopResult,
        "Loop -> Expected:\n%s\n\nBut got this instead:\n%s"
            .formatted(dumpValues(R), dumpValues(loopResult)));
    t0 = LocalDateTime.now();
    var vectorAPIResult = TensorContraction.vectorAPI(A, B, indexA, indexB);
    t1 = LocalDateTime.now();
    IO.println(
        "VectorAPI implementation took %s".formatted(TimeUtil.getHumanReadableDuration(t0, t1)));
    assertEquals(
        R,
        vectorAPIResult,
        "Vector API -> Expected:\n%s\n\nBut got this instead:\n%s"
            .formatted(dumpValues(R), dumpValues(loopResult)));
  }
}
