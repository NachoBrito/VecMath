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

import static org.junit.jupiter.api.Assertions.*;

import es.nachobrito.vecmath.util.TimeUtil;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.util.Arrays;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * @author nacho
 */
class NDArrayTest {

  @Test
  void expectSetGetWorks() {
    try (var t1 = NDArray.of(2)) {
      t1.set(1, 0);
      t1.set(2, 1);
      assertEquals(1, t1.get(0));
      assertEquals(2, t1.get(1));
    } catch (Exception e) {
      throw new RuntimeException(e);
    }
  }

  @Test
  void expectGetReturnsIndividualElements1D() {

    try (var t1 = NDArray.of(new float[] {1, 2, 3})) {
      assertEquals(1, t1.get(0));
      assertEquals(2, t1.get(1));
      assertEquals(3, t1.get(2));
    } catch (Exception e) {
      throw new RuntimeException(e);
    }
  }

  @Test
  void expectGetReturnsIndividualElements2D() {

    try (var t1 = NDArray.of(new float[][] {{1, 2, 3}, {4, 5, 6}})) {
      assertEquals(1, t1.get(0, 0));
      assertEquals(2, t1.get(0, 1));
      assertEquals(3, t1.get(0, 2));
      assertEquals(4, t1.get(1, 0));
      assertEquals(5, t1.get(1, 1));
      assertEquals(6, t1.get(1, 2));
    } catch (Exception e) {
      throw new RuntimeException(e);
    }
  }

  @Test
  void expectGetReturnsIndividualElements3D() {

    try (var t1 =
        NDArray.of(
            new float[][][] {
              {{1, 2}, {3, 4}},
              {{5, 6}, {7, 8}},
              {{9, 10}, {11, 12}}
            })) {
      assertEquals(1, t1.get(0, 0, 0));
      assertEquals(2, t1.get(0, 0, 1));
      assertEquals(3, t1.get(0, 1, 0));
      assertEquals(4, t1.get(0, 1, 1));
      assertEquals(5, t1.get(1, 0, 0));
      assertEquals(6, t1.get(1, 0, 1));
      assertEquals(7, t1.get(1, 1, 0));
      assertEquals(8, t1.get(1, 1, 1));
      assertEquals(9, t1.get(2, 0, 0));
      assertEquals(10, t1.get(2, 0, 1));
      assertEquals(11, t1.get(2, 1, 0));
      assertEquals(12, t1.get(2, 1, 1));
    } catch (Exception e) {
      throw new RuntimeException(e);
    }
  }

  @Test
  void expectInputValidationWorks() {
    try (var t1 = NDArray.random(3)) {
      assertThrows(
          IndexOutOfBoundsException.class,
          () -> {
            t1.get(-1);
          });
      assertThrows(
          IndexOutOfBoundsException.class,
          () -> {
            t1.get(3);
          });
      assertThrows(
          IllegalArgumentException.class,
          () -> {
            t1.get(1, 1);
          });
    } catch (Exception e) {
      throw new RuntimeException(e);
    }
  }

  @Test
  void expectSaveAndLoadWorks2D(@TempDir Path tempDir) throws IOException {
    Path file = tempDir.resolve("ndarray_2d.bin");
    try (var original = NDArray.of(new float[][] {{1.5f, 2.5f, 3.5f}, {4.5f, 5.5f, 6.5f}})) {
      original.saveTo(file);
      assertTrue(Files.exists(file));
      try (var loaded = NDArray.of(file)) {
        assertArrayEquals(original.shape(), loaded.shape());
        assertEquals(original, loaded);
        assertEquals(1.5f, loaded.get(0, 0));
        assertEquals(6.5f, loaded.get(1, 2));
      }
    }
  }

  @Test
  void expectSaveAndLoadWorks3D(@TempDir Path tempDir) throws IOException {
    Path file = tempDir.resolve("ndarray_3d.bin");
    try (var original =
        NDArray.of(
            new float[][][] {
              {{1, 2}, {3, 4}},
              {{5, 6}, {7, 8}}
            })) {
      original.saveTo(file);
      try (var loaded = NDArray.of(file)) {
        assertArrayEquals(original.shape(), loaded.shape());
        assertEquals(original, loaded);
      }
    }
  }

  @Test
  void expectLoadNonExistentFileThrowsException(@TempDir Path tempDir) {
    Path file = tempDir.resolve("non_existent.bin");
    assertThrows(IOException.class, () -> NDArray.of(file));
  }

  @Test
  void expectNDArrayPersistenceDirectCallWorks(@TempDir Path tempDir) throws IOException {
    Path file = tempDir.resolve("direct_persistence.bin");
    try (var original = NDArray.of(new float[] {10.0f, 20.0f, 30.0f})) {
      original.saveTo(file);
      var persistedData = NDArrayPersistence.read(file);
      assertArrayEquals(new long[] {3}, persistedData.lengths());
      assertEquals(10.0f, persistedData.values().get(java.lang.foreign.ValueLayout.JAVA_FLOAT, 0));
      assertEquals(20.0f, persistedData.values().get(java.lang.foreign.ValueLayout.JAVA_FLOAT, 4));
      assertEquals(30.0f, persistedData.values().get(java.lang.foreign.ValueLayout.JAVA_FLOAT, 8));
      persistedData.arena().close();
    }
  }

  @Test
  void expectSaveAndLoadWorksLargeArray(@TempDir Path tempDir) throws IOException {
    Path file = tempDir.resolve("large_ndarray.bin");
    long elements = 5_000_000L; // 20 MB segment
    try (var original = NDArray.random(elements)) {
      original.saveTo(file);
      assertTrue(Files.exists(file));
      try (var loaded = NDArray.of(file)) {
        assertArrayEquals(original.shape(), loaded.shape());
        assertEquals(original, loaded);
        assertEquals(original.get(0), loaded.get(0));
        assertEquals(original.get(elements - 1), loaded.get(elements - 1));
      }
    }
  }

  @Test
  void expectSlicingWorks2Dto1D() {
    try (var array = NDArray.random(3, 3)) {
      try (var slice = array.slice().with(0, 0).build()) {
        assertArrayEquals(new long[] {3}, slice.shape());
        assertEquals(array.get(0, 0), slice.get(0));
        assertEquals(array.get(0, 1), slice.get(1));
        assertEquals(array.get(0, 2), slice.get(2));
      }
    }
  }

  @Test
  void expectSlicingWorks3Dto2D() {
    try (var array = NDArray.random(3, 4, 5)) {
      try (var slice = array.slice().with(0, 2).build()) {
        assertArrayEquals(new long[] {4, 5}, slice.shape());
        assertEquals(array.get(2, 0, 0), slice.get(0, 0));
        assertEquals(array.get(2, 0, 1), slice.get(0, 1));
        assertEquals(array.get(2, 0, 2), slice.get(0, 2));
        assertEquals(array.get(2, 0, 3), slice.get(0, 3));
        assertEquals(array.get(2, 0, 4), slice.get(0, 4));

        assertEquals(array.get(2, 1, 0), slice.get(1, 0));
        assertEquals(array.get(2, 1, 1), slice.get(1, 1));
        assertEquals(array.get(2, 1, 2), slice.get(1, 2));
        assertEquals(array.get(2, 1, 3), slice.get(1, 3));
        assertEquals(array.get(2, 1, 4), slice.get(1, 4));

        assertEquals(array.get(2, 2, 0), slice.get(2, 0));
        assertEquals(array.get(2, 2, 1), slice.get(2, 1));
        assertEquals(array.get(2, 2, 2), slice.get(2, 2));
        assertEquals(array.get(2, 2, 3), slice.get(2, 3));
        assertEquals(array.get(2, 2, 4), slice.get(2, 4));

        assertEquals(array.get(2, 3, 0), slice.get(3, 0));
        assertEquals(array.get(2, 3, 1), slice.get(3, 1));
        assertEquals(array.get(2, 3, 2), slice.get(3, 2));
        assertEquals(array.get(2, 3, 3), slice.get(3, 3));
        assertEquals(array.get(2, 3, 4), slice.get(3, 4));
      }
    }
  }

  @Test
  void expectSlicingPerforms2Dto1D() {
    var t0 = LocalDateTime.now();
    try (var array = NDArray.random((long) 1e7, 500)) {
      var t1 = LocalDateTime.now();
      IO.println(
          "Random %s created in %s"
              .formatted(
                  Arrays.toString(array.shape()), TimeUtil.getHumanReadableDuration(t0, t1)));
      t0 = LocalDateTime.now();
      try (var slice = array.slice().with(1, 100).build()) {
        t1 = LocalDateTime.now();
        IO.println(
            "Slice  %s created in %s"
                .formatted(
                    Arrays.toString(slice.shape()), TimeUtil.getHumanReadableDuration(t0, t1)));

        /* This can make the test flaky, depending on the hardware. In a RYZEN 7 laptop with JDK25,
        the test executes in < 100ms
        */

        // assertTrue(Duration.between(t0, t1).toMillis() <= 100);
        assertArrayEquals(new long[] {array.shape()[0]}, slice.shape());
        for (int i = 0; i < array.shape()[0]; i++) {
          assertEquals(array.get(i, 100), slice.get(i));
        }
      }
    }
  }

  @Test
  void expectIsCloseToWorks() {
    try (var a = NDArray.of(new float[] {1.0f, 2.0f, 3.0f});
         var b = NDArray.of(new float[] {1.00001f, 1.99999f, 3.00002f});
         var c = NDArray.of(new float[] {1.1f, 2.0f, 3.0f});
         var d = NDArray.of(new float[][] {{1.0f}, {2.0f}, {3.0f}})) {

      // Identical or within small tolerance
      assertTrue(a.isCloseTo(a));
      assertTrue(a.isCloseTo(b, 1e-4f));
      assertTrue(a.isCloseTo(b, 1e-4f, 1e-4f));

      // Outside tolerance
      assertFalse(a.isCloseTo(c, 1e-3f));
      assertFalse(a.isCloseTo(null));

      // Shape mismatch
      assertFalse(a.isCloseTo(d));
    }
  }
}
