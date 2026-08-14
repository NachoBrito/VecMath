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

package es.nachobrito.vecmath.challenge;

import es.nachobrito.vecmath.ndarray.NDArray;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;

public class GenerateTestData {
  static void main(String[] args) {
    IO.println("Generating matrix1...");
    try (var matrix1 = NDArray.random((long) 10e6, 250)) {
      IO.println("Generating matrix2...");
      try (var matrix2 = NDArray.random((long) 10e6, 250)) {
        var path1 = Path.of("matrix1.dat");
        var path2 = Path.of("matrix2.dat");
        IO.println("Writing %s (%s)".formatted(path1.toString(), Arrays.toString(matrix1.shape())));
        matrix1.saveTo(path1);
        IO.println("Writing %s (%s)".formatted(path2.toString(), Arrays.toString(matrix2.shape())));
        matrix2.saveTo(path2);
      } catch (IOException e) {
        throw new RuntimeException(e);
      }
    }
  }
}
