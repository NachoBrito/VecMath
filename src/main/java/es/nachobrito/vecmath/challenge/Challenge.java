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
import es.nachobrito.vecmath.operations.TensorContraction;
import es.nachobrito.vecmath.util.TimeUtil;

import java.io.IOException;
import java.nio.file.Path;
import java.time.LocalDateTime;

/**
 * @author nacho
 */
public class Challenge {

  static void main(String[] args) throws IOException {
    executeContender(
        (f1, f2) -> {
          try (var m1 = NDArray.of(f1)) {
            try (var m2 = NDArray.of(f2)) {
              var output = Path.of("ndarray-result.dat");
              TensorContraction.loop(m1, m2, 0, 0).saveTo(output);
              return output;
            }
          } catch (IOException e) {
            throw new RuntimeException(e);
          }
        },
        Path.of("matrix1.dat"),
        Path.of("matrix2.dat"));
  }

  private static void executeContender(Contender contender, Path matrix1, Path matrix2)
      throws IOException {
    var t0 = LocalDateTime.now();
    var result = contender.multiply(matrix1, matrix2);
    var t1 = LocalDateTime.now();

    IO.println(
        "%s: %s"
            .formatted(
                contender.getClass().getSimpleName(), TimeUtil.getHumanReadableDuration(t0, t1)));
    // todo: validate result.
  }
}
