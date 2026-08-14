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

import static es.nachobrito.vecmath.operations.Coordinates.increment;

import java.util.Arrays;

/**
 * @author nacho
 */
public interface NDArrayDebugging {
  /**
   * @param ndarray and NDArray instance
   * @return a string with all the values
   */
  static String dumpValues(NDArray ndarray) {
    var shape = ndarray.shape();
    var coords = new long[shape.length];
    StringBuilder result = new StringBuilder();
    for (var i = 0; i < ndarray.size(); i++) {
      result.append("%s: %f\n".formatted(Arrays.toString(coords), ndarray.get(coords)));
      increment(coords, shape);
    }
    return result.toString();
  }
}
