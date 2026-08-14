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

/**
 * @author nacho
 */
interface RowMajor {

  /**
   * A stride for dimension i is the byte offset in memory required to advance by 1 step along axis
   * i. In a row-major array of float numbers:
   *
   * <ul>
   *   <li>Moving by 1 element along the innermost (last) dimension advances memory by 1 float
   *       (Float.BYTES = 4 bytes).
   *   <li>Moving by 1 element along dimension i skips all the elements of the dimensions to its
   *       right:
   *       <pre>
   *     stride [i] = length [i + 1] × length [i + 2] × … × length [last] × 4  bytes
   *     </pre>
   * </ul>
   *
   * @param shape the length of each dimension
   * @return the strides per dimension
   */
  static long[] calculateStridesInBytes(long[] shape, int byteLength) {
    int rank = shape.length;
    long[] sourceStrides = new long[rank];
    long currentStride = byteLength;
    for (int i = rank - 1; i >= 0; i--) {
      sourceStrides[i] = currentStride;
      currentStride *= shape[i];
    }
    return sourceStrides;
  }

  /**
   * A stride for dimension i is the number of steps required to advance by 1 step along axis i. in
   * a row-major array:
   *
   * <ul>
   *   <li>Moving by 1 element along the innermost (last) dimension advances memory by 1
   *   <li>Moving by 1 element along dimension i skips all the elements of the dimensions to its
   *       right:
   *       <pre>
   *     stride [i] = length [i + 1] × length [i + 2] × … × length [last]
   *     </pre>
   * </ul>
   *
   * @param shape the length of each dimension
   * @return the strides per dimension
   */
  static long[] calculateStrides(long[] shape) {
    return calculateStridesInBytes(shape, 1);
  }
}
