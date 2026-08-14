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

import java.util.Arrays;

/**
 * @author nacho
 */
public class NDArraySliceBuilder {
  private final NDArray array;

  private final long[] min;
  private final long[] max;

  NDArraySliceBuilder(NDArray array) {
    this.array = array;
    var shape = array.shape();
    this.min = new long[shape.length];
    this.max = Arrays.copyOf(shape, shape.length);
  }

  public NDArraySliceBuilder with(int index, long value) {
    this.min[index] = value;
    this.max[index] = value;
    return this;
  }

  public NDArray build() {
    return NDArray.of(this.array, this.min, this.max);
  }
}
