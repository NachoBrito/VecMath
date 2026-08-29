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

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Objects;
import java.util.stream.LongStream;

/**
 * @author nacho
 */
public class NDArray implements AutoCloseable {
  private final long[] lengths;
  private final MemorySegment values;
  private final Arena arena;

  /**
   * Creates an empty NDArray with given shape
   *
   * @param lengths per-dimension lengths (shape) of the new NDArray
   */
  private NDArray(long... lengths) {
    if (lengths.length == 0) {
      // scalar special case
      lengths = new long[] {1};
    }
    this.lengths = lengths;
    var size = size(lengths);
    this.arena = Arena.ofShared();
    this.values = this.arena.allocate(ValueLayout.JAVA_FLOAT, size);
  }

  /**
   * Creates a new NDArray from persisted data.
   *
   * @param data the persisted data, as written by the {@link #saveTo(Path)} method.
   */
  private NDArray(NDArrayPersistence.PersistedData data) {
    this.lengths = data.lengths();
    this.values = data.values();
    this.arena = data.arena();
  }

  /**
   * Creates a new NDArray from a file created by the {@link #saveTo(Path)} method.
   *
   * @param path the path to the data file.
   * @throws IOException if the read operation fails.
   */
  private NDArray(Path path) throws IOException {
    this(NDArrayPersistence.read(path));
  }

  /**
   * Returns the shape of this NDArray instance
   *
   * @return the shape (per-dimension length) of this NDArray
   */
  public long[] shape() {
    return Arrays.copyOf(lengths, lengths.length);
  }

  /**
   * Returns the number of elements in this NDArray
   *
   * @return the total number of elements in this NDArray instance
   */
  public long size() {
    return size(lengths);
  }

  /**
   * Calculates the total number of elements from the shape of an NDArray.
   *
   * @param shape the shape (per-dimension lengths)
   * @return the total number of elements.
   */
  public static long size(long[] shape) {
    return LongStream.of(shape).reduce(1, (a, b) -> a * b);
  }

  /**
   * @param indices zero-based indices
   * @return the scalar at the position defined by indices
   */
  public float get(long... indices) {
    long position = calculateOffset(indices);
    return this.values.get(ValueLayout.JAVA_FLOAT, position);
  }

  /**
   * Sets the provided value at the corresponding position
   *
   * @param value the value to store
   * @param indices the indices to store it
   */
  public void set(float value, long... indices) {
    long offset = calculateOffset(indices);
    this.values.set(ValueLayout.JAVA_FLOAT, offset, value);
  }

  /**
   * Maps an n-dimensional coordinate to a flat 1D index (row-major order).
   *
   * @param indices The coordinates of the element: (i_1, i_2, ..., i_n)
   * @return The corresponding flat 1D index.
   */
  private long calculateOffset(long[] indices) {
    if (indices == null || lengths == null) {
      throw new IllegalArgumentException("Arrays cannot be null.");
    }
    if (indices.length != lengths.length) {
      throw new IllegalArgumentException(
          "Indices and dimensions must have the same rank (length).");
    }
    if (indices.length == 0) {
      return 0;
    }

    long flatIndex = 0;
    for (int k = 0; k < indices.length; k++) {
      if (indices[k] < 0 || indices[k] >= lengths[k]) {
        throw new IndexOutOfBoundsException(
            String.format(
                "Index %d is out of bounds for dimension size %d at axis %d",
                indices[k], lengths[k], k));
      }
      flatIndex = (flatIndex * lengths[k]) + indices[k];
    }

    return flatIndex * Float.BYTES;
  }

  /* ----------------------------------------------------------------------------------------------------------------
  FACTORY METHODS
  ----------------------------------------------------------------------------------------------------------------- */

  public static NDArray contract(NDArray A, int[] indexA, NDArray B, int[] indexB) {
    var shapeA = A.shape();
    var ndimA = shapeA.length;
    var shapeB = B.shape();
    var ndimB = shapeB.length;
    RowMajorTensorContraction.validateShapes(shapeA, indexA, shapeB, indexB);

    int numContracted = indexA.length;

    // 1. Determine Free vs Contracted Axes
    boolean[] isContractedA = new boolean[ndimA];
    for (int a : indexA) isContractedA[a] = true;
    int[] freeA = new int[ndimA - numContracted];
    for (int i = 0, p = 0; i < ndimA; i++) if (!isContractedA[i]) freeA[p++] = i;

    boolean[] isContractedB = new boolean[ndimB];
    for (int b : indexB) isContractedB[b] = true;
    int[] freeB = new int[ndimB - numContracted];
    for (int i = 0, p = 0; i < ndimB; i++) if (!isContractedB[i]) freeB[p++] = i;
    long[] resultShape = new long[freeA.length + freeB.length];
    int idx = 0;

    // 2. Create result NDArray
    for (int i = 0; i < shapeA.length; i++) {
      if (!isContractedA[i]) resultShape[idx++] = shapeA[i];
    }
    for (int i = 0; i < shapeB.length; i++) {
      if (!isContractedB[i]) resultShape[idx++] = shapeB[i];
    }
    var result = NDArray.of(resultShape);

    RowMajorTensorContraction.contract(
        result.arena,
        A.values,
        shapeA,
        indexA,
        freeA,
        B.values,
        shapeB,
        indexB,
        freeB,
        result.values,
        resultShape);

    return result;
  }

  /**
   * Fluid interface for NDArray slicing:
   *
   * <pre>
   *     var slice = array
   *        .slice()
   *        .with(index1, value1)
   *        .with(index2, value2)
   *        ...
   *        .build();
   * </pre>
   *
   * @return
   */
  public NDArraySliceBuilder slice() {
    return new NDArraySliceBuilder(this);
  }

  /**
   * Creates a new NDArray as a slice of the given source. For each dimension, values will be read
   * from the min index value to the max index value. If for one dimension min=max, then that
   * dimension will be fixed, and the resulting NDArray will have one less dimension.
   *
   * @param source the NDArray to copy values from
   * @param min the min values of each index
   * @param max the max values of each index
   * @return the new NDArray
   */
  public static NDArray of(NDArray source, long[] min, long[] max) {
    if (min.length != max.length) {
      throw new IllegalArgumentException("Arrays min and max have to be of the same size.");
    }
    int rank = min.length;
    int nonZeroCount = 0;
    for (int i = 0; i < rank; i++) {
      if (max[i] - min[i] > 0) {
        nonZeroCount++;
      }
    }
    long[] lengths = new long[nonZeroCount];
    for (int i = 0, idx = 0; i < rank; i++) {
      long diff = max[i] - min[i];
      if (diff > 0) {
        lengths[idx++] = diff;
      }
    }
    var array = new NDArray(lengths);
    RowMajorCopy.copyFrom(source.values, source.lengths, array.values, array.lengths, min, max);
    return array;
  }

  /**
   * Creates an NDArray instance from a 1D array of values.
   *
   * @param vector the initial array of values
   * @return a new NDArray initialized with the provided data
   */
  public static NDArray of(float[] vector) {
    var ndarray = new NDArray(vector.length);
    MemorySegment.copy(vector, 0, ndarray.values, ValueLayout.JAVA_FLOAT, 0, vector.length);
    return ndarray;
  }

  /**
   * Creates an NDArray instance from a 2d array of values
   *
   * @param matrix the initial array of values
   * @return a new NDArray instance initialized with the provided data
   */
  public static NDArray of(float[][] matrix) {
    var ndarray = new NDArray(matrix.length, matrix[0].length);
    long offset = 0;
    for (float[] floats : matrix) {
      MemorySegment.copy(floats, 0, ndarray.values, ValueLayout.JAVA_FLOAT, offset, floats.length);
      offset += (long) floats.length * Float.BYTES;
    }
    return ndarray;
  }

  /**
   * Creates an NDArray instance from a 3d array of values
   *
   * @param data the initial array of values
   * @return a new NDArray instance initialized with the provided data
   */
  public static NDArray of(float[][][] data) {
    var ndarray = new NDArray(data.length, data[0].length, data[0][0].length);
    long offset = 0;
    for (float[][] matrix : data) {
      for (float[] floats : matrix) {
        MemorySegment.copy(
            floats, 0, ndarray.values, ValueLayout.JAVA_FLOAT, offset, floats.length);
        offset += (long) floats.length * Float.BYTES;
      }
    }
    return ndarray;
  }

  /**
   * Creates an empty NDArray of the given shape.
   *
   * @param lengths the shape for the new NDArray
   * @return a new NDArray of the given shape
   */
  public static NDArray of(long... lengths) {
    return new NDArray(lengths);
  }

  /**
   * Creates an NDArray instance by reading data from the given file.
   *
   * @param path the path to the file, that should have been created with {@link #saveTo(Path)}
   * @return a new NDArray instance containing persisted data
   * @throws IOException if the read operation fails
   */
  public static NDArray of(Path path) throws IOException {
    return new NDArray(path);
  }

  /**
   * Saves this NDArray to the given file
   *
   * @param path the file path to save the data
   * @throws IOException if writing operation fails
   */
  public void saveTo(Path path) throws IOException {
    NDArrayPersistence.write(path, this.lengths, this.values);
  }

  /**
   * Generates a new NDArray of the requested shape, populated with random numbers.
   *
   * @param lengths the shape of the new NDArray
   * @return a new NDArray
   */
  public static NDArray random(long... lengths) {
    /*
    Key optimizations:
    - Fast Float RNG via ThreadLocalRandom:
        - Replaced Math.random() with ThreadLocalRandom.current().nextFloat(), generating float values directly with
          zero lock contention across threads.
    - Chunked Local Buffer & Bulk Memory Copy:
        - Generated random numbers in 1-million-element float[] array buffers per chunk (fitting nicely into CPU L1/L2
          caches) and copied them in a single bulk operation using native MemorySegment.copy.
    - Parallel Execution:
        - Used LongStream.range(0, numChunks).parallel() to divide and distribute chunk generation across available CPU
          cores.
    */
    var length = LongStream.of(lengths).reduce(1L, (a, b) -> a * b);
    var ndarray = new NDArray(lengths);

    final int chunkSize = 1024 * 1024; // 1M elements per chunk (4 MB buffer)
    if (length <= chunkSize) {
      float[] buffer = new float[(int) length];
      var rng = java.util.concurrent.ThreadLocalRandom.current();
      for (int i = 0; i < length; i++) {
        buffer[i] = rng.nextFloat();
      }
      MemorySegment.copy(buffer, 0, ndarray.values, ValueLayout.JAVA_FLOAT, 0, (int) length);
      return ndarray;
    }

    long numChunks = (length + chunkSize - 1) / chunkSize;
    LongStream.range(0, numChunks)
        .parallel()
        .forEach(
            chunkIdx -> {
              long startElement = chunkIdx * chunkSize;
              int count = (int) Math.min(chunkSize, length - startElement);
              float[] buffer = new float[count];
              var rng = java.util.concurrent.ThreadLocalRandom.current();
              for (int i = 0; i < count; i++) {
                buffer[i] = rng.nextFloat();
              }
              MemorySegment.copy(
                  buffer,
                  0,
                  ndarray.values,
                  ValueLayout.JAVA_FLOAT,
                  startElement * Float.BYTES,
                  count);
            });

    return ndarray;
  }

  /* ----------------------------------------------------------------------------------------------------------------
  STANDARD JAVA METHODS
  ----------------------------------------------------------------------------------------------------------------- */

  @Override
  public void close() {
    if (this.arena != null) {
      this.arena.close();
    }
  }

  /**
   * Returns true if two arrays have the same shape and all corresponding elements are equal
   * within specified absolute and relative tolerances (similar to NumPy's allclose).
   *
   * <p>Elements a and b are considered close if:
   * <pre>|a - b| &le; (atol + rtol &times; |b|)</pre>
   *
   * @param other the other NDArray to compare with
   * @param atol absolute tolerance
   * @param rtol relative tolerance
   * @return true if all elements satisfy the tolerance condition, false otherwise
   */
  public boolean isCloseTo(NDArray other, float atol, float rtol) {
    if (other == null || !Arrays.equals(this.lengths, other.lengths)) {
      return false;
    }
    long total = this.size();
    for (long i = 0; i < total; i++) {
      float a = this.values.getAtIndex(ValueLayout.JAVA_FLOAT, i);
      float b = other.values.getAtIndex(ValueLayout.JAVA_FLOAT, i);
      if (Float.isNaN(a) && Float.isNaN(b)) {
        continue;
      }
      if (Float.isInfinite(a) && Float.isInfinite(b) && Math.signum(a) == Math.signum(b)) {
        continue;
      }
      if (Math.abs(a - b) > (atol + rtol * Math.abs(b))) {
        return false;
      }
    }
    return true;
  }

  /**
   * Returns true if two arrays are element-wise equal within an absolute tolerance.
   *
   * @param other the other NDArray to compare with
   * @param tolerance absolute tolerance
   * @return true if all elements satisfy |a - b| &le; tolerance
   */
  public boolean isCloseTo(NDArray other, float tolerance) {
    return isCloseTo(other, tolerance, 0.0f);
  }

  /**
   * Returns true if two arrays are element-wise equal within default tolerance (1e-5).
   *
   * @param other the other NDArray to compare with
   * @return true if all elements satisfy |a - b| &le; (1e-5 + 1e-5 * |b|)
   */
  public boolean isCloseTo(NDArray other) {
    return isCloseTo(other, 1e-5f, 1e-5f);
  }

  @Override
  public boolean equals(Object o) {
    if (o == null || getClass() != o.getClass()) return false;
    NDArray ndArray = (NDArray) o;
    if (!Objects.deepEquals(lengths, ndArray.lengths)) return false;
    return this.values.mismatch(ndArray.values) == -1;
  }

  @Override
  public int hashCode() {
    return Objects.hash(Arrays.hashCode(lengths), values);
  }
}
