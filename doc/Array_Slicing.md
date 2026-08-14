# Array Slicing in `NDArray`

This document explains how the [`NDArray`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java) class implements multi-dimensional array slicing, dimension reduction, stride calculation, and high-performance native memory copying using Java 22+ Foreign Function & Memory (FFM) API.

---

## 1. High-Level Architecture

Slicing in `VecMath` extracts a sub-region or lower-dimensional view from an existing $N$-dimensional `NDArray` and creates a new `NDArray` containing the sliced data.

The slicing system consists of three main components:

1. **Fluent Builder (`NDArraySliceBuilder`)**: [`NDArraySliceBuilder`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArraySliceBuilder.java) provides a developer-friendly API for specifying fixed axis indices.
2. **Factory Method (`NDArray.of`)**: [`NDArray.of(source, min, max)`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L131-L152) validates index boundaries, computes the target shape (handling rank reduction), allocates native off-heap memory, and delegates data transfer.
3. **Optimized Copy Engine (`copyFrom`)**: Implements dual execution strategies (sequential and parallel) and contiguous memory chunking via FFM [`MemorySegment.copy`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L253).

---

## 2. API & Usage

### 2.1 Fluent Slicing with `NDArraySliceBuilder`

The primary entry point for slicing an array is the [`NDArray.slice()`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L81-L83) method, which returns an [`NDArraySliceBuilder`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArraySliceBuilder.java).

```java
// Create a 3D array of shape [3, 4, 5]
try (NDArray array = NDArray.random(3, 4, 5)) {
    // Fix axis 0 to index 2; leaves dimensions 1 and 2 intact -> Resulting shape: [4, 5]
    try (NDArray slice = array.slice().with(0, 2).build()) {
        System.out.println(Arrays.toString(slice.shape())); // [4, 5]
    }
}
```

### 2.2 Low-Level Bounds Slicing with `NDArray.of`

Under the hood, `NDArraySliceBuilder` initializes bounding arrays `min` and `max`:
- `min`: initialized to `[0, 0, ..., 0]`.
- `max`: initialized to `shape` `[d_0, d_1, ..., d_{n-1}]`.
- `.with(axis, index)` sets `min[axis] = index` and `max[axis] = index`.

You can also invoke [`NDArray.of(source, min, max)`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L131-L152) directly to specify custom ranges along any dimension:

```java
long[] min = new long[] {0, 1, 0};
long[] max = new long[] {2, 3, 5};
NDArray slice = NDArray.of(sourceArray, min, max);
```

---

## 3. Shape Determination & Rank Reduction

When creating a slice, the output shape (number of dimensions and their lengths) is determined by comparing `min[i]` and `max[i]` for each axis $i$:

| Condition | Axis Behavior | Impact on Output Shape |
| :--- | :--- | :--- |
| **`max[i] - min[i] > 0`** | **Varying dimension** | Retained in slice shape with size `max[i] - min[i]` |
| **`max[i] - min[i] == 0`** | **Fixed dimension** | **Collapsed / Dropped** (rank reduced by 1) |

### Mathematical Rules for Shape Calculation

Given an original rank-$N$ array with shape $\mathbf{d} = (d_0, d_1, \dots, d_{N-1})$:

$$\text{Output Rank } R' = \sum_{i=0}^{N-1} \mathbb{I}(max_i - min_i > 0)$$

Where $\mathbb{I}(P)$ is the indicator function equal to $1$ if $P$ is true, and $0$ otherwise.

#### Examples:

1. **3D to 2D Reduction**:
   - Input shape: $[3, 4, 5]$, `min` = $[2, 0, 0]$, `max` = $[2, 4, 5]$
   - Axis 0: $max_0 - min_0 = 2 - 2 = 0$ (Fixed $\rightarrow$ collapsed)
   - Axis 1: $max_1 - min_1 = 4 - 0 = 4$ (Varying $\rightarrow$ retained size 4)
   - Axis 2: $max_2 - min_2 = 5 - 0 = 5$ (Varying $\rightarrow$ retained size 5)
   - **Output Shape**: $[4, 5]$ (Rank 2)

2. **2D to 1D Reduction**:
   - Input shape: $[10^7, 500]$, `min` = $[0, 100]$, `max` = $[10^7, 100]$
   - Axis 0: $10^7 - 0 = 10^7$ (Varying $\rightarrow$ size $10^7$)
   - Axis 1: $100 - 100 = 0$ (Fixed $\rightarrow$ collapsed)
   - **Output Shape**: $[10^7]$ (Rank 1)

---

## 4. Memory Layout & Stride Mathematics

`NDArray` stores elements in a contiguous off-heap [`MemorySegment`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L33) using **Row-Major Order** ($C$-style layout).

### 4.1 Stride Calculation

To map multi-dimensional coordinates $\mathbf{c} = (c_0, c_1, \dots, c_{N-1})$ to flat native byte offsets in the source memory segment, [`NDArray`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L169-L174) calculates byte strides $S_i$ for each dimension:

$$S_{N-1} = \text{Float.BYTES} = 4 \text{ bytes}$$

$$S_i = S_{i+1} \times d_{i+1} \quad \text{for } i = N-2, N-3, \dots, 0$$

Where $d_k$ is the length of dimension $k$ in the source array.

### 4.2 Source Byte Offset Formula

The flat memory byte offset for coordinate tuple $\mathbf{c}$ in the source array is:

$$\text{srcOffset} = \sum_{i=0}^{N-1} c_i \times S_i$$

---

## 5. Optimized Copy Strategies

Data transfer during slicing is implemented in [`NDArray.copyFrom`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L154-L230). `VecMath` employs several optimizations to maximize memory bandwidth.

```mermaid
flowchart TD
    A["Start copyFrom"] --> B{"Fixed vs Varying"}
    B -->|All fixed - Scalar| C["Copy Single Float Value"]
    B -->|Varying axes exist| D{"Check Innermost Axis N-1"}
    D -->|Innermost Varying| E["Contiguous Block Size = max[N-1] - min[N-1]"]
    D -->|Innermost Fixed| F["Contiguous Block Size = 1 Element"]
    E --> G{"outerCount >= 64 OR totalElements >= 100,000"}
    F --> G
    G -->|No| H["copyFrom_Small: Sequential Loop"]
    G -->|Yes| I["copyFrom_Big: Parallel LongStream"]
```

### 5.1 Innermost Contiguity Optimization

Because memory is row-major, elements along the innermost axis ($i = N-1$) are contiguous in memory.

If axis $N-1$ is a varying dimension ($max_{N-1} > min_{N-1}$):
- **Contiguous Elements**: $K = max_{N-1} - min_{N-1}$
- **Contiguous Bytes**: $K \times \text{Float.BYTES}$

Instead of copying float-by-float, the engine copies an entire contiguous block of $K$ elements ($K \times 4$ bytes) in a single SIMD-accelerated call to [`MemorySegment.copy`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L253).

If axis $N-1$ is fixed ($max_{N-1} == min_{N-1}$), the contiguous block size defaults to $1$ element ($4$ bytes).

---

### 5.2 Small Array Copy Strategy (`copyFrom_Small`)

For smaller slices where `outerCount < 64` and `totalElements < 100,000`, [`copyFrom_Small`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L232-L267) executes sequentially on a single thread:

1. Maintains a coordinate array `currentCoords` initialized to `min`.
2. For each outer slice iteration:
   - Computes `srcOffset = sum(currentCoords[i] * sourceStrides[i])`.
   - Copies `contiguousBytes` from source segment to destination segment at `dstOffset`.
   - Increments `dstOffset += contiguousBytes`.
   - Advances `currentCoords` using row-major coordinate increment arithmetic.

---

### 5.3 Large Array Parallel Strategy (`copyFrom_Big`)

> [!TIP]
> An interactive HTML visualization of this parallel copying algorithm is available at [`optimized_copying_visualization.html`](file:///home/nacho/github/VecMath/doc/optimized_copying_visualization.html).

For large arrays (`outerCount >= 64` or `totalElements >= 100,000`), [`copyFrom_Big`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L269-L304) uses multi-threaded parallel execution via Java `LongStream.range(0, outerCount).parallel()`.

#### Flat Index to Coordinate Decomposition:

Each thread receives a unique outer slice index `outerIdx` $\in [0, \text{outerCount} - 1]$. The thread decomposes `outerIdx` into multi-dimensional coordinates in row-major order:

```java
long tempIdx = outerIdx;
long srcOffset = 0;

for (int i = outerDimsCount - 1; i >= 0; i--) {
    if (min[i] == max[i]) {
        srcOffset += min[i] * sourceStrides[i];
    } else {
        long dimSize = max[i] - min[i];
        long coordInDim = min[i] + (tempIdx % dimSize);
        tempIdx /= dimSize;
        srcOffset += coordInDim * sourceStrides[i];
    }
}
```

#### Parallel Copy Execution:

Once `srcOffset` is calculated, each thread writes its contiguous chunk directly to non-overlapping native memory regions:

```java
long dstOffset = outerIdx * contiguousBytes;
MemorySegment.copy(source.values, srcOffset, this.values, dstOffset, contiguousBytes);
```

Because destination byte ranges `[dstOffset, dstOffset + contiguousBytes)` are completely disjunct, concurrent writes operate without locking or thread contention.

---

## 6. Verification and Unit Tests

Slicing functionality is verified in [`NDArrayTest.java`](file:///home/nacho/github/VecMath/src/test/java/es/nachobrito/vecmath/NDArrayTest.java#L196-L264):

- **2D to 1D Slicing**: [`expectSlicingWorks2Dto1D`](file:///home/nacho/github/VecMath/src/test/java/es/nachobrito/vecmath/NDArrayTest.java#L196-L205) tests extracting 1D rows from 2D matrices.
- **3D to 2D Slicing**: [`expectSlicingWorks3Dto2D`](file:///home/nacho/github/VecMath/src/test/java/es/nachobrito/vecmath/NDArrayTest.java#L207-L237) tests extracting 2D matrices from 3D arrays.
- **High-Performance Large Slicing**: [`expectSlicingPerforms2Dto1D`](file:///home/nacho/github/VecMath/src/test/java/es/nachobrito/vecmath/NDArrayTest.java#L239-L264) verifies slicing a $[10^7, 500]$ tensor (5 billion floats) completes within 100 milliseconds using parallel `copyFrom_Big`.

---

## 7. Summary Table of Key Classes & Methods

| Class / Method | Location | Responsibility |
| :--- | :--- | :--- |
| [`NDArray.slice()`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L81-L83) | [`NDArray.java`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java) | Creates fluent slice builder |
| [`NDArraySliceBuilder.with()`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArraySliceBuilder.java#L37-L41) | [`NDArraySliceBuilder.java`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArraySliceBuilder.java) | Sets fixed index along dimension |
| [`NDArray.of(source, min, max)`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L131-L152) | [`NDArray.java`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java) | Computes shape, collapses rank, allocates segment |
| [`NDArray.copyFrom()`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L154-L230) | [`NDArray.java`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java) | Calculates strides and dispatches copy strategy |
| [`copyFrom_Small`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L232-L267) | [`NDArray.java`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java) | Sequential copy loop for small slices |
| [`copyFrom_Big`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L269-L304) | [`NDArray.java`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java) | Multi-threaded parallel slice copy |
