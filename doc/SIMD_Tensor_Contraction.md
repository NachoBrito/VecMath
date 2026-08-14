# Cache-Blocked SIMD Tensor Contraction in `NDArray`

This document details the design, mathematical formulation, memory architecture, and SIMD implementation of the [`NDArray.contract()`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/NDArray.java#L157-L202) method in `VecMath`.

> 💡 **Interactive 3D Visualization**: An interactive 3D visualizer showing cache-blocked tile partitioning, on-demand panel packing, and SIMD register accumulation is available in [`simd_tensor_contraction_visualization.html`](file:///home/nacho/github/VecMath/doc/simd_tensor_contraction_visualization.html).

---

## 1. High-Level Overview

Tensor contraction generalizes matrix multiplication, dot products, and tensor outer products to arbitrary $N$-dimensional tensors. Given two tensors $A$ and $B$, contraction computes the sum of products across specified pairs of matching dimensions (`indexA` and `indexB`):

```java
// Example: Contract axis 1 of A with axis 0 of B
try (NDArray A = NDArray.of(new float[][] {{1, 2, 3}, {4, 5, 6}});
     NDArray B = NDArray.of(new float[][] {{1, 1}, {2, 2}, {3, 3}})) {
    NDArray C = NDArray.contract(A, new int[] {1}, B, new int[] {0});
    System.out.println(Arrays.toString(C.shape())); // [2, 2]
}
```

### Key Architectural Pillars

```mermaid
flowchart LR
    subgraph Input["1. Input Tensors"]
        A["Tensor A (Rank Na)"]
        B["Tensor B (Rank Nb)"]
    end

    subgraph Subspace["2. Subspace Mapping"]
        FreeA["Free Axes A (M)"]
        Contract["Contracted Axes (K)"]
        FreeB["Free Axes B (N)"]
    end

    subgraph Blocking["3. Cache-Blocked Engine"]
        TileA["Scalar On-The-Fly A (Mb)"]
        TileB["L2 Packed Panel Bc (Kb x Nb)"]
    end

    subgraph SIMD["4. SIMD Micro-Kernel"]
        FMA["4x Unrolled Vector FMA (FloatVector)"]
    end

    subgraph Output["5. Output Tensor"]
        C["Result NDArray C (Shape: FreeA + FreeB)"]
    end

    A --> FreeA & Contract
    B --> Contract & FreeB
    FreeA & Contract --> TileA
    Contract & FreeB --> TileB
    TileA & TileB --> FMA
    FMA --> C
```

1. **Bounded $\mathcal{O}(1)$ Working Memory**: Eliminates multi-gigabyte upfront tensor permutation buffers by streaming cache-sized tiles ($M_b \times K_b \times N_b$).
2. **On-The-Fly Subspace Indexing**: Tensor $A$ is addressed directly in memory using precomputed coordinate strides, avoiding any allocation for $A$.
3. **Thread-Local L2 Panel Packing**: When tensor $B$ is not contiguous along the contracted axes, small $K_b \times N_b$ panels ($\le 256\text{ KB}$) are packed on demand into reusable thread-local buffers.
4. **4-Way Unrolled SIMD FMA Micro-Kernel**: Hardware-accelerated computation using Java 22+ Vector API (`FloatVector.fma`) with 256-bit / 512-bit register accumulation.
5. **Zero-Copy Identity Fast Paths**: When dimensions already match row-major order, memory copying and panel packing are completely bypassed.

---

## 2. Mathematical Formulation & Coordinate Subspaces

Let tensor $A$ have shape $\mathbf{s}_A$ with rank $r_A$, and tensor $B$ have shape $\mathbf{s}_B$ with rank $r_B$. Contraction is specified by index pairs `indexA` and `indexB` of length $C$.

### 2.1 Subspace Partitioning

The dimensions of each tensor are partitioned into disjoint sets of **Free** and **Contracted** axes:

| Subspace | Definition in $A$ | Definition in $B$ | Size / Element Count |
| :--- | :--- | :--- | :--- |
| **Free $A$** | $\text{freeA} = \{ i \in [0, r_A) \mid i \notin \text{indexA} \}$ | — | $M = \prod_{i \in \text{freeA}} \mathbf{s}_A[i]$ |
| **Contracted** | $\text{contractA} = \text{indexA}$ | $\text{contractB} = \text{indexB}$ | $K = \prod_{k \in \text{contractA}} \mathbf{s}_A[k] = \prod_{k \in \text{contractB}} \mathbf{s}_B[k]$ |
| **Free $B$** | — | $\text{freeB} = \{ j \in [0, r_B) \mid j \notin \text{indexB} \}$ | $N = \prod_{j \in \text{freeB}} \mathbf{s}_B[j]$ |

The resulting tensor $C$ has rank $(r_A - C) + (r_B - C)$ with shape:

$$\mathbf{s}_C = \left[ \mathbf{s}_A[\text{freeA}_0], \dots, \mathbf{s}_A[\text{freeA}_{\text{last}}], \mathbf{s}_B[\text{freeB}_0], \dots, \mathbf{s}_B[\text{freeB}_{\text{last}}] \right]$$

### 2.2 Linear Index Separation Theorem

In row-major layout with strides $\mathbf{S}$, the memory address of an element at coordinates $\mathbf{c}$ is:

$$\text{offset}(\mathbf{c}) = \sum_{d=0}^{r-1} c_d \times S_d$$

Because the axis sets are partitioned into disjoint free and contracted components:

$$\text{offset}_A(i, k) = \text{offsetFree}_A(i) + \text{offsetContract}_A(k)$$

$$\text{offset}_B(k, j) = \text{offsetContract}_B(k) + \text{offsetFree}_B(j)$$

$$\text{offset}_C(i, j) = i \times N + j$$

Where $i \in [0, M)$, $k \in [0, K)$, and $j \in [0, N)$.

---

## 3. Subspace Indexing Engine

The [`SubspaceIndexer`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/RowMajorTensorContraction.java#L38-L85) class maps linear 1D subspace coordinates to native memory offsets:

```java
final class SubspaceIndexer {
    final int rank;
    final long[] subStrides;
    final long[] origStrides;
    final boolean isSingleDim;

    SubspaceIndexer(long[] fullShape, long[] fullStrides, int[] axes) {
        this.rank = axes.length;
        this.subStrides = new long[rank];
        this.origStrides = new long[rank];
        long[] subShape = new long[rank];
        for (int i = 0; i < rank; i++) {
            subShape[i] = fullShape[axes[i]];
            this.origStrides[i] = fullStrides[axes[i]];
        }
        long cur = 1;
        for (int i = rank - 1; i >= 0; i--) {
            this.subStrides[i] = cur;
            cur *= subShape[i];
        }
        this.isSingleDim = (rank == 1);
    }

    long getOffset(long flatIdx) {
        if (rank == 0) return 0;
        if (isSingleDim) return flatIdx * origStrides[0];
        long offset = 0;
        long rem = flatIdx;
        for (int i = 0; i < rank; i++) {
            long coord = rem / subStrides[i];
            rem = rem % subStrides[i];
            offset += coord * origStrides[i];
        }
        return offset;
    }
}
```

---

## 4. Cache-Blocked Panel Packing (BLIS Strategy)

Standard tensor contraction approaches permute and copy entire tensors upfront, requiring $\mathcal{O}(|A| + |B|)$ auxiliary native memory. For large arrays (e.g. $10\text{ GB}$ tensors), this leads to excessive memory consumption and high OS page fault overhead.

`VecMath` implements **Cache-Blocked Panel Packing**:

```
           Logical Tensor A                                Logical Tensor B
   ┌──────────────────────────────┐                ┌──────────────────────────────┐
   │                              │                │                              │
   │   ┌──────────────┐           │                │      ┌──────────────┐        │
   │   │ Ac (Mb x Kb) │ (Kb)      │       ×        │      │ Bc (Kb x Nb) │ (Nb)   │
   │   │ (Mb = 64)    │           │                │      │ (Kb = 256)   │        │
   │   └──────────────┘           │                │      └──────────────┘        │
   └──────────────────────────────┘                └──────────────────────────────┘
       Streamed on the fly                             Packed into L2 buffer
       (0 bytes allocated)                             (256 KB ThreadLocal)
```

### Tile Dimensions

- **$M_b = 64$**: Row tile size. Fits in CPU L1 data cache.
- **$K_b = 256$**: Contracted reduction tile size.
- **$N_b = 256$**: Column tile size. Sized for CPU L2 cache and vector unrolling.

### Thread-Local Working Buffer

```java
// Fixed 256 KB buffer per thread: O(1) auxiliary memory
ThreadLocal<float[]> PACKED_B_BUFFER =
    ThreadLocal.withInitial(() -> new float[BLOCK_K * BLOCK_N]);
```

---

## 5. SIMD Micro-Kernel Implementation

The compute core in [`computeMicroKernelRow`](file:///home/nacho/github/VecMath/src/main/java/es/nachobrito/vecmath/ndarray/RowMajorTensorContraction.java#L265-L380) executes a **4-way unrolled Fused Multiply-Add (FMA)** loop using Java's Vector API (`jdk.incubator.vector`):

```java
// 1. Initialize or load accumulators
FloatVector acc0 = (k0 == 0) ? FloatVector.zero(SPECIES) : FloatVector.fromMemorySegment(SPECIES, C, cOffset0, ...);
FloatVector acc1 = (k0 == 0) ? FloatVector.zero(SPECIES) : FloatVector.fromMemorySegment(SPECIES, C, cOffset1, ...);
FloatVector acc2 = (k0 == 0) ? FloatVector.zero(SPECIES) : FloatVector.fromMemorySegment(SPECIES, C, cOffset2, ...);
FloatVector acc3 = (k0 == 0) ? FloatVector.zero(SPECIES) : FloatVector.fromMemorySegment(SPECIES, C, cOffset3, ...);

// 2. Unrolled FMA vector accumulation
for (int k = 0; k < curK; k++) {
    float aVal = isIdentityA ? A.getAtIndex(JAVA_FLOAT, aFreeOffset + (k0 + k))
                             : A.getAtIndex(JAVA_FLOAT, aFreeOffset + offsetContractA[k]);
    FloatVector vecA = FloatVector.broadcast(SPECIES, aVal);

    int bRowIndex = k * (int) curN;
    FloatVector vecB0 = FloatVector.fromArray(SPECIES, packedB, bRowIndex + j);
    FloatVector vecB1 = FloatVector.fromArray(SPECIES, packedB, bRowIndex + j + laneCount);
    FloatVector vecB2 = FloatVector.fromArray(SPECIES, packedB, bRowIndex + j + 2 * laneCount);
    FloatVector vecB3 = FloatVector.fromArray(SPECIES, packedB, bRowIndex + j + 3 * laneCount);

    acc0 = vecA.fma(vecB0, acc0);
    acc1 = vecA.fma(vecB1, acc1);
    acc2 = vecA.fma(vecB2, acc2);
    acc3 = vecA.fma(vecB3, acc3);
}

// 3. Store result to native MemorySegment
acc0.intoMemorySegment(C, cOffset0, ...);
acc1.intoMemorySegment(C, cOffset1, ...);
acc2.intoMemorySegment(C, cOffset2, ...);
acc3.intoMemorySegment(C, cOffset3, ...);
```

---

## 6. Multi-Threading Work Partitioning

To maximize multi-core performance:
- The outer loop partitions $M$-blocks ($i_0 \dots i_0 + M_b$) across parallel worker threads via `java.util.stream.LongStream.range(0, numMBlocks).parallel()`.
- Each worker thread writes to a **strictly disjoint range of rows** in destination segment $C$.
- No synchronized locks, atomic operations, or critical sections are needed.

---

## 7. Complexity Analysis

| Metric | Upfront Permutation Approach | Cache-Blocked Implementation |
| :--- | :--- | :--- |
| **Time Complexity** | $\mathcal{O}(M \cdot K \cdot N)$ | $\mathbf{\mathcal{O}(M \cdot K \cdot N)}$ *(with higher cache hit rate)* |
| **Auxiliary Memory** | $\mathcal{O}(|A| + |B|) = \mathcal{O}(MK + KN)$ *(persistent)* | $\mathbf{\mathcal{O}(1)}$ *($\le 256\text{ KB}$ per thread)* |
| **Peak Native Memory** | $\mathcal{O}(MN + MK + KN)$ | $\mathbf{\mathcal{O}(MN) + 256\text{ KB}}$ |
| **GC / Allocation Churn** | High (large temporary arrays) | **Zero (reused ThreadLocal buffers)** |

---

## 8. Interactive 3D Visualizer

Open [`simd_tensor_contraction_visualization.html`](file:///home/nacho/github/VecMath/doc/simd_tensor_contraction_visualization.html) in any browser for an interactive 3D walkthrough:

### Selectable Examples
- **128 × 128 Matrix (>64 Multi-Iteration)**: Matrices $A [128, 128]$ and $B [128, 128]$ requiring $2 \times 2 \times 2 = 8$ block iterations across $M, K, N$ cache tiles ($M_b=64, K_b=64, N_b=64$).
- **2D Matrix × 1D Vector**: Shape $[4, 3] \times [3] \to [4]$.
- **2D Matrix × 2D Matrix**: Shape $[3, 4] \times [4, 5] \to [3, 5]$.
- **3D Tensor × 3D Tensor**: Shape $[2, 3, 4] \times [4, 5, 2] \to [2, 3, 5, 2]$.

### Animation Stages & Memory Hierarchy
1. **Stage 1: Multi-Dimensional Tensors**: Displays input tensors with color-coded coordinate axes.
2. **Stage 2: Cache-Blocked Partitioning**: Shows the 2D block-grid decomposition into cache tiles ($M_b \times K_b$ and $K_b \times N_b$).
3. **Stage 3: L1 / L2 Cache Hierarchy & Iteration Streaming**: 
   - **L1 Data Cache (Cyan Tray)**: Holds active tile/row $A[i, :]$ streamed with zero allocation.
   - **L2 Cache Panel (Amber Tray)**: Holds the packed $K_b \times N_b$ panel of $B$ in a reusable $256\text{ KB}$ thread-local buffer.
   - **Iteration Accumulation**: In multi-iteration contractions ($K > K_b$), registers accumulate partial products across iterations before final write.
4. **Stage 4: SIMD Vector Micro-Op Execution**: Shows live vector register lanes:
   - `vecA`: 8-lane scalar broadcast from L1 cache (`FloatVector.broadcast`).
   - `vecB0..3`: 4 parallel vector chunk loads (32 floats) from the L2 panel.
   - `acc0..3`: 4-way unrolled Fused Multiply-Add vector accumulation (`acc = vecA.fma(vecB, acc)`).
5. **Stage 5: Output Tensor Assembly**: Shows the final output tensor $C$ assembled with bounded $\mathcal{O}(1)$ working memory.
