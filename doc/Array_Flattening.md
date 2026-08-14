# Flattening a Multi-Dimensional Array into a 1D Array

This document explains how multi-dimensional arrays are mapped onto a linear, one-dimensional memory space using
**row-major order** (where the last index varies the fastest).

## 1. The 3D Case (Example)

Suppose we have a 3D array that has the following structural dimensions:

* **$i$ dimension length ($n_i$):** $5$ (indices range from `0` to `4`)
* **$j$ dimension length ($n_j$):** $4$ (indices range from `0` to `3`)
* **$k$ dimension length ($n_k$):** $4$ (indices range from `0` to `3`)

The total number of elements ($N$) in the array is the product of its dimensions:

$$N = n_i \times n_j \times n_k = 5 \times 4 \times 4 = 80$$

---

### 2. The Flattening Formula

To find the unique 1D index corresponding to any 3D coordinate $(i, j, k)$, we apply the following indexing formula (
assuming 0-based indexing and row-major layout):

$$\text{1D Index} = (i \times n_j \times n_k) + (j \times n_k) + k$$

#### Breakdown of the Logic:

* **$i \times n_j \times n_k$**: Skips past entire 2D "slices" of size $n_j \times n_k$.
* **$j \times n_k$**: Skips past entire 1D rows of size $n_k$ within the current slice.
* **$k$**: The offset position within the current row.

---

### 3. Step-by-Step Verifications

Here is how the formula applies to specific coordinates shown in the example:

| 3D Coordinate $(i, j, k)$ | Mathematical Substitution                               | 1D Index |
|---------------------------|---------------------------------------------------------|----------|
| **$(0, 0, 2)$**           | $(0 \times 4 \times 4) + (0 \times 4) + 2$              | **`2`**  |
| **$(0, 1, 0)$**           | $(0 \times 4 \times 4) + (1 \times 4) + 0$              | **`4`**  |
| **$(0, 1, 3)$**           | $(0 \times 4 \times 4) + (1 \times 4) + 3$              | **`7`**  |
| **$(0, 3, 3)$**           | $(0 \times 4 \times 4) + (3 \times 4) + 3 = 0 + 12 + 3$ | **`15`** |
| **$(1, 0, 0)$**           | $(1 \times 4 \times 4) + (0 \times 4) + 0 = 16 + 0 + 0$ | **`16`** |
| **$(1, 1, 1)$**           | $(1 \times 4 \times 4) + (1 \times 4) + 1 = 16 + 4 + 1$ | **`21`** |

> **Note:** As observed in the sequence, the $k$ index changes the fastest (column-major movement within a row),
> followed by $j$, and finally $i$ changes the slowest. This confirms a classic **row-major order** layout.

## 2. Generalization to $N$-Dimensions

To generalize this to an $N$-dimensional array, let the dimensions of the array be defined by a tuple of sizes:

$$\mathbf{d} = (d_1, d_2, d_3, \dots, d_n)$$

An individual element in this array is located by its multi-dimensional coordinate vector:

$$\mathbf{\iota} = (i_1, i_2, i_3, \dots, i_n) \quad \text{where } 0 \le i_k < d_k$$

### The General Formula

In row-major order, the flat 1D index is calculated by multiplying each coordinate index by the sizes of all the
subsequent dimensions:

$$\text{1D Index} = \sum_{k=1}^{n} \left( i_k \prod_{m=k+1}^{n} d_m \right)$$

*Note: By convention, the empty product $\prod_{m=n+1}^{n} d_m$ (for the very last index $i_n$) is equal to $1$.*

### Expanded Form

Written out sequentially, the summation expands to:

$$\text{1D Index} = i_1(d_2 d_3 \cdots d_n) + i_2(d_3 d_4 \cdots d_n) + \dots + i_{n-1}(d_n) + i_n$$

### Direct Application to 3D Example

Let's see how the iterative approach reconstructs our 3D formula for $(i, j, k)$ with dimensions $(n_i, n_j, n_k)$:

1. Start with the first index: $i$
2. Move to next dimension: $(i \times n_j) + j$
3. Move to final
   dimension: $\mathbf{((i \times n_j) + j) \times n_k + k} \implies i \times n_j \times n_k + j \times n_k + k$

This generalized approach scales seamlessly to arrays of any arbitrary dimension size.