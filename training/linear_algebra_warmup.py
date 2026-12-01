import numpy as np

# TODO 1: write a function `manual_dot(a, b)` that computes the dot product
#         of two 1-D arrays using a plain Python `for` loop (sum of a[i]*b[i])

def manual_dot(a,b):
    x = []
    for num,i in enumerate(a):
        output = a[num] * b[num]
        x.append(output)
    # print(x)
    x2 = np.array(x)
    print(x2)
    return sum(x2)

# TODO 2: compare it against NumPy's `a @ b` for a few different vectors --
#         confirm they always agree (within floating-point tolerance)
a = np.array([1.,2.,3.])
b = np.array([4.,5.,6.])
# print(a @ b)

# TODO 3: write a function `manual_matmul(A, B)` that computes matrix
#         multiplication using THREE nested for loops (over rows of A,
#         columns of B, and the shared inner dimension) -- this is slow,
#         that's the point: it makes visible exactly what `A @ B` is doing

def manual_matmul(A,B):
    # print(len(A),len(B))
    m,n = A.shape
    _,p = B.shape
    C = np.zeros([m,p])
    # print(C)
    # print("shape of C:",C.shape)
    for i in range(m):
        for j in range(p):
            C[i,j] = 0.0
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]
    return  C

# TODO 4: compare manual_matmul(A, B) against A @ B for a small (2,3) and
#         (3,2) pair of matrices -- confirm the results match
# TODO 5: pick two matrices with MISMATCHED inner dimensions (e.g. shapes
#         (2,3) and (2,4)) and try A @ B -- read the error NumPy raises,
#         and in a comment explain in your own words why it failed

X = np.array([1.,2.,3.])
Y = np.array([4.,5.,6.,7.])
# print(X @ Y)


# ============================================================ Sanity Check=================================================

# a, b = np.array([1., 2., 3.]), np.array([4., 5., 6.])
# manual_dot(a,b)
# assert np.isclose(manual_dot(a, b), a @ b)
A, B = np.random.randn(2, 3), np.random.randn(3, 2)
manual_matmul(A,B)
assert np.allclose(manual_matmul(A, B), A @ B)
print("Day 3 OK -- your manual dot product and matmul agree with NumPy's.")