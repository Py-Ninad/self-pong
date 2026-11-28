import numpy as np

# TODO 1: create a 1-D array `v` containing [2, 4, 6] and print its shape

v = np.array([2,4,6])
print(v)
print(v.shape)

# TODO 2: create a 2-D array `M` of shape (3, 2) containing any numbers you like
M = np.ones([3,2])
print(M)

# TODO 3: compute `v @ M` -- check the output shape matches what you'd expect
#         from "(3,) dot-product against each of M's 2 columns" -> shape (2,)
print(v @ M)

# TODO 4: compute M.sum(axis=0) and M.sum(axis=1) separately, and by hand
#         verify axis=0 gives one number per COLUMN, axis=1 one per ROW
m_sum = M.sum(axis=0)
print(m_sum)  # [3,3]
m_summ = M.sum(axis=1)
print("shape of M_sum(axis=1)",m_summ.shape)
print("output of M.sum(axis=1)",m_summ)


# TODO 5: create a (4, 3) array of zeros, add a (3,) bias vector to it with
#         plain `+`, and confirm every one of the 4 rows changed identically

zeros = np.zeros([4,3])
print(zeros)
print(zeros.shape)
bias = 3
zb = zeros + bias
print(zb)

# TODO 6: use np.random.seed(0), generate np.random.randn(2,2) TWICE in a row
#         (re-seeding before the second call) and confirm both calls give
#         IDENTICAL output -- this is what "reproducible randomness" means

np.random.seed(0)
X = np.random.randn(2,2)
print("First time seeding 0 output is ",X)

print("Seeding 0 again...")

np.random.seed(0)
Z = np.random.randn(2,2)
print("Second time seeding 0 output is",Z)



# ===================================TEST=========================================================================================

assert v.shape == (3,)
assert (v @ M).shape == (2,)
print("Day 2 OK -- shapes, matrix multiply, broadcasting, and axis all click.")