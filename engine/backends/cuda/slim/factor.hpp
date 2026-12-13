#pragma once

namespace wf::slim_probe {
// All arguments are device addresses on the current device. The pattern
// is a zero-based upper triangle, including one diagonal per row.
void solve(int n, int nnz, int* ptr, int* cols, double* values, double* rhs, double* solution);
}
