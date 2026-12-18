#pragma once
// A small fixed thread pool and one primitive on top of it, parallel_for.
//
// parallel_for(n, align, fn) splits [0, n) into at most num_threads() contiguous chunks and calls
// fn(begin, end) once per chunk, the first on the calling thread, and returns when all are done.
// Chunk boundaries (except the last end) are multiples of `align`, so a kernel that handles
// 4 or 8 elements at a time sees the same groups as it would in one piece. That is what makes
// results bit-for-bit identical for any thread count: every output element is computed by one
// thread, with the same arithmetic in the same order.
//
// The default is one thread (everything runs inline). If fn throws, the first exception is
// rethrown to the caller after every chunk has finished. A call made from inside a chunk runs inline,
// and calls from different threads take turns. set_num_threads from inside a chunk throws std::logic_error.
// If set_num_threads cannot start every thread it throws and leaves the pool at one thread.

#include <cstddef>
#include <functional>

namespace ember {

void set_num_threads(std::size_t n);  // 1 = no worker threads; n is clamped to 1..256
std::size_t num_threads();
std::size_t hardware_threads();       // what the machine reports, at least 1

void parallel_for(std::size_t n, std::size_t align, const std::function<void(std::size_t, std::size_t)>& fn);

}  // namespace ember
