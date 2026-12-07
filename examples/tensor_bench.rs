//! Tensor benchmark: manual serial baseline vs. the rayon-backed element-wise ops.
//!
//! Run with: `cargo run --release --example tensor_bench`
//!
//! The serial baseline is computed directly on `as_slice()`, because `Tensor`
//! picks serial or parallel internally (threshold: `PAR_THRESHOLD` elements).
//! Sizes below the threshold should therefore show a speedup of about 1.0x.
//! Element-wise ops are memory-bound, so expect a smaller speedup than the
//! `Matrix` multiplication benchmark.

use std::hint::black_box;
use std::time::Instant;

use alohars::Tensor;

/// Element counts to test (the first one is below the parallel threshold).
const SIZES: [usize; 4] = [1_000, 100_000, 1_000_000, 5_000_000];

/// Timed repetitions per measurement; the median is reported.
const REPS: usize = 7;

/// Runs `f` once as warm-up, then times `REPS` batches of `iters` calls each
/// (batching makes microsecond-sized workloads measurable) and returns the
/// median time per call in ms.
fn median_ms<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    f();
    let mut times: Vec<f64> = (0..REPS)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..iters {
                f();
            }
            start.elapsed().as_secs_f64() * 1000.0 / iters as f64
        })
        .collect();
    times.sort_by(|a, b| a.total_cmp(b));
    times[REPS / 2]
}

/// Calls per timed batch: more for small tensors, one for large ones.
fn iters_for(n: usize) -> usize {
    (2_000_000 / n).max(1)
}

/// Prints one result row.
fn report(op: &str, n: usize, serial_ms: f64, parallel_ms: f64) {
    println!(
        "{:<10} {:>10} {:>12.4} {:>14.4} {:>8.2}x",
        op,
        n,
        serial_ms,
        parallel_ms,
        serial_ms / parallel_ms
    );
}

/// Builds two deterministic tensors of `n` elements (integer-valued, so
/// serial and parallel results must match exactly).
fn make_pair(n: usize) -> (Tensor<f64>, Tensor<f64>) {
    let a = Tensor::from_vec(&[n], (0..n).map(|i| (i % 97) as f64).collect());
    let b = Tensor::from_vec(&[n], (0..n).map(|i| (i % 89) as f64 + 1.0).collect());
    (a, b)
}

/// Benchmarks one binary element-wise op and checks both paths agree.
///
/// `serial_op` is generic (not a `fn` pointer) so the compiler can inline and
/// vectorize the baseline; otherwise the baseline would be unfairly slow.
fn bench_binary<S, P>(op: &str, n: usize, serial_op: S, parallel_op: P)
where
    S: Fn(f64, f64) -> f64,
    P: Fn(&Tensor<f64>, &Tensor<f64>) -> Tensor<f64>,
{
    let (a, b) = make_pair(n);

    let serial = |a: &Tensor<f64>, b: &Tensor<f64>| -> Vec<f64> {
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(&x, &y)| serial_op(x, y))
            .collect()
    };

    assert_eq!(
        serial(&a, &b).as_slice(),
        parallel_op(&a, &b).as_slice(),
        "{op}: serial and parallel results differ at n = {n}"
    );

    let iters = iters_for(n);
    let serial_ms = median_ms(iters, || {
        black_box(serial(black_box(&a), black_box(&b)));
    });
    let parallel_ms = median_ms(iters, || {
        black_box(parallel_op(black_box(&a), black_box(&b)));
    });
    report(op, n, serial_ms, parallel_ms);
}

/// Benchmarks scalar multiplication and checks both paths agree.
fn bench_scalar(n: usize) {
    let (a, _) = make_pair(n);
    let s = 3.0_f64;

    let serial = |a: &Tensor<f64>| -> Vec<f64> { a.as_slice().iter().map(|&x| x * s).collect() };

    assert_eq!(
        serial(&a).as_slice(),
        (&a * s).as_slice(),
        "scalar*: serial and parallel results differ at n = {n}"
    );

    let iters = iters_for(n);
    let serial_ms = median_ms(iters, || {
        black_box(serial(black_box(&a)));
    });
    let parallel_ms = median_ms(iters, || {
        black_box(black_box(&a) * s);
    });
    report("scalar*", n, serial_ms, parallel_ms);
}

fn main() {
    println!("--- alohars Tensor Benchmark (f64, 1-D tensors) ---");
    println!("rayon threads: {}\n", rayon::current_num_threads());
    println!(
        "{:<10} {:>10} {:>12} {:>14} {:>9}",
        "op", "elements", "serial (ms)", "parallel (ms)", "speedup"
    );
    println!("{}", "-".repeat(60));

    for &n in &SIZES {
        bench_binary("add", n, |x, y| x + y, |a, b| a.try_add(b).unwrap());
        bench_binary("sub", n, |x, y| x - y, |a, b| a.try_sub(b).unwrap());
        bench_binary("hadamard", n, |x, y| x * y, |a, b| a.try_hadamard(b).unwrap());
        bench_scalar(n);
        println!();
    }

    println!("Benchmark completed ✓");
}

