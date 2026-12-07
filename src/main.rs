
use alohars::Matrix;
use std::time::Instant;

fn main() {
    println!("--- alohars 0.8.0 🦀 — Matrix Benchmark ---\n");

    let sizes = [64, 128, 256, 512, 1024];

    println!(
        "{:>8} {:>15} {:>15} {:>12}",
        "Size", "Serial (ms)", "Parallel (ms)", "Speedup"
    );

    println!("{}", "-".repeat(55));

    for &n in &sizes {
        let data_a: Vec<f64> = (0..n * n)
            .map(|i| ((i * 7 + 3) % 97) as f64 / 10.0)
            .collect();

        let data_b: Vec<f64> = (0..n * n)
            .map(|i| ((i * 13 + 5) % 89) as f64 / 10.0)
            .collect();

        let a = Matrix::new(n, n, data_a);
        let b = Matrix::new(n, n, data_b);

        // Serial multiplication
        let t0 = Instant::now();

        let mut serial_data = vec![0.0f64; n * n];

        for i in 0..n {
            for k in 0..n {
                let aik = a.data[i * n + k];

                for j in 0..n {
                    serial_data[i * n + j] +=
                        aik * b.data[k * n + j];
                }
            }
        }

        let serial_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Parallel multiplication
        let t1 = Instant::now();

        let parallel_result = a.try_mul(&b).unwrap();

        let parallel_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // Speedup
        let speedup = serial_ms / parallel_ms;

        println!(
            "{:>8} {:>15.2} {:>15.2} {:>11.2}x",
            n, serial_ms, parallel_ms, speedup
        );

        // Prevent unused result and ensure output exists
        std::hint::black_box(parallel_result);
        std::hint::black_box(serial_data);
    }

    println!("\nBenchmark completed ✓");
}
