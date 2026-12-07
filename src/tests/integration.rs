use alohars::{Matrix, MatrixError, al_array};

fn close(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() < eps
}

#[test]
fn double_inverse_returns_original_matrix() {
    let a = al_array![[3, 1], [2, 4]];
    let inv = a.inverse().unwrap();
    let double_inv = inv.inverse().unwrap();

    for i in 0..2 {
        for j in 0..2 {
            assert!(
                close(double_inv[(i, j)], a[(i, j)], 1e-9),
                "mismatch at ({},{}): {} vs {}",
                i, j, double_inv[(i, j)], a[(i, j)]
            );
        }
    }
}

#[test]
fn determinant_of_product_equals_product_of_determinants() {
    let a = al_array![[2, 0], [1, 3]];
    let b = al_array![[1, 4], [0, 2]];

    let det_a = a.det().unwrap();
    let det_b = b.det().unwrap();
    let det_product = (&a * &b).det().unwrap();

    assert!(
        close(det_product, det_a * det_b, 1e-9),
        "det(A*B)={} but det(A)*det(B)={}",
        det_product, det_a * det_b
    );
}

#[test]
fn transpose_of_product_equals_reversed_product_of_transposes() {
    let a = al_array![[1, 2], [3, 4], [5, 6]];
    let b = al_array![[1, 0, 1], [0, 1, 0]];

    let lhs = (&a * &b).transpose();
    let rhs = &b.transpose() * &a.transpose();

    assert_eq!(lhs.data, rhs.data);
    assert_eq!((lhs.rows, lhs.cols), (rhs.rows, rhs.cols));
}

#[test]
fn parallel_and_serial_paths_agree_on_large_addition() {
    let n = 50;
    let data_a: Vec<f64> = (0..n * n).map(|i| i as f64).collect();
    let data_b: Vec<f64> = (0..n * n).map(|i| (i * 2) as f64).collect();

    let a = Matrix::new(n, n, data_a.clone());
    let b = Matrix::new(n, n, data_b.clone());

    let result = (&a + &b).data;
    let expected: Vec<f64> = data_a.iter().zip(data_b.iter())
        .map(|(x, y)| x + y)
        .collect();

    assert_eq!(result, expected);
}

#[test]
fn parallel_and_serial_paths_agree_on_large_multiplication() {
    let n = 40;
    let data: Vec<f64> = (0..n * n).map(|i| (i % 13) as f64).collect();
    let a = Matrix::new(n, n, data.clone());
    let eye = Matrix::eye(n);

    let result = a.try_mul(&eye).unwrap();
    assert_eq!(result.data, data);
}

#[test]
fn chained_error_propagation_through_question_mark() {
    fn compute(a: &Matrix, b: &Matrix) -> Result<f64, MatrixError> {
        let sum = a.try_add(b)?;
        let det = sum.det()?;
        Ok(det)
    }

    let a = al_array![[1, 2], [3, 4]];
    let b = al_array![[1, 2], [3, 4]];
    let result = compute(&a, &b);
    assert!(result.is_ok());

    let rect = al_array![[1, 2, 3]];
    let rect2 = al_array![[4, 5, 6]];
    match compute(&rect, &rect2) {
        Err(MatrixError::NonSquare { .. }) => {}
        other => panic!("expected NonSquare to propagate, got {:?}", other),
    }
}

#[test]
fn al_array_macro_produces_matching_matrix_new() {
    let via_macro = al_array![[1, 2, 3], [4, 5, 6]];
    let via_new = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    assert_eq!(via_macro.data, via_new.data);
    assert_eq!((via_macro.rows, via_macro.cols), (via_new.rows, via_new.cols));
}

#[test]
fn matrix_rand_seeded_is_reproducible_across_calls() {
    let a = Matrix::rand_seeded(6, 6, 123);
    let b = Matrix::rand_seeded(6, 6, 123);
    assert_eq!(a.data, b.data);
}

#[test]
fn matrix_randn_then_used_in_matmul_does_not_panic() {
    let a = Matrix::randn_seeded(4, 4, 99);
    let b = Matrix::eye(4);
    let product = &a * &b;
    assert_eq!(product.data, a.data);
}

#[test]
fn tensor_rand_seeded_is_reproducible_across_calls() {
    let a: alohars::Tensor<f64> = alohars::Tensor::rand_seeded(&[3, 3], 55);
    let b: alohars::Tensor<f64> = alohars::Tensor::rand_seeded(&[3, 3], 55);
    assert_eq!(a.as_slice(), b.as_slice());
}

#[test]
fn tensor_randn_seeded_is_reproducible_across_calls() {
    let a: alohars::Tensor<f64> = <alohars::Tensor<f64>>::randn_seeded(&[2, 2, 2], 8);
    let b: alohars::Tensor<f64> = <alohars::Tensor<f64>>::randn_seeded(&[2, 2, 2], 8);
    assert_eq!(a.as_slice(), b.as_slice());
}

// ── New: TensorError integration tests ───────────────────────────────────

#[test]
fn tensor_try_from_vec_propagates_through_question_mark() {
    use alohars::{Tensor, TensorError};

    fn build(shape: &[usize], data: Vec<f64>) -> Result<f64, TensorError> {
        let t = Tensor::try_from_vec(shape, data)?;
        Ok(t.as_slice().iter().sum())
    }

    assert!(build(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).is_ok());
    match build(&[2, 2], vec![1.0, 2.0, 3.0]) {
        Err(TensorError::InvalidConstruction { .. }) => {}
        other => panic!("expected InvalidConstruction, got {:?}", other),
    }
}

#[test]
fn tensor_try_add_chains_with_try_get() {
    use alohars::{Tensor, TensorError};

    fn compute(a: &Tensor<f64>, b: &Tensor<f64>) -> Result<f64, TensorError> {
        let sum = a.try_add(b)?;
        let val = sum.try_get(&[0, 0])?;
        Ok(*val)
    }

    let a = Tensor::from_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let b = Tensor::from_vec(&[2, 2], vec![5.0, 6.0, 7.0, 8.0]);
    assert_eq!(compute(&a, &b).unwrap(), 6.0);

    let c = Tensor::from_vec(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    match compute(&a, &c) {
        Err(TensorError::ShapeMismatch { .. }) => {}
        other => panic!("expected ShapeMismatch, got {:?}", other),
    }
}
