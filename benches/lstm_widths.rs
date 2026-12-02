//! LSTM width sweep: the padding and tile geometry across hidden sizes.
//!
//! The cell pads the hidden state to [`LANES`] and computes the gate matrix in
//! [`TILE`]-gate blocks. Both are chosen per architecture, so this sweeps the
//! widths the padding treats differently: below, on, and just past a multiple of
//! eight, plus the trained-model shapes. On aarch64 `process_buffer` is the same
//! code as `process_sample`; on x86-64 it selects the AVX2 build.
//!
//! ```bash
//! cargo bench --bench lstm_widths
//! ```
//!
//! The synthetic weights are deterministic but not trained. They only need to
//! keep the states finite; the timing does not depend on the values.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use nam_rs::{Model, NamModel};

const BLOCK: usize = 128;

/// (hidden size, layers), the shapes the padding math treats differently.
const SHAPES: &[(usize, usize)] = &[
    (1, 1),
    (2, 1),
    (4, 1),
    (8, 1),
    (12, 1),
    (16, 1),
    (18, 1),
    (20, 1),
    (24, 1),
    (16, 2),
    (18, 3),
];

/// A valid `.nam` for a mono LSTM with deterministic weights.
///
/// Built as JSON because `NamModel` and `LstmConfig` are `#[non_exhaustive]` and
/// cannot be constructed with a struct literal outside the crate.
fn model_json(hidden: usize, layers: usize) -> String {
    debug_assert!(layers > 0);
    let h = hidden;
    let layer = |in_dim: usize| 4 * h * (in_dim + h) + 4 * h + 2 * h;
    let n = h + 1 + layer(1) + (layers - 1) * layer(h);
    let mut weights = String::with_capacity(n * 10);
    for i in 0..n {
        if i > 0 {
            weights.push(',');
        }
        let w = ((i * 37 % 23) as f32 - 11.0) * 0.05;
        weights.push_str(&format!("{w}"));
    }
    format!(
        r#"{{"version":"0.5.4","architecture":"LSTM","config":{{"input_size":1,"hidden_size":{h},"num_layers":{layers}}},"weights":[{weights}]}}"#
    )
}

fn build(hidden: usize, layers: usize) -> Model {
    let json = model_json(hidden, layers);
    let nam = NamModel::from_json_str(&json).expect("parse synthetic LSTM");
    Model::from_nam(&nam).expect("build synthetic LSTM")
}

fn bench_widths(c: &mut Criterion) {
    let mut group = c.benchmark_group("lstm_widths");
    group.throughput(Throughput::Elements(BLOCK as u64));
    let seed: Vec<f32> = (0..BLOCK).map(|i| (i as f32 * 0.05).sin() * 0.25).collect();

    for &(hidden, layers) in SHAPES {
        let mut model = build(hidden, layers);
        let mut buf = seed.clone();
        group.bench_function(format!("{hidden}x{layers}"), |b| {
            b.iter(|| model.process_buffer(black_box(&mut buf)));
        });
    }

    group.finish();
}

criterion_group!(benches, bench_widths);
criterion_main!(benches);
