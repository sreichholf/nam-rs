//! Hot-path benchmark for `process_buffer`, the block entry point.
//!
//! Covers the real capture shapes: an A1 WaveNet, the A2 SlimmableContainer most
//! captures ship as (both the full and half-size submodels), and the recurrent
//! LSTM. Throughput is set per-sample, so Criterion reports time/sample directly
//! (read the per-iteration time and divide by `BLOCK`, or invert the reported
//! elements/s).
//!
//! ```bash
//! cargo bench
//! ```
//!
//! To compare a block-kernel prototype against this per-sample baseline, run
//! `cargo bench` on the baseline, then again after the change — Criterion prints the
//! delta automatically.

use std::hint::black_box;
use std::path::Path;

use criterion::measurement::WallTime;
use criterion::{criterion_group, criterion_main, BenchmarkGroup, Criterion, Throughput};
use nam_rs::{Model, NamModel};

const BLOCK: usize = 512;

/// Realistic fixtures committed to the repo. The tiny identity models are too small
/// to be representative of a real inference load.
const MODELS: &[(&str, &str)] = &[
    ("wavenet_a1", "tests/fixtures/reference_standard.nam"),
    ("wavenet_a2", "tests/fixtures/namcore_a2.nam"),
    (
        "lstm_standard",
        "tests/fixtures/reference_lstm_standard.nam",
    ),
];

/// The A2 container has a half-size submodel, which is the 3-channel shape the
/// group-tail path handles. Build it separately and select submodel 0.
const A2_HALF: (&str, &str) = ("wavenet_a2_half", "tests/fixtures/namcore_a2.nam");

fn load(rel: &str) -> Model {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    let json = std::fs::read_to_string(path).expect("read model");
    let model = NamModel::from_json_str(&json).expect("parse model");
    Model::from_nam(&model).expect("build model")
}

fn load_slim(rel: &str, index: usize) -> Model {
    let mut model = load(rel);
    match &mut model {
        Model::Slimmable(s) => s.select(index),
        _ => panic!("{rel} is not a SlimmableContainer"),
    }
    model
}

fn bench_pair(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    mut ps: Model,
    mut block: Model,
) {
    // `per_sample`: the per-sample loop (the old `process_buffer` body, the
    // baseline). `block`: the planar block kernel. Same weights, same bench run —
    // a clean A/B with no reliance on a saved historical baseline.
    //
    // Each variant gets its own model and its own buffer seeded from the SAME
    // signal. `process_buffer` is in-place, so iterating feeds output back as
    // input; with separate buffers neither variant contaminates the other's input
    // stream (and since the two paths are numerically equal the streams evolve
    // identically, keeping the comparison apples-to-apples and order-independent).
    let seed: Vec<f32> = (0..BLOCK).map(|i| (i as f32 * 0.05).sin() * 0.25).collect();
    let mut ps_buf = seed.clone();
    let mut block_buf = seed;
    // Warm each independently to steady state.
    for s in ps_buf.iter_mut() {
        *s = ps.process_sample(*s);
    }
    block.process_buffer(&mut block_buf);

    group.bench_function(format!("{name}/per_sample"), |b| {
        b.iter(|| {
            for s in ps_buf.iter_mut() {
                *s = ps.process_sample(black_box(*s));
            }
        });
    });
    group.bench_function(format!("{name}/block"), |b| {
        b.iter(|| block.process_buffer(black_box(&mut block_buf)));
    });
}

fn bench_process_buffer(c: &mut Criterion) {
    let mut group = c.benchmark_group("process_buffer");
    group.throughput(Throughput::Elements(BLOCK as u64));

    for &(name, rel) in MODELS {
        bench_pair(&mut group, name, load(rel), load(rel));
    }
    bench_pair(
        &mut group,
        A2_HALF.0,
        load_slim(A2_HALF.1, 0),
        load_slim(A2_HALF.1, 0),
    );

    group.finish();
}

criterion_group!(benches, bench_process_buffer);
criterion_main!(benches);
