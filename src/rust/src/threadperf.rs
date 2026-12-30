//! `--threadperf` sweep benchmark, matching the C++/Zig/Odin harness so the Rust
//! port is benchmarked the same way: run every (T&L, raster) worker-count
//! combination for a fixed frame budget, write one CSV row per combination to
//! `threaadperf.log` in the working directory, then exit.
//!
//! Two deliberate differences, both benign for the measured fps:
//! - the per-variant physics/raster/tail sub-timings are left 0.0 (Rust does not
//!   thread the profiler accumulators through the benchmark); fps/avg_ms are exact.
//! - variants share the running animation rather than re-seeding the physics bodies
//!   each time (the re-seed is for cross-variant determinism, not fps validity).

use std::fs::File;
use std::io::Write;

const MAX_THREADS: i32 = 20;

#[derive(Clone, Copy)]
pub struct Variant {
    pub tl: i32,
    pub raster: i32,
}

/// What the caller should do after a `tick`.
pub enum Tick {
    Continue,
    Switch(Variant), // apply these worker counts for the next variant
    Done,            // sweep finished; caller should exit
}

pub struct ThreadPerf {
    frames_per_variant: i32,
    variants: Vec<Variant>,
    log: File,
    index: usize,
    frames_this_variant: i32,
    started: bool,
    variant_start_ms: u64,
    search_start_ms: u64,
    total_frames: u64,
}

impl ThreadPerf {
    /// Parse argv; `None` unless `--threadperf` is present. On `Some`, opens
    /// `threaadperf.log` and writes its two header lines.
    pub fn from_args() -> Option<ThreadPerf> {
        let args: Vec<String> = std::env::args().collect();
        if !args.iter().any(|a| a == "--threadperf") {
            return None;
        }
        let val = |flag: &str| -> Option<i32> {
            args.iter()
                .position(|a| a == flag)
                .and_then(|i| args.get(i + 1))
                .and_then(|s| s.parse().ok())
        };
        let frames_per_variant = val("--threadperf-frames").unwrap_or(1000).max(1);
        let mut min_tl = val("--threadperf-tl-min").unwrap_or(4).max(1).min(MAX_THREADS);
        let mut max_tl = val("--threadperf-tl-max").unwrap_or(MAX_THREADS).max(1).min(MAX_THREADS);
        let mut min_raster = val("--threadperf-raster-min").unwrap_or(4).max(1).min(MAX_THREADS);
        let mut max_raster = val("--threadperf-raster-max").unwrap_or(MAX_THREADS).max(1).min(MAX_THREADS);
        if min_tl > max_tl {
            std::mem::swap(&mut min_tl, &mut max_tl);
        }
        if min_raster > max_raster {
            std::mem::swap(&mut min_raster, &mut max_raster);
        }

        let mut variants = Vec::new();
        for tl in min_tl..=max_tl {
            for raster in min_raster..=max_raster {
                variants.push(Variant { tl, raster });
            }
        }

        let mut log = File::create("threaadperf.log").expect("open threaadperf.log for writing");
        let _ = writeln!(
            log,
            "threadperf frames_per_variant={} variants={} launched_tl={} launched_raster={} tl_range={}-{} raster_range={}-{}",
            frames_per_variant, variants.len(), MAX_THREADS, MAX_THREADS, min_tl, max_tl, min_raster, max_raster,
        );
        let _ = writeln!(
            log,
            "variant tl_threads raster_threads frames elapsed_ms avg_ms fps avg_physics_wall_ms avg_physics_cpu_ms avg_physics_update_wall_ms avg_physics_sync_wall_ms avg_raster_ms avg_tl_tail_wait_ms total_frames total_elapsed_ms total_avg_ms",
        );
        println!(
            "Thread perf variant 1/{}: TL={} raster={} frames={}",
            variants.len(), variants[0].tl, variants[0].raster, frames_per_variant,
        );

        Some(ThreadPerf {
            frames_per_variant,
            variants,
            log,
            index: 0,
            frames_this_variant: 0,
            started: false,
            variant_start_ms: 0,
            search_start_ms: 0,
            total_frames: 0,
        })
    }

    pub fn first(&self) -> Variant {
        self.variants[0]
    }

    /// Count a rendered frame; call once after each `frame()`.
    pub fn tick(&mut self, now_ms: u64) -> Tick {
        if !self.started {
            self.started = true;
            self.search_start_ms = now_ms;
            self.variant_start_ms = now_ms;
        }
        self.frames_this_variant += 1;
        if self.frames_this_variant < self.frames_per_variant {
            return Tick::Continue;
        }
        self.write_row(now_ms);
        self.index += 1;
        if self.index >= self.variants.len() {
            return Tick::Done;
        }
        self.frames_this_variant = 0;
        self.variant_start_ms = now_ms;
        let v = self.variants[self.index];
        println!(
            "Thread perf variant {}/{}: TL={} raster={} frames={}",
            self.index + 1, self.variants.len(), v.tl, v.raster, self.frames_per_variant,
        );
        Tick::Switch(v)
    }

    fn write_row(&mut self, now_ms: u64) {
        let v = self.variants[self.index];
        let elapsed_ms = now_ms.saturating_sub(self.variant_start_ms);
        let frames = self.frames_this_variant.max(1);
        let avg_ms = elapsed_ms as f64 / frames as f64;
        let fps = if elapsed_ms > 0 {
            1000.0 * frames as f64 / elapsed_ms as f64
        } else {
            0.0
        };
        self.total_frames += frames as u64;
        let total_elapsed_ms = now_ms.saturating_sub(self.search_start_ms);
        let total_avg_ms = if self.total_frames > 0 {
            total_elapsed_ms as f64 / self.total_frames as f64
        } else {
            0.0
        };
        // physics/raster/tail sub-timings are not threaded through the Rust benchmark.
        let _ = writeln!(
            self.log,
            "{} {} {} {} {} {:.6} {:.3} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {} {} {:.6}",
            self.index, v.tl, v.raster, frames, elapsed_ms, avg_ms, fps,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            self.total_frames, total_elapsed_ms, total_avg_ms,
        );
        let _ = self.log.flush();
    }
}
