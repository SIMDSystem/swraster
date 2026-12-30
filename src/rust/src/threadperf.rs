//! `--threadperf` sweep: run every (T&L, raster) worker-count combination for a
//! fixed number of frames, write one row each to threaadperf.log, then exit.

use crate::physics::StepTimes;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

/// Pool size during a sweep, and the upper limit of both ranges.
pub const MAX_THREADS: i32 = 20;

#[derive(Clone, Copy)]
pub struct Variant {
    pub tl: i32,
    pub raster: i32,
}

pub struct ThreadPerf {
    frames_per_variant: u64,
    variants: Vec<Variant>,
    log: File,
    index: usize,
    search_start: Option<Instant>,
    /// None until the variant's first frame begins.
    variant_start: Option<Instant>,
    frames: u64,
    total_frames: u64,
    physics: StepTimes,
    raster_ms: f64,
    tl_tail_wait_ms: f64,
}

impl ThreadPerf {
    /// None unless `--threadperf` was passed.
    pub fn from_args() -> Option<ThreadPerf> {
        let args: Vec<String> = std::env::args().collect();
        if !args.iter().any(|a| a == "--threadperf") {
            return None;
        }
        let value = |flag: &str, default: i32| -> i32 {
            match args.iter().rposition(|a| a == flag).and_then(|i| args.get(i + 1)) {
                Some(s) => s.parse().unwrap_or(1).max(1),
                None => default,
            }
        };
        let range = |min_flag: &str, max_flag: &str| -> (i32, i32) {
            let a = value(min_flag, 4).min(MAX_THREADS);
            let b = value(max_flag, MAX_THREADS).min(MAX_THREADS);
            (a.min(b), a.max(b))
        };
        let frames_per_variant = value("--threadperf-frames", 1000) as u64;
        let (min_tl, max_tl) = range("--threadperf-tl-min", "--threadperf-tl-max");
        let (min_raster, max_raster) = range("--threadperf-raster-min", "--threadperf-raster-max");
        let variants: Vec<Variant> = (min_tl..=max_tl)
            .flat_map(|tl| (min_raster..=max_raster).map(move |raster| Variant { tl, raster }))
            .collect();

        let mut log = match File::create("threaadperf.log") {
            Ok(f) => f,
            Err(e) => {
                eprintln!("Failed to open threaadperf.log for writing: {e}");
                std::process::exit(1);
            }
        };
        let _ = writeln!(
            log,
            "threadperf frames_per_variant={} variants={} launched_tl={} launched_raster={} tl_range={}-{} raster_range={}-{}",
            frames_per_variant, variants.len(), MAX_THREADS, MAX_THREADS, min_tl, max_tl, min_raster, max_raster,
        );
        let _ = writeln!(
            log,
            "variant tl_threads raster_threads frames elapsed_ms avg_ms fps avg_physics_wall_ms avg_physics_cpu_ms avg_physics_update_wall_ms avg_physics_sync_wall_ms avg_raster_ms avg_tl_tail_wait_ms total_frames total_elapsed_ms total_avg_ms",
        );
        Some(ThreadPerf {
            frames_per_variant,
            variants,
            log,
            index: 0,
            search_start: None,
            variant_start: None,
            frames: 0,
            total_frames: 0,
            physics: StepTimes::default(),
            raster_ms: 0.0,
            tl_tail_wait_ms: 0.0,
        })
    }

    /// The combination to apply, if the coming frame is the first of a variant.
    pub fn pending_variant(&self) -> Option<Variant> {
        if self.variant_start.is_some() {
            return None;
        }
        self.variants.get(self.index).copied()
    }

    /// Start the clock, once the pending variant is applied and the scene reset.
    pub fn start_variant(&mut self) {
        let now = Instant::now();
        self.search_start.get_or_insert(now);
        self.variant_start = Some(now);
        if let Some(v) = self.variants.get(self.index) {
            println!(
                "Thread perf variant {}/{}: TL={} raster={} frames={}",
                self.index + 1, self.variants.len(), v.tl, v.raster, self.frames_per_variant,
            );
        }
    }

    pub fn add_raster(&mut self, raster_ms: f64, tl_tail_wait_ms: f64) {
        self.raster_ms += raster_ms;
        self.tl_tail_wait_ms += tl_tail_wait_ms;
    }

    /// Count a presented frame. `physics` is the variant's running total. Returns
    /// true once the sweep is finished.
    pub fn end_frame(&mut self, physics: StepTimes) -> bool {
        if self.index >= self.variants.len() {
            return true;
        }
        self.frames += 1;
        self.physics = physics;
        if self.frames < self.frames_per_variant {
            return false;
        }
        self.write_row("");
        self.total_frames += self.frames;
        self.frames = 0;
        self.raster_ms = 0.0;
        self.tl_tail_wait_ms = 0.0;
        self.variant_start = None;
        self.index += 1;
        self.index >= self.variants.len()
    }

    fn write_row(&mut self, prefix: &str) {
        let (Some(v), Some(start), Some(search)) =
            (self.variants.get(self.index).copied(), self.variant_start, self.search_start)
        else {
            return;
        };
        let n = self.frames as f64;
        let elapsed_ms = start.elapsed().as_millis() as u64;
        let fps = if elapsed_ms > 0 { 1000.0 * n / elapsed_ms as f64 } else { 0.0 };
        let total_frames = self.total_frames + self.frames;
        let total_elapsed_ms = search.elapsed().as_millis() as u64;
        let _ = writeln!(
            self.log,
            "{}{} {} {} {} {} {:.6} {:.3} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {} {} {:.6}",
            prefix, self.index, v.tl, v.raster, self.frames, elapsed_ms, elapsed_ms as f64 / n, fps,
            self.physics.wall_ms / n, self.physics.cpu_ms / n, self.physics.update_ms / n, self.physics.sync_ms / n,
            self.raster_ms / n, self.tl_tail_wait_ms / n,
            total_frames, total_elapsed_ms, total_elapsed_ms as f64 / total_frames as f64,
        );
    }
}

/// Closing the window mid-variant still records what was measured.
impl Drop for ThreadPerf {
    fn drop(&mut self) {
        if self.frames > 0 {
            self.write_row("partial ");
        }
    }
}
