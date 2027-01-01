//! Periodic Linux process counters. Scrapes use a cached value. No GPU
//! work, directory traversal or kernel queries on the request path.
use super::{cgroup::Container, counter, family, gauge};
use std::{
    fmt::Write,
    fs,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
pub(super) struct Snapshot {
    pub(super) rss: u64,
    anonymous: Option<u64>,
    file: Option<u64>,
    shared: Option<u64>,
    peak: Option<u64>,
    locked: Option<u64>,
    swap: Option<u64>,
    container: Container,
    pub(super) threads: u64,
    pub(super) fds: u64,
    pub(super) limit: Option<u64>,
    pub(super) cpu: f64,
    faults: Option<(u64, u64)>,
    read: Option<u64>,
    written: Option<u64>,
}

impl Snapshot {
    pub(super) fn parse(status: &str, limits: &str, fds: u64, cpu: f64) -> Option<Self> {
        if !cpu.is_finite() || cpu < 0. {
            return None;
        }
        let field = |name: &str| {
            status
                .lines()
                .find_map(|line| line.strip_prefix(name))
                .map(str::trim)
        };
        let kib = |key| {
            field(key)?
                .strip_suffix("kB")?
                .trim()
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        };
        let rss = kib("VmRSS:")?;
        let threads = field("Threads:")?.parse().ok()?;
        let soft = limits
            .lines()
            .find_map(|s| s.strip_prefix("Max open files"))?
            .split_whitespace()
            .next()?;
        let limit = match soft {
            "unlimited" => None,
            n => Some(n.parse().ok()?),
        };
        Some(Self {
            rss,
            anonymous: kib("RssAnon:"),
            file: kib("RssFile:"),
            shared: kib("RssShmem:"),
            peak: kib("VmHWM:"),
            locked: kib("VmLck:"),
            swap: kib("VmSwap:"),
            container: Container::default(),
            threads,
            fds,
            limit,
            cpu,
            faults: None,
            read: None,
            written: None,
        })
    }

    pub(super) fn with_storage(mut self, stat: &str, io: &str) -> Self {
        // Field 2 (comm) may contain spaces and ')'. Fields 10 and 12
        // are this process's faults. Do not add child process counters.
        self.faults = stat.rsplit_once(')').and_then(|(_, tail)| {
            let mut fields = tail.split_ascii_whitespace();
            Some((fields.nth(7)?.parse().ok()?, fields.nth(1)?.parse().ok()?))
        });
        let bytes = |name| {
            io.lines()
                .find_map(|line| line.strip_prefix(name))?
                .trim()
                .parse()
                .ok()
        };
        self.read = bytes("read_bytes:");
        self.written = bytes("write_bytes:");
        self
    }

    fn read() -> Option<Self> {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        let limits = fs::read_to_string("/proc/self/limits").ok()?;
        // Exclude the descriptor used to enumerate this directory.
        let fds = fs::read_dir("/proc/self/fd")
            .ok()?
            .try_fold(0_u64, |n, e| e.map(|_| n + 1))
            .ok()?
            .saturating_sub(1);
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: t points to one initialized and writable timespec.
        if unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) } != 0 {
            return None;
        }
        let mut snapshot = Self::parse(
            &status,
            &limits,
            fds,
            t.tv_sec as f64 + t.tv_nsec as f64 / 1e9,
        )?;
        snapshot.container = Container::read();
        // Keep the other gauges if procfs restricts the optional IO data.
        let stat = fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let io = fs::read_to_string("/proc/self/io").unwrap_or_default();
        Some(snapshot.with_storage(&stat, &io))
    }
}

#[derive(Default)]
pub(crate) struct Process {
    last: Mutex<Option<(Instant, Snapshot)>>,
    errors: AtomicU64,
}

impl Process {
    pub(super) fn publish(&self, sample: Option<Snapshot>) {
        if let Some(value) = sample {
            *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), value));
        } else {
            self.errors.fetch_add(1, Relaxed);
        }
    }

    pub(crate) async fn collect(&self) -> std::convert::Infallible {
        loop {
            self.publish(
                tokio::task::spawn_blocking(Snapshot::read)
                    .await
                    .ok()
                    .flatten(),
            );
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    }

    pub(super) fn render(&self, t: &mut String) {
        counter(
            t,
            "process_sample_errors_total",
            "Failed Linux process snapshots.",
            &self.errors,
        );
        let snapshot = *self.last.lock().unwrap_or_else(|e| e.into_inner());
        let Some((at, s)) = snapshot else { return };
        gauge(
            t,
            "process_resident_memory_bytes",
            "Linux resident memory including mapped file pages.",
            s.rss,
        );
        for (key, help, value) in [
            (
                "process_anonymous_memory_bytes",
                "Anonymous resident memory.",
                s.anonymous,
            ),
            (
                "process_file_memory_bytes",
                "File-backed resident memory, including mapped checkpoint pages.",
                s.file,
            ),
            (
                "process_shared_memory_bytes",
                "Shared resident memory.",
                s.shared,
            ),
            (
                "process_peak_resident_memory_bytes",
                "Resident high-water mark.",
                s.peak,
            ),
            (
                "process_locked_memory_bytes",
                "Locked virtual memory.",
                s.locked,
            ),
            (
                "process_swap_bytes",
                "Swapped private anonymous memory.",
                s.swap,
            ),
        ] {
            if let Some(n) = value {
                gauge(t, key, help, n)
            }
        }
        for (key, help, value) in [
            (
                "process_minor_faults_total",
                "Process minor page faults without IO.",
                s.faults.map(|x| x.0),
            ),
            (
                "process_major_faults_total",
                "Process major page faults requiring IO.",
                s.faults.map(|x| x.1),
            ),
            (
                "process_read_bytes_total",
                "Bytes this process caused to be read from storage.",
                s.read,
            ),
            (
                "process_write_bytes_total",
                "Bytes this process caused to be written to storage.",
                s.written,
            ),
        ] {
            if let Some(n) = value {
                family(t, key, help, "counter");
                let _ = writeln!(t, "perence_{key} {n}");
            }
        }
        s.container.render(t);
        gauge(t, "process_threads", "Threads in this process.", s.threads);
        gauge(t, "process_open_fds", "Open file descriptors.", s.fds);
        if let Some(value) = s.limit {
            gauge(
                t,
                "process_max_fds",
                "Finite soft limit for open file descriptors.",
                value,
            );
        }
        family(
            t,
            "process_cpu_seconds_total",
            "Process CPU time across all threads.",
            "counter",
        );
        let _ = writeln!(t, "perence_process_cpu_seconds_total {}", s.cpu);
        family(
            t,
            "process_sample_age_seconds",
            "Time since the most recent successful process sample.",
            "gauge",
        );
        let _ = writeln!(
            t,
            "perence_process_sample_age_seconds {}",
            at.elapsed().as_secs_f64()
        );
    }
}
