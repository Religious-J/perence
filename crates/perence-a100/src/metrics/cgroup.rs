//! Optional Linux cgroup observations on the existing process sampling task.
//! Only resolve the current process's controllers under standard mount points.
//! Paths and identifiers never leave the process. Do not guess a host fallback.
use super::{family, gauge};
use std::{
    fmt::Write,
    fs,
    path::{Component, Path, PathBuf},
};

#[derive(Clone, Copy, Default)]
pub(super) struct Container {
    usage: Option<u64>,
    limit: Option<u64>,
    cache: Option<u64>,
    anonymous: Option<u64>,
    hits: Option<u64>,
    kills: Option<u64>,
    quota: Option<f64>,
    periods: Option<u64>,
    throttled: Option<u64>,
    seconds: Option<f64>,
}

fn absolute(value: &str) -> Option<&Path> {
    let p = Path::new(value);
    (p.is_absolute() && !value.contains('\\') && !p.components().any(|v| v == Component::ParentDir))
        .then_some(p)
}

fn controller(groups: &str, mounts: &str, name: &str) -> Option<(PathBuf, bool)> {
    let find = |v2: bool| {
        groups.lines().find_map(|line| {
            let mut fields = line.splitn(3, ':');
            let id = fields.next()?;
            let list = fields.next()?;
            let matches = if v2 {
                id == "0" && list.is_empty()
            } else {
                list.split(',').any(|s| s == name)
            };
            matches.then_some((fields.next()?, v2))
        })
    };
    let (group, unified) = find(false).or_else(|| find(true))?;
    let member = absolute(group)?;
    mounts.lines().find_map(|line| {
        let (info, fs) = line.split_once(" - ")?;
        let mut details = fs.split_whitespace();
        let kind = details.next()?;
        let options = details.nth(1)?;
        let mut fields = info.split_whitespace();
        let root = absolute(fields.nth(3)?)?;
        let mount = fields.next()?;
        let usable = if unified {
            kind == "cgroup2" && matches!(mount, "/sys/fs/cgroup" | "/sys/fs/cgroup/unified")
        } else {
            kind == "cgroup"
                && options.split(',').any(|o| o == name)
                && match name {
                    "memory" => mount == "/sys/fs/cgroup/memory",
                    "cpu" => matches!(
                        mount,
                        "/sys/fs/cgroup/cpu"
                            | "/sys/fs/cgroup/cpu,cpuacct"
                            | "/sys/fs/cgroup/cpuacct,cpu"
                    ),
                    _ => false,
                }
        };
        if !usable {
            return None;
        }
        Some((
            Path::new(mount).join(member.strip_prefix(root).ok()?),
            unified,
        ))
    })
}

fn number(s: Option<&str>) -> Option<u64> {
    s?.trim().parse().ok()
}

fn field(text: &str, name: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let mut fields = l.split_whitespace();
        if fields.next()? != name {
            return None;
        }
        number(fields.next())
    })
}

impl Container {
    pub(super) fn read() -> Self {
        match (
            fs::read_to_string("/proc/self/cgroup"),
            fs::read_to_string("/proc/self/mountinfo"),
        ) {
            (Ok(groups), Ok(mounts)) => {
                Self::sample(&groups, &mounts, |path| fs::read_to_string(path).ok())
            }
            _ => Self::default(),
        }
    }

    pub(super) fn sample(
        groups: &str,
        mounts: &str,
        read: impl Fn(&Path) -> Option<String>,
    ) -> Self {
        let mut c = Self::default();
        if let Some((base, v2)) = controller(groups, mounts, "memory") {
            let file = |name: &str| read(&base.join(name));
            let value = |name: &str| number(file(name).as_deref());
            let stat = file("memory.stat").unwrap_or_default();
            c.usage = value(if v2 {
                "memory.current"
            } else {
                "memory.usage_in_bytes"
            });
            // Unlimited v1 limits are commonly LONG_MAX rounded down to a page.
            c.limit = value(if v2 {
                "memory.max"
            } else {
                "memory.limit_in_bytes"
            })
            .filter(|&v| v > 0 && (v2 || v < (i64::MAX as u64) - (1 << 20)));
            if v2 {
                c.cache = field(&stat, "file");
                c.anonymous = field(&stat, "anon");
                let events = file("memory.events").unwrap_or_default();
                c.hits = field(&events, "max");
                c.kills = field(&events, "oom_kill");
            } else {
                c.cache = field(&stat, "total_cache");
                c.anonymous = field(&stat, "total_rss");
                c.hits = value("memory.failcnt");
                // Some v1 kernels expose only the OOM policy and current
                // pressure. Neither is a kill count, so leave it absent.
                c.kills = file("memory.oom_control").and_then(|s| field(&s, "oom_kill"));
            }
        }
        if let Some((base, v2)) = controller(groups, mounts, "cpu") {
            let file = |name: &str| read(&base.join(name));
            let stat = file("cpu.stat").unwrap_or_default();
            c.periods = field(&stat, "nr_periods");
            c.throttled = field(&stat, "nr_throttled");
            c.seconds = if v2 {
                field(&stat, "throttled_usec").map(|v| v as f64 / 1e6)
            } else {
                field(&stat, "throttled_time").map(|v| v as f64 / 1e9)
            };
            let (q, p) = if v2 {
                let max = file("cpu.max").unwrap_or_default();
                let mut fields = max.split_whitespace();
                (number(fields.next()), number(fields.next()))
            } else {
                (
                    number(file("cpu.cfs_quota_us").as_deref()),
                    number(file("cpu.cfs_period_us").as_deref()),
                )
            };
            c.quota = q
                .zip(p)
                .filter(|&(q, p)| q > 0 && p > 0)
                .map(|(q, p)| q as f64 / p as f64);
        }
        c
    }

    pub(super) fn render(&self, t: &mut String) {
        for (k, help, n) in [
            (
                "cgroup_memory_usage_bytes",
                "Memory charged to this cgroup including file cache.",
                self.usage,
            ),
            (
                "cgroup_memory_anonymous_bytes",
                "Cgroup anonymous memory (v1 total_rss or v2 anon).",
                self.anonymous,
            ),
            (
                "cgroup_memory_cache_bytes",
                "Cgroup file cache including shared memory.",
                self.cache,
            ),
            (
                "cgroup_memory_limit_bytes",
                "Finite hard memory limit at this cgroup level.",
                self.limit,
            ),
        ] {
            if let Some(n) = n {
                gauge(t, k, help, n)
            }
        }
        for (k, help, n) in [
            (
                "cgroup_memory_limit_hits_total",
                "Cgroup hard limit events (v1 failcnt or v2 max), not necessarily OOMs.",
                self.hits,
            ),
            (
                "cgroup_oom_kills_total",
                "Cgroup OOM kills from v1 memory.oom_control or v2 memory.events.",
                self.kills,
            ),
            (
                "cgroup_cpu_periods_total",
                "CPU bandwidth periods in this cgroup.",
                self.periods,
            ),
            (
                "cgroup_cpu_throttled_periods_total",
                "CPU bandwidth periods throttled in this cgroup.",
                self.throttled,
            ),
        ] {
            if let Some(n) = n {
                family(t, k, help, "counter");
                let _ = writeln!(t, "perence_{k} {n}");
            }
        }
        if let Some(q) = self.quota {
            family(
                t,
                "cgroup_cpu_quota_cores",
                "Finite CPU bandwidth quota in cores at this cgroup level.",
                "gauge",
            );
            let _ = writeln!(t, "perence_cgroup_cpu_quota_cores {q}");
        }
        if let Some(s) = self.seconds {
            family(
                t,
                "cgroup_cpu_throttled_seconds_total",
                "Aggregate CPU time throttled in this cgroup.",
                "counter",
            );
            let _ = writeln!(t, "perence_cgroup_cpu_throttled_seconds_total {s}");
        }
    }
}
