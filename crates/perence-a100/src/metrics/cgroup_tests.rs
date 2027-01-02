use super::cgroup::Container;
use std::path::Path;

const V1: &str = "315 300 0:5 /pool/task /sys/fs/cgroup/cpu,cpuacct ro - cgroup cgroup rw,cpu,cpuacct\n316 300 0:6 /pool/task /sys/fs/cgroup/memory ro - cgroup cgroup rw,memory\n";
const V2: &str = "25 1 0:24 / /sys/fs/cgroup ro shared:11 - cgroup2 cgroup rw\n";

fn sample(groups: &str, mounts: &str, files: &[(&str, &str)]) -> String {
    let c = Container::sample(groups, mounts, |path: &Path| {
        assert!(path.starts_with("/sys/fs/cgroup"));
        assert!(
            path.components()
                .all(|x| !matches!(x, std::path::Component::ParentDir))
        );
        let name = path.strip_prefix("/sys/fs/cgroup").unwrap();
        files
            .iter()
            .find(|(f, _)| Path::new(f) == name)
            .map(|(_, v)| v.to_string())
    });
    let mut text = String::new();
    c.render(&mut text);
    assert!(!text.contains("pool"));
    assert!(!text.contains("task"));
    assert!(!text.contains("secret"));
    text
}

fn expect(text: &str, items: &[&str]) {
    for k in items {
        assert!(
            text.contains(&format!("perence_cgroup_{k}\n")),
            "missing {k} in {text}"
        );
    }
}

#[test]
fn v1_rooted_controller_mounts_keep_file_cache_distinct_from_rss() {
    let groups = "9:cpu,cpuacct:/pool/task\n7:memory:/pool/task\n";
    let body = sample(
        groups,
        V1,
        &[
            ("memory/memory.usage_in_bytes", "900\n"),
            ("memory/memory.limit_in_bytes", "1024"),
            (
                "memory/memory.stat",
                "total_cache 800\nrss 12\ncache 120\ntotal_rss 85\ntotal_inactive_file 88\n",
            ),
            ("memory/memory.failcnt", "33"),
            (
                "cpu,cpuacct/cpu.stat",
                "nr_periods 25\nnr_throttled 7\nthrottled_time 2500000000\n",
            ),
            ("cpu,cpuacct/cpu.cfs_quota_us", "150000"),
            ("cpu,cpuacct/cpu.cfs_period_us", "100000"),
        ],
    );
    expect(
        &body,
        &[
            "memory_usage_bytes 900",
            "memory_limit_bytes 1024",
            "memory_cache_bytes 800",
            "memory_anonymous_bytes 85",
            "memory_limit_hits_total 33",
            "cpu_periods_total 25",
            "cpu_throttled_periods_total 7",
            "cpu_throttled_seconds_total 2.5",
            "cpu_quota_cores 1.5",
        ],
    );
    assert!(!body.contains("oom_kills"));
    let unlimited = sample(
        groups,
        V1,
        &[
            ("memory/memory.usage_in_bytes", "120"),
            ("memory/memory.limit_in_bytes", "9223372036854771712"),
            ("cpu,cpuacct/cpu.cfs_quota_us", "-1"),
            ("cpu,cpuacct/cpu.cfs_period_us", "100000"),
        ],
    );
    expect(&unlimited, &["memory_usage_bytes 120"]);
    assert!(!unlimited.contains("memory_limit_bytes"));
    assert!(!unlimited.contains("cpu_quota_cores"));
}

#[test]
fn unified_nested_cgroup_and_partial_samples() {
    let files = [
        ("task/secret/memory.current", "356"),
        ("task/secret/memory.max", "max\n"),
        ("task/secret/memory.stat", "file 220\nanon 123\n"),
        (
            "task/secret/memory.events",
            "low 0\nhigh 10\nmax 3\noom_kill 2\n",
        ),
        ("task/secret/cpu.max", "200000 100000"),
        (
            "task/secret/cpu.stat",
            "usage_usec 108\nnr_periods 8\nnr_throttled 2\nthrottled_usec 250000",
        ),
    ];
    let s = sample("0::/task/secret\n", V2, &files);
    expect(
        &s,
        &[
            "memory_usage_bytes 356",
            "memory_anonymous_bytes 123",
            "memory_cache_bytes 220",
            "memory_limit_hits_total 3",
            "oom_kills_total 2",
            "cpu_quota_cores 2",
            "cpu_throttled_seconds_total 0.25",
        ],
    );
    assert!(!s.contains("memory_limit_bytes"));
    let partial = sample(
        "0::/",
        V2,
        &[
            ("memory.current", "354"),
            ("memory.max", "450"),
            ("memory.stat", "anon 1\nfile invalid"),
            ("cpu.max", "max 100000\n"),
        ],
    );
    expect(
        &partial,
        &[
            "memory_usage_bytes 354",
            "memory_limit_bytes 450",
            "memory_anonymous_bytes 1",
        ],
    );
    assert!(!partial.contains("memory_cache_bytes"));
    assert!(!partial.contains("cpu_quota"));
    assert!(!partial.contains("oom_kills"));
}

#[test]
fn unrelated_or_ambiguous_mounts_do_not_fall_back_to_host_values() {
    for (groups, mounts) in [
        ("0::/../../secret", V2),
        ("0::/some\\040dir", V2),
        ("0::relative", V2),
        ("7:memory:/pool/task2", V1),
        ("7:memory:/", V1),
        ("bad", V2),
        ("0::/", "31 4 0:4 / /sys/fs/cgroup ro - tmpfs tmpfs rw"),
        ("0::/", "31 4 0:4 / /outside ro - cgroup2 cgroup rw"),
    ] {
        let c = Container::sample(groups, mounts, |_| panic!("unsafe cgroup resolution"));
        let mut text = String::new();
        c.render(&mut text);
        assert!(text.is_empty());
    }
    assert!(sample("0::/", V2, &[]).is_empty());
}

#[test]
fn v1_oom_kills_are_optional_and_distinct_from_pressure_and_policy() {
    let groups = "7:memory:/pool/task\n";
    for count in [0, 9] {
        let input = format!("oom_kill_disable 1\nunder_oom 1\noom_kill {count}\n");
        let body = sample(
            groups,
            V1,
            &[
                ("memory/memory.failcnt", "738"),
                ("memory/memory.oom_control", &input),
            ],
        );
        expect(
            &body,
            &[
                "memory_limit_hits_total 738",
                &format!("oom_kills_total {count}"),
            ],
        );
    }
    for input in [
        "oom_kill_disable 0\nunder_oom 0\n",
        "oom_kill -1\n",
        "oom_kill unknown\n",
        "oom_kill\n",
    ] {
        let body = sample(groups, V1, &[("memory/memory.oom_control", input)]);
        assert!(!body.contains("oom_kills"));
    }
}
