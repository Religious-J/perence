use super::{Metrics, process::Snapshot};
use std::{sync::Arc, time::Duration};

#[test]
fn proc_status_uses_rss_in_bytes_and_the_soft_fd_limit() {
    let status = "Name:\tprivate-name\nVmSize:\t 433613936 kB\nVmRSS:\t43376 kB\nThreads:\t9\n";
    let limits = "Max locked memory 4096 4096 bytes\nMax open files      1024   1048576 files\n";
    let sample = Snapshot::parse(status, limits, 73, 2.5).unwrap();
    assert_eq!(sample.rss, 43376 * 1024);
    assert_eq!(sample.limit, Some(1024));
    assert_eq!(sample.threads, 9);
    assert_eq!(sample.fds, 73);
    assert_eq!(sample.cpu, 2.5);
    let unbounded = Snapshot::parse(status, &limits.replace("1024", "unlimited"), 73, 2.5).unwrap();
    assert_eq!(unbounded.limit, None);
    for invalid in [
        status.replace("kB", "MB"),
        status.replace("43376", "18446744073709551615"),
        status.replace("Threads:", "Other:"),
        String::new(),
    ] {
        assert!(Snapshot::parse(&invalid, limits, 73, 2.5).is_none());
    }
    assert!(Snapshot::parse(status, "", 73, 2.5).is_none());
    assert!(Snapshot::parse(status, limits, 73, f64::NAN).is_none());
}

#[tokio::test]
async fn live_process_sampling_is_cached_and_failure_keeps_the_last_snapshot() {
    let tracker = Arc::new(Metrics::default());
    let sink = tracker.clone();
    let task = tokio::spawn(async move { sink.process.collect().await });
    let mut text = String::new();
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            text = tracker.render(true, 2, 4, 0, 6, Duration::from_secs(60));
            if text.contains("perence_process_open_fds ") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    task.abort();
    let _ = task.await;
    let before = text;
    tracker.process.publish(None);
    let after = tracker.render(true, 2, 4, 0, 6, Duration::from_secs(60));
    let sample = |s: &str, k: &str| {
        s.lines()
            .find_map(|line| line.strip_prefix(k))
            .unwrap()
            .trim()
            .parse::<f64>()
            .unwrap()
    };
    for name in [
        "resident_memory_bytes",
        "threads",
        "open_fds",
        "cpu_seconds_total",
    ] {
        let prefix = format!("perence_process_{name} ");
        assert!(sample(&before, &prefix) > 0.);
        assert_eq!(sample(&after, &prefix), sample(&before, &prefix));
    }
    assert_eq!(sample(&after, "perence_process_sample_errors_total "), 1.);
    assert!(
        sample(&after, "perence_process_sample_age_seconds ")
            >= sample(&before, "perence_process_sample_age_seconds ")
    );
    assert!(!after.contains("/proc/"));
}

#[test]
fn process_io_excludes_child_faults_and_distinguishes_cached_from_disk_bytes() {
    let p = Metrics::default();
    let sample = Snapshot::parse(
        "VmRSS: 1 kB\nThreads: 3\n",
        "Max open files 200 400 files",
        18,
        3.,
    )
    .unwrap();
    let stat = "31 (engine (snapshot) test) S 4 3 2 0 -1 513 711 81 17 90 118 115";
    let io =
        "rchar: 9091\nwchar: 87\nread_bytes: 8192\ncancelled_write_bytes: 4096\nwrite_bytes: 256\n";
    p.process.publish(Some(sample.with_storage(stat, io)));
    let show = || p.render(true, 2, 2, 0, 4, Duration::from_secs(60));
    let first = show();
    for (k, v) in [
        ("minor_faults", 711),
        ("major_faults", 17),
        ("read_bytes", 8192),
        ("write_bytes", 256),
    ] {
        assert!(first.contains(&format!("perence_process_{k}_total {v}\n")));
        assert!(first.contains(&format!("# TYPE perence_process_{k}_total counter\n")));
    }
    assert!(!first.contains("snapshot)"));
    p.process.publish(Some(
        sample.with_storage("bad", "rchar: 1\nread_bytes: no\n"),
    ));
    let missing = show();
    assert!(missing.contains("perence_process_resident_memory_bytes 1024\n"));
    assert!(
        !missing.contains("process_read_bytes_total")
            && !missing.contains("process_write_bytes_total")
    );
    assert!(
        !missing.contains("process_major_faults_total")
            && !missing.contains("process_minor_faults_total")
    );
    p.process.publish(Some(sample.with_storage(stat, "")));
    assert!(show().contains("perence_process_major_faults_total 17\n"));
}

#[test]
fn file_backed_ple_and_anonymous_rss_are_separate_when_reported() {
    let m = Metrics::default();
    let status = "VmRSS:\t180 kB\nRssAnon: 27 kB\nRssFile: 143 kB\nRssShmem: 10 kB\nVmHWM: 777 kB\nVmSwap: 1 kB\nVmLck: 0 kB\nThreads: 3\n";
    let limits = "Max open files 4000 5000 files";
    m.process.publish(Snapshot::parse(status, limits, 71, 2.3));
    let render = || m.render(true, 2, 4, 0, 6, Duration::from_secs(60));
    let first = render();
    for (key, v) in [
        ("resident_memory", 180),
        ("anonymous_memory", 27),
        ("file_memory", 143),
        ("shared_memory", 10),
        ("peak_resident_memory", 777),
        ("swap", 1),
        ("locked_memory", 0),
    ] {
        assert!(
            first.contains(&format!("perence_process_{key}_bytes {}\n", v * 1024)),
            "{key}"
        );
    }
    let bad = status
        .replace("143 kB", "143 MB")
        .replace("777 kB", "18446744073709551615 kB");
    m.process.publish(Snapshot::parse(&bad, limits, 71, 2.3));
    let after = render();
    assert!(!after.contains("perence_process_file_memory_bytes"));
    assert!(!after.contains("perence_process_peak_resident_memory_bytes"));
    assert!(after.contains("perence_process_anonymous_memory_bytes 27648\n"));
}
