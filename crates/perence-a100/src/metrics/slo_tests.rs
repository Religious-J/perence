use super::{Metrics, Operation, Outcome, Request, slo::Limits};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn ms(t: u64) -> Duration {
    Duration::from_millis(t)
}
fn scrape(m: &Metrics) -> String {
    m.render(true, 64, 256, 0, 64, ms(60_000))
}
fn check(m: &Metrics, expected: &[&str]) {
    let text = scrape(m);
    for &line in expected {
        assert_eq!(text.lines().filter(|l| *l == line).count(), 1, "{line}");
    }
}
fn enabled() -> Arc<Metrics> {
    let m = Arc::new(Metrics::default());
    m.slo
        .limits
        .set(Limits {
            ttft: ms(100),
            tpot: ms(40),
            gap: ms(70),
            duration: ms(200),
        })
        .unwrap();
    m
}
fn stream(m: &Arc<Metrics>, op: Operation, times: &[u64]) -> Request {
    let mut r = m.begin(op, 64).unwrap();
    r.start = Instant::now() - ms(1000);
    for &t in times {
        r.token(r.start + ms(t));
    }
    r
}

#[test]
fn only_successful_model_requests_count_once_and_all_limits_are_joint() {
    let m = enabled();
    let r = stream(&m, Operation::Chat, &[100, 170, 180]);
    m.slo.observe(&r, ms(200), 3);
    r.finish(Outcome::Success);
    let r = stream(&m, Operation::Realtime, &[101, 190, 200]);
    m.slo.observe(&r, ms(201), 3);
    r.finish(Outcome::Success);
    drop(stream(&m, Operation::Chat, &[5]));
    stream(&m, Operation::Realtime, &[5]).finish(Outcome::Error);
    stream(&m, Operation::Prewarm, &[]).finish(Outcome::Success);
    stream(&m, Operation::Delete, &[]).finish(Outcome::Success);
    check(
        &m,
        &[
            "perence_slo_enabled 1",
            "perence_slo_threshold_seconds{objective=\"ttft\"} 0.1",
            "perence_slo_threshold_seconds{objective=\"tpot\"} 0.04",
            "perence_slo_threshold_seconds{objective=\"gap\"} 0.07",
            "perence_slo_threshold_seconds{objective=\"duration\"} 0.2",
            "perence_slo_requests_total{result=\"met\"} 1",
            "perence_slo_requests_total{result=\"missed\"} 1",
            "perence_slo_requests_total{result=\"empty\"} 0",
            "perence_slo_output_tokens_total 3",
            "perence_slo_misses_total{objective=\"ttft\"} 1",
            "perence_slo_misses_total{objective=\"duration\"} 1",
            "perence_slo_misses_total{objective=\"gap\"} 1",
            "perence_slo_misses_total{objective=\"tpot\"} 1",
        ],
    );
}

#[test]
fn tpot_compares_the_exact_mean_and_gaps_can_miss_independently() {
    let m = enabled();
    let mut r = stream(&m, Operation::Chat, &[1, 41]);
    r.token(r.start + ms(81) + Duration::from_nanos(1));
    m.slo.observe(&r, ms(82), 3);
    let r = stream(&m, Operation::Chat, &[1, 72, 80]);
    m.slo.observe(&r, ms(100), 3);
    check(
        &m,
        &[
            "perence_slo_requests_total{result=\"met\"} 0",
            "perence_slo_requests_total{result=\"missed\"} 2",
            "perence_slo_misses_total{objective=\"ttft\"} 0",
            "perence_slo_misses_total{objective=\"duration\"} 0",
            "perence_slo_misses_total{objective=\"tpot\"} 1",
            "perence_slo_misses_total{objective=\"gap\"} 1",
            "perence_slo_output_tokens_total 0",
        ],
    );
}

#[test]
fn disabled_limits_are_ignored_and_single_token_has_no_gap() {
    for limits in [None, Some(Limits::default())] {
        let m = Arc::new(Metrics::default());
        if let Some(config) = limits {
            m.slo.limits.set(config).unwrap();
        }
        stream(&m, Operation::Chat, &[5]).generated(3, 0, 1, None);
        check(
            &m,
            &[
                "perence_slo_enabled 0",
                "perence_slo_requests_total{result=\"met\"} 0",
                "perence_slo_requests_total{result=\"missed\"} 0",
                "perence_slo_requests_total{result=\"empty\"} 0",
            ],
        );
    }
    let m = Arc::new(Metrics::default());
    m.slo
        .limits
        .set(Limits {
            gap: ms(1),
            tpot: ms(1),
            ..Limits::default()
        })
        .unwrap();
    stream(&m, Operation::Realtime, &[500]).generated(3, 0, 1, None);
    stream(&m, Operation::Chat, &[]).generated(3, 0, 0, None);
    stream(&m, Operation::Chat, &[5, 6, 7]).generated(3, 0, 3, None);
    stream(&m, Operation::Chat, &[5, 8]).generated(3, 0, 2, None);
    check(
        &m,
        &[
            "perence_slo_enabled 1",
            "perence_slo_requests_total{result=\"met\"} 2",
            "perence_slo_requests_total{result=\"missed\"} 1",
            "perence_slo_requests_total{result=\"empty\"} 1",
            "perence_slo_output_tokens_total 4",
            "perence_slo_misses_total{objective=\"gap\"} 1",
            "perence_slo_misses_total{objective=\"tpot\"} 1",
            "perence_slo_misses_total{objective=\"duration\"} 0",
        ],
    );
}
