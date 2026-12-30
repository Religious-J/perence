#[path = "../src/serve/latency.rs"]
mod latency;
use latency::Latency;

#[test]
fn fixed_overrides_are_absolute() {
    for cap in 0..=7 {
        assert_eq!(Latency(true).cap(Some(cap), true, 1), Some(cap));
    }
    for rows in [64, 128, 4096] {
        assert_eq!(Latency(true).chunk(Some(rows), 2, true, false), Some(rows));
    }
}

#[test]
fn change_only_for_live_visual_prefill_and_bounded_load() {
    for enabled in [true, false] {
        for load in 0..=65 {
            for pending in [false, true] {
                for text in [false, true] {
                    let expected = if enabled && pending && (2..=8).contains(&load) {
                        Some(if text { 1024 } else { 3072 })
                    } else {
                        None
                    };
                    assert_eq!(Latency(enabled).chunk(None, load, pending, text), expected);
                }
            }
        }
    }
}

#[test]
fn only_auto_stochastic_image_changes() {
    for n in 1..=64 {
        for enabled in [true, false] {
            assert_eq!(Latency(enabled).cap(None, false, n), None);
            assert_eq!(
                Latency(enabled).cap(None, true, n),
                if enabled && n <= 8 { Some(3) } else { None }
            );
        }
    }
}
