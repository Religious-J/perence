#[path = "../src/serve/vision_turn.rs"]
mod vision_turn;
use vision_turn::VisionTurn;

#[test]
fn disabled_or_solo_preserves_immediate_prefill() {
    for (enabled, decoding) in [(false, false), (false, true), (true, false)] {
        let state = VisionTurn::after_encode(6, enabled, decoding);
        assert!(!state.encoded());
        assert!(!state.decode_only(7));
    }
}

#[test]
fn reserve_exactly_one_turn_and_never_reencode() {
    for now in [0usize, 35, usize::MAX] {
        let state = VisionTurn::after_encode(now, true, true);
        assert!(state.encoded());
        assert!(!state.decode_only(now));
        // The two scheduler queries within the next tick both see the reservation.
        assert!(state.decode_only(now.wrapping_add(1)));
        assert!(state.decode_only(now.wrapping_add(1)));
        for i in 2..64 {
            assert!(state.encoded());
            assert!(!state.decode_only(now.wrapping_add(i)));
        }
    }
}

#[test]
fn next_slot_owner_never_inherits_encoded_images() {
    let mut sessions = vec![VisionTurn::after_encode(20, true, true)];
    assert!(sessions.pop().unwrap().decode_only(21));
    sessions.push(VisionTurn::default());
    assert!(!sessions[0].encoded());
    assert!(!sessions[0].decode_only(21));
}
