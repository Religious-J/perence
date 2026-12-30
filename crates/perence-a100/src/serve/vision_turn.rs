/// Per-session state. A cancelled session drops its reservation with the
/// image buffer, even if its slot is immediately reused.
#[derive(Clone, Copy, Default)]
pub(super) struct VisionTurn(Option<usize>);

impl VisionTurn {
    pub(super) fn after_encode(clock: usize, enabled: bool, decoding: bool) -> Self {
        Self((enabled && decoding).then(|| clock.wrapping_add(1)))
    }

    pub(super) fn encoded(self) -> bool {
        self.0.is_some()
    }

    pub(super) fn decode_only(self, clock: usize) -> bool {
        self.0 == Some(clock)
    }
}
