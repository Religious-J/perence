/// Opt-in scheduling policy. Explicit CLI settings always take precedence.
#[derive(Clone, Copy)]
pub(super) struct Latency(pub(super) bool);

impl Latency {
    pub(super) fn chunk(
        self,
        fixed: Option<usize>,
        load: usize,
        only_visual_prompt: bool,
        serving_text: bool,
    ) -> Option<usize> {
        if self.0 && fixed.is_none() && (2..=8).contains(&load) && only_visual_prompt {
            // Never combine a large image prefill with an unrelated text prompt.
            Some(if serving_text { 1024 } else { 3072 })
        } else {
            fixed
        }
    }

    pub(super) fn cap(
        self,
        fixed: Option<usize>,
        sampling_image: bool,
        decoders: usize,
    ) -> Option<usize> {
        if self.0 && fixed.is_none() && sampling_image && (1..=8).contains(&decoders) {
            Some(3)
        } else {
            fixed
        }
    }
}
