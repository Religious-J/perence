use anyhow::{Context, Result, ensure};
use qwen4_core::VOCAB_SIZE;
use qwen4_server::json_grammar::{
    GrammarVocab, JsonGrammarState, PendingGrammarMasks, submit_verify_grammar_masks_async,
};
use qwen4_server::qwen4_sampler::SamplingParams;
use std::ops::Range;
use std::sync::Arc;
use zeroize::Zeroize;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Filter {
    pub scale: f32,
    pub offset: i32,
    pub repetition: f32,
    pub history: i32,
}

/// A binary history can implement pure repetition penalties. Counts, biases
/// and unbounded sampling retain the full CPU distribution.
pub fn ranked_repetition(p: &SamplingParams) -> Option<f32> {
    let rep = p.repetition_penalty;
    ((2..=32).contains(&p.top_k)
        && p.temperature > 1e-6
        && p.temperature.is_finite()
        && (1.0 / 1024.0..=1024.0).contains(&rep)
        && (rep - 1.).abs() > 1e-6
        && p.presence_penalty == 0.
        && p.frequency_penalty == 0.
        && p.logit_bias.is_empty())
    .then_some(rep)
}

#[derive(Default)]
pub struct Rules {
    filters: Vec<Filter>,
    words: Vec<u32>,
    pending: Vec<(Range<usize>, PendingGrammarMasks)>,
}

impl Rules {
    pub fn filters(&self) -> &[Filter] {
        &self.filters
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn unmasked(&mut self, scale: f32, count: usize) {
        self.filters.resize(
            self.filters.len() + count,
            Filter {
                scale,
                offset: -1,
                repetition: 1.,
                history: -1,
            },
        );
    }

    /// Each row sees just the already emitted tokens and its *earlier*
    /// proposals. Never include a prompt, another slot or future proposals.
    pub fn repetition(&mut self, penalty: f32, history: &[i32], drafts: &[i32]) {
        const WIDTH: usize = VOCAB_SIZE / 32;
        fn mark(mask: &mut [u32], token: i32) {
            let id = token as usize;
            if id < VOCAB_SIZE {
                mask[id / 32] |= 1u32 << (id % 32);
            }
        }
        let n = drafts.len() + 1;
        let first = self.filters.len() - n;
        let start = self.words.len();
        self.words.resize(start + n * WIDTH, 0);
        for &id in history {
            mark(&mut self.words[start..start + WIDTH], id);
        }
        for (i, f) in self.filters[first..].iter_mut().enumerate() {
            let at = start + i * WIDTH;
            if i > 0 {
                self.words.copy_within(at - WIDTH..at, at);
                mark(&mut self.words[at..at + WIDTH], drafts[i - 1]);
            }
            f.repetition = penalty;
            f.history = at as i32;
        }
    }

    pub fn schedule(
        &mut self,
        scale: f32,
        state: &JsonGrammarState,
        drafts: &[i32],
        vocab: &Arc<GrammarVocab>,
        eos: [i32; 2],
    ) {
        let first = self.filters.len();
        let count = drafts.len() + 1;
        let job = submit_verify_grammar_masks_async(
            vocab.clone(),
            vec![Some(state.clone())],
            drafts.to_vec(),
            count,
            eos,
        );
        self.unmasked(scale, count);
        self.pending.push((first..first + count, job));
    }

    pub fn pending_rows(&self) -> usize {
        self.pending.iter().map(|(rows, _)| rows.len()).sum()
    }

    pub fn resolve(&mut self, width: usize) -> Result<()> {
        for (rows, job) in self.pending.drain(..) {
            let masks = job.wait().context("schema worker unavailable")?;
            ensure!(masks.len() == rows.len(), "invalid number of schema masks");
            for (row, mask) in rows.zip(masks) {
                ensure!(mask.len() == width, "invalid schema mask width");
                self.filters[row].offset = self.words.len().try_into()?;
                self.words.extend_from_slice(&mask);
            }
        }
        Ok(())
    }

    pub fn clear(&mut self) {
        self.filters.clear();
        self.words.zeroize();
        self.pending.clear();
    }
}
