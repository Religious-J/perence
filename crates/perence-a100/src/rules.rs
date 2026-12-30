use anyhow::{Context, Result, ensure};
use qwen4_core::VOCAB_SIZE;
use qwen4_server::json_grammar::{
    GrammarVocab, JsonGrammarState, PendingGrammarMasks, submit_verify_grammar_masks_async,
};
use std::ops::Range;
use std::sync::Arc;
use zeroize::Zeroize;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Filter {
    pub scale: f32,
    pub offset: i32,
    pub seen: i32,
    pub repetition: f32,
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
                seen: -1,
                repetition: 1.0,
            },
        );
    }

    /// Attach the generated history to the last session's verification rows.
    /// Row j is only reached after accepting drafts[..j]. Repeated IDs count once.
    pub fn repetition(&mut self, penalty: f32, history: &[i32], drafts: &[i32]) {
        if history.is_empty() && drafts.is_empty() {
            return;
        }
        const WIDTH: usize = VOCAB_SIZE / 32;
        let first = self.filters.len() - (drafts.len() + 1);
        let mut offset = self.words.len();
        self.words.resize(offset + WIDTH, 0);
        for &token in history {
            let id = token as usize;
            if id < VOCAB_SIZE {
                self.words[offset + id / 32] |= 1 << (id % 32);
            }
        }
        for (j, row) in self.filters[first..].iter_mut().enumerate() {
            if j > 0 {
                let id = drafts[j - 1] as usize;
                let bit = 1u32 << (id % 32);
                if id < VOCAB_SIZE && self.words[offset + id / 32] & bit == 0 {
                    let prev = offset;
                    offset = self.words.len();
                    self.words.extend_from_within(prev..prev + WIDTH);
                    self.words[offset + id / 32] |= bit;
                }
            }
            row.seen = offset as i32;
            row.repetition = penalty;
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
