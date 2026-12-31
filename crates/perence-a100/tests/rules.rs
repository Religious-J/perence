use perence_a100::rules::Rules;
use qwen4_server::json_grammar::{GrammarVocab, JsonGrammarState, SchemaNode};
use serde_json::json;
use std::sync::Arc;

#[test]
fn repeated_vocabulary_bitmap_has_only_the_generated_prefix_and_prior_drafts() {
    use perence_a100::rules::ranked_repetition;
    use qwen4_core::VOCAB_SIZE;
    use qwen4_server::qwen4_sampler::SamplingParams;

    let mut params = SamplingParams::default();
    assert_eq!(ranked_repetition(&params), None);
    params.repetition_penalty = 1.04;
    assert_eq!(ranked_repetition(&params), Some(1.04));
    for value in [0., -1., f32::NAN, f32::INFINITY, 1., 1.0000001] {
        assert_eq!(
            ranked_repetition(&SamplingParams {
                repetition_penalty: value,
                ..params.clone()
            }),
            None
        );
    }
    for k in [0, 33, 512] {
        assert_eq!(
            ranked_repetition(&SamplingParams {
                top_k: k,
                ..params.clone()
            }),
            None
        );
    }
    for incompatible in [
        SamplingParams {
            presence_penalty: 1.0,
            ..params.clone()
        },
        SamplingParams {
            frequency_penalty: -1.,
            ..params.clone()
        },
        SamplingParams {
            logit_bias: vec![(8, 1.)],
            ..params.clone()
        },
    ] {
        assert_eq!(ranked_repetition(&incompatible), None);
    }
    assert_eq!(std::mem::size_of::<perence_a100::rules::Filter>(), 16);
    let mut r = Rules::default();
    let width = VOCAB_SIZE / 32;
    r.unmasked(1., 1);
    let last = VOCAB_SIZE as i32 - 1;
    let generated = [0, 32, 32, 109, last, -1, last + 1];
    let drafts = [31, 7, 31, 109, 511, 999, last - 1];
    r.unmasked(1. / 0.45, 8);
    r.repetition(1.04, &generated, &drafts);
    r.unmasked(1., 1);
    r.repetition(0.67, &[5], &[]);
    r.unmasked(1., 1);
    assert_eq!(r.filters()[0].history, -1);
    assert_eq!(r.filters()[10].history, -1);
    assert_eq!(r.filters()[9].repetition, 0.67);
    assert_eq!(r.words().len(), 9 * width);
    for (i, rule) in r.filters()[1..9].iter().enumerate() {
        assert_eq!(rule.repetition, 1.04);
        assert_eq!(rule.offset, -1);
        let begin = rule.history as usize;
        let data = &r.words()[begin..begin + width];
        for id in 0..VOCAB_SIZE {
            let bit = data[id / 32] & (1u32 << (id % 32));
            assert_eq!(
                bit != 0,
                generated.contains(&(id as i32)) || drafts[..i].contains(&(id as i32))
            );
        }
    }
    r.resolve(width).unwrap();
    assert_eq!(r.words()[r.filters()[9].history as usize], 32);
    r.clear();
    assert!(r.words().is_empty() && r.filters().is_empty());
}

#[test]
fn deferred_masks_match_live_state_across_slots_and_prune_invalid_suffixes() {
    let words = [
        "{",
        "\"amount\"",
        ":",
        "12",
        "}",
        "[",
        "true",
        "$",
        "\"name\"",
        "\"Ada\"",
    ];
    let vocab = Arc::new(GrammarVocab::build(
        words.iter().map(|s| s.to_string()).collect(),
        vec![7],
    ));
    let shape = |s: &str, t: &str| {
        JsonGrammarState::new(
            SchemaNode::from_json_schema(&json!({
                "type":"object","properties":{(s):{"type":t}},"required":[s],"additionalProperties":false
            })),
            false,
            None,
        )
    };
    let mut rules = Rules::default();
    rules.unmasked(0.5, 2);
    let mut expected = vec![];
    for (key, kind, path) in [
        ("amount", "integer", [0, 1, 2, 3, 4]),
        ("name", "string", [0, 8, 2, 9, 4]),
    ] {
        let mut state = shape(key, kind);
        rules.schedule(2., &state, &path, &vocab, [7, 7]);
        expected.push(state.build_token_mask(&vocab));
        for id in path {
            assert!(state.advance_bytes(id, vocab.raw_piece(id), false));
            expected.push(state.build_token_mask(&vocab));
        }
    }
    rules.schedule(1., &shape("name", "string"), &[5, 6], &vocab, [7, 7]);
    assert_eq!(rules.pending_rows(), 15);
    assert!(rules.words().is_empty());
    rules.resolve(vocab.mask_words).unwrap();
    assert_eq!(rules.pending_rows(), 0);
    for rule in &rules.filters()[..2] {
        assert_eq!(rule.scale, 0.5);
        assert_eq!(rule.offset, -1);
    }
    for (r, m) in rules.filters()[2..14].iter().zip(&expected) {
        assert_eq!(r.scale, 2.);
        let first = r.offset as usize;
        assert_eq!(&rules.words()[first..first + vocab.mask_words], m.as_ref());
    }
    for r in &rules.filters()[15..] {
        assert_eq!(rules.words()[r.offset as usize], vocab.eos_only_mask[0]);
    }
    rules.clear();
    assert!(rules.filters().is_empty() && rules.words().is_empty());
    // Grammar work resolves after the repetition history is built. Its
    // offsets must skip all histories without affecting unrelated slots.
    let state = shape("name", "string");
    rules.schedule(2., &state, &[0, 8], &vocab, [7, 7]);
    rules.repetition(1.04, &[3, 3, 7], &[0, 8]);
    rules.unmasked(1., 1);
    rules.schedule(1., &state, &[], &vocab, [7, 7]);
    assert_eq!(rules.filters().len(), 5);
    assert_eq!(rules.pending_rows(), 4);
    rules.resolve(vocab.mask_words).unwrap();
    let width = qwen4_core::VOCAB_SIZE / 32;
    let initial = state.build_token_mask(&vocab);
    let filters = rules.filters();
    for (i, expected) in [136u32, 137, 393].into_iter().enumerate() {
        assert_eq!(rules.words()[filters[i].history as usize], expected);
        assert_eq!(filters[i].offset as usize, width * 3 + i * vocab.mask_words);
    }
    assert_eq!((filters[3].offset, filters[3].history), (-1, -1));
    assert_eq!(filters[4].history, -1);
    for filter in [&filters[0], &filters[4]] {
        let at = filter.offset as usize;
        assert_eq!(&rules.words()[at..at + vocab.mask_words], initial.as_ref());
    }
    rules.clear();
    rules.schedule(1., &shape("name", "string"), &[], &vocab, [7, 7]);
    assert!(rules.resolve(vocab.mask_words + 1).is_err());
}
