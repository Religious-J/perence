use perence_a100::rules::Rules;
use qwen4_server::json_grammar::{GrammarVocab, JsonGrammarState, SchemaNode};
use serde_json::json;
use std::sync::Arc;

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
    rules.schedule(1., &shape("name", "string"), &[], &vocab, [7, 7]);
    assert!(rules.resolve(vocab.mask_words + 1).is_err());
}

#[test]
fn repetition_tracks_only_strict_draft_prefixes_and_does_not_leak_between_slots() {
    let mut rules = Rules::default();
    rules.unmasked(1.0, 1);
    rules.repetition(1.04, &[], &[]);
    assert!(rules.words().is_empty());
    rules.unmasked(2.0, 4);
    let last = qwen4_core::VOCAB_SIZE as i32 - 1;
    rules.repetition(1.04, &[0, 31, 31, last, -1, last + 1], &[32, 31, 77]);
    rules.unmasked(2.0, 1);
    rules.repetition(1.04, &[83], &[]);
    rules.unmasked(1.0, 1);
    let masks = rules.words();
    let has = |row: usize, id: usize| {
        let offset = rules.filters()[row].seen;
        offset >= 0 && masks[offset as usize + id / 32] & (1u32 << (id % 32)) != 0
    };
    for row in 1..5 {
        assert_eq!(rules.filters()[row].repetition, 1.04);
        assert!(has(row, 0) && has(row, 31) && has(row, last as usize));
        assert_eq!(has(row, 32), row >= 2);
        assert_eq!(has(row, 77), row >= 4);
        assert!(!has(row, 83));
    }
    assert!(has(5, 83) && !has(5, 31) && !has(5, 77));
    assert!(!has(0, 0) && !has(6, 83));
    rules.clear();
    assert!(rules.words().is_empty() && rules.filters().is_empty());
    rules.unmasked(1., 1);
    rules.repetition(1.04, &[31], &[]);
    assert_eq!(rules.words()[0], 1u32 << 31);
    assert_eq!(rules.words()[1], 0);
}

#[test]
fn grammar_resolution_appends_without_overwriting_repetition_masks() {
    let vocab = Arc::new(GrammarVocab::build(
        ["{", "}", "$"].into_iter().map(str::to_owned).collect(),
        vec![2],
    ));
    let mut state = JsonGrammarState::new(
        SchemaNode::from_json_schema(&json!({
            "type": "object", "properties": {}, "additionalProperties": false
        })),
        false,
        None,
    );
    let mut rules = Rules::default();
    rules.schedule(1., &state, &[0], &vocab, [2, 2]);
    rules.repetition(1.04, &[1], &[0]);
    let history = rules.words().to_vec();
    let first = state.build_token_mask(&vocab);
    assert!(state.advance_bytes(0, vocab.raw_piece(0), false));
    let second = state.build_token_mask(&vocab);
    rules.resolve(vocab.mask_words).unwrap();
    assert_eq!(history, &rules.words()[..history.len()]);
    for (j, expected) in [first, second].iter().enumerate() {
        let row = rules.filters()[j];
        assert_eq!(rules.words()[row.seen as usize], 2 + j as u32);
        let offset = row.offset as usize;
        assert!(offset >= history.len());
        assert_eq!(&rules.words()[offset..offset + vocab.mask_words], expected.as_ref());
    }
}
