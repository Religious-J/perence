use perence_a100::policy::PromptWindow;
use perence_a100::policy::{Prefixes, Proposal, decide, prefill_end, vision_positions};
use qwen4_server::qwen4_sampler::TokenDistribution;
use qwen4_server::qwen4_tokenizer::IMAGE_PAD_ID;
use std::time::{Duration, Instant};

#[test]
fn h20_only_hints_queued_prompts_behind_busy_prefill() {
    use perence_a100::policy::PrefillSchedule::{H20, Legacy};
    for active in [0, 1, 8, 16, 23, 24, 32, 64] {
        for work in [0, 1, 512, 1023, 1024, 2048, 4096] {
            assert_eq!(H20.prefetch_ple(active, work), active >= 24 && work >= 1024);
            assert!(!Legacy.prefetch_ple(active, work));
        }
    }
}

#[test]
fn h20_keeps_the_pair_window_for_target_only_unless_explicitly_enabled() {
    use perence_a100::policy::PrefillSchedule::{H20, Legacy};
    use std::ffi::OsStr;

    for draft in [None, Some(0), Some(1), Some(3), Some(7)] {
        let enabled = Some(OsStr::new("1"));
        assert_eq!(
            H20.prompt_window(true, draft, None),
            if draft == Some(0) {
                PromptWindow::Disabled
            } else {
                PromptWindow::Bounded
            }
        );
        assert_eq!(
            H20.prompt_window(true, draft, enabled),
            PromptWindow::Expanded
        );
        for flag in ["", "0", "invalid", "01"] {
            assert_eq!(
                H20.prompt_window(true, draft, Some(OsStr::new(flag))),
                PromptWindow::Disabled
            );
        }
        for flag in [None, enabled] {
            assert_eq!(
                Legacy.prompt_window(true, draft, flag),
                PromptWindow::Disabled
            );
            assert_eq!(
                H20.prompt_window(false, draft, flag),
                PromptWindow::Disabled
            );
        }
    }
}

#[test]
fn h20_serves_a_full_window_promptly_without_changing_its_shape() {
    use perence_a100::policy::PrefillSchedule::{H20, Legacy};
    use perence_a100::policy::PromptWindow::{Bounded, Disabled};
    let age = Duration::from_millis;
    for c in [24, 32, 64] {
        for w in (528..=1024).step_by(16) {
            for n in 1..6 {
                let limit = 2048 / w;
                for remaining in [None, Some(1), Some(12), Some(13), Some(2048)] {
                    let group = H20.burst(Bounded, c, 2048, vec![w; n], remaining).unwrap();
                    assert_eq!(group.rows(), n.min(limit) * w);
                    assert_eq!(group.defer(0, age(0)), n < limit);
                    assert_eq!(group.defer(23, age(39)), n < limit);
                    assert!(!group.defer(24, age(0)));
                    assert!(!group.defer(0, age(40)));
                }
            }
        }
    }
    for a in [
        [1024, 768],
        [0, 1024],
        [528, 0],
        [512, 512],
        [1023, 1023],
        [1040, 1040],
    ] {
        assert!(H20.burst(Bounded, 32, 8192, a, [10]).is_none());
    }
    for (sch, window, c, room) in [
        (H20, Disabled, 64, 8192),
        (H20, Bounded, 23, 8192),
        (H20, Bounded, 32, 2047),
        (Legacy, Bounded, 32, 8192),
    ] {
        assert!(sch.burst(window, c, room, [1024; 4], [12]).is_none());
    }
}

#[test]
fn h20_reuses_backing_only_for_a_busy_wave() {
    use perence_a100::policy::MappingReuse;
    use perence_a100::policy::PrefillSchedule::{H20, Legacy};

    for (policy, supported) in [(Legacy, true), (H20, false), (Legacy, false)] {
        let mut state = MappingReuse::new(policy, supported, None);
        assert_eq!(state.update(64, true), None);
        assert_eq!(state.update(0, false), None);
    }
    for flag in ["0", "", "invalid"] {
        let mut state = MappingReuse::new(H20, true, Some(flag));
        assert_eq!(state.update(64, true), None);
    }
    for flag in [None, Some("1")] {
        let mut state = MappingReuse::new(H20, true, flag);
        for _ in 0..2 {
            assert_eq!(state.update(23, true), None);
            assert_eq!(state.update(24, false), Some(true));
            assert_eq!(state.update(64, true), None);
            assert_eq!(state.update(1, false), None);
            assert_eq!(state.update(0, true), None);
            assert_eq!(state.update(0, false), Some(false));
            assert_eq!(state.update(0, false), None);
        }
    }
}

#[test]
fn h20_limits_kv_bypass_without_losing_prefix_or_image_order() {
    use perence_a100::policy::PrefillSchedule::{H20, Legacy};
    use std::collections::VecDeque;

    assert!(!H20.hold_for_kv(Duration::from_millis(499)));
    assert!(H20.hold_for_kv(Duration::from_millis(500)));
    assert!(H20.hold_for_kv(Duration::MAX));
    assert!(!Legacy.hold_for_kv(Duration::MAX));
    // A, B could not fit, C was placed into the last GPU slot, D
    // was never inspected. A and B remain ahead of D next time.
    let mut q = VecDeque::from(['D', 'A', 'B']);
    Legacy.restore_waiters(&mut q, 2);
    assert_eq!(q, ['D', 'A', 'B']);
    H20.restore_waiters(&mut q, 2);
    assert_eq!(q, ['A', 'B', 'D']);
    H20.restore_waiters(&mut q, 0);
    H20.restore_waiters(&mut q, 3);
    assert_eq!(q, ['A', 'B', 'D']);
    q.clear();
    H20.restore_waiters(&mut q, 0);
    assert!(q.is_empty());
}

#[test]
fn private_snapshots_match_whole_prefixes_and_expire() {
    let mut cache = Prefixes::new(8, 2);
    let now = Instant::now();
    let expiry = now + Duration::from_millis(5);
    let ids: Vec<i32> = (1..=500).collect();
    assert_eq!(cache.slot(), Some(8));
    cache.insert(8, "a", None, &ids[..400], Some(expiry));
    assert_eq!(cache.probe("a", None, &ids, now).hit, Some((8, 400)));
    assert_eq!(cache.probe("b", None, &ids, now).hit, None);
    cache.insert(9, "a", None, &ids[..480], None);
    let mut other = ids.clone();
    other[453] = 9;
    let found = cache.probe("a", None, &other, now);
    assert_eq!(found.hit, Some((8, 400)));
    assert_eq!(found.common, 453);
    assert_eq!(cache.slot(), None);
    assert_eq!(cache.evict(), Some(9));
    assert_eq!(cache.probe("a", None, &ids, expiry).hit, None);
    assert_eq!(cache.expire(expiry), [8]);
    cache.insert(8, "b", None, &ids, Some(expiry));
    cache.insert(9, "a", None, &ids, None);
    assert_eq!(cache.delete("a"), [9]);
    assert_eq!(cache.probe("b", None, &ids, now).hit, Some((8, 500)));
}

#[test]
fn only_pay_for_reusable_intermediate_prefixes() {
    use perence_a100::policy::intermediate;
    assert_eq!(intermediate(0, 0, 135), None);
    assert_eq!(intermediate(0, 0, 318), None);
    assert_eq!(intermediate(0, 0, 4099), Some(4064));
    assert_eq!(intermediate(20, 21, 316), None);
    assert_eq!(intermediate(20, 79, 316), Some(79));
    assert_eq!(intermediate(0, 29, 143), Some(29));
    assert_eq!(intermediate(2451, 2458, 2512), Some(2458));
    assert_eq!(intermediate(0, 191, 191), None);
    assert_eq!(intermediate(128, 128, 2811), None);
}

#[test]
fn long_documents_keep_a_reusable_tail_boundary_over_a_short_heading() {
    use perence_a100::policy::intermediate;
    for heading in [16, 37, 38, 127, 255] {
        assert_eq!(intermediate(0, heading, 8279), Some(8240));
    }
    assert_eq!(intermediate(0, 256, 8279), Some(256));
    assert_eq!(intermediate(12, 40, 8279), None);
    assert_eq!(intermediate(12, 40, 512), Some(40));
    assert_eq!(intermediate(256, 7740, 8279), Some(7740));
}

#[test]
fn bound_active_prefill_without_losing_cache_boundaries() {
    assert_eq!(prefill_end(0, 5000, 2048, None), 2048);
    assert_eq!(prefill_end(2000, 5000, 64, Some(2009)), 2009);
    assert_eq!(prefill_end(2009, 5000, 64, Some(2009)), 2073);
    assert_eq!(prefill_end(4987, 5000, 64, None), 5000);
}

#[test]
fn stochastic_acceptance_samples_positive_residual_exactly() {
    let dist = TokenDistribution {
        entries: vec![(10, 0.25), (11, 0.5), (12, 0.25)],
    };
    let q = Proposal {
        token: 10,
        ids: &[10, 11],
        probs: &[0.75, 0.25],
    };
    assert_eq!(decide(&dist, q, 0.333, 0.9).unwrap(), (10, true));
    assert_eq!(decide(&dist, q, 0.334, 0.49).unwrap(), (11, false));
    assert_eq!(decide(&dist, q, 0.9, 0.51).unwrap(), (12, false));
    assert!(decide(&dist, Proposal { token: 0, ..q }, 0.1, 0.9).is_err());
    assert!(
        decide(
            &dist,
            Proposal {
                probs: &[f32::NAN, 0.5],
                ..q
            },
            0.1,
            0.9
        )
        .is_err()
    );
}

#[test]
fn vision_grid_maps_each_patch_once_and_text_resumes_at_max_axis() {
    let i = IMAGE_PAD_ID;
    let p = vision_positions(&[3, i, i, i, i, i, i, 6, i, 7], &[(1, 4, 6), (1, 2, 2)]).unwrap();
    assert_eq!(p[0], (0, 0, -1));
    assert_eq!(p[6], (1, 65538, 5));
    assert_eq!(p[7], (4, 0, -1));
    assert_eq!(p[8], (5, 0, 6));
    assert_eq!(p[9], (6, 0, -1));
    assert!(vision_positions(&[3, i, 6], &[(1, 4, 6)]).is_err());
    assert!(vision_positions(&[3, i, 6], &[(1, 3, 2)]).is_err());
}

#[test]
fn h20_limits_visual_pieces_to_one_active_image_and_leaves_short_text_unchanged() {
    use perence_a100::policy::PrefillSchedule::{H20, Legacy};
    assert_eq!(H20.vision_budget(2048, 1, true, 2304), Some(1024));
    assert_eq!(H20.vision_budget(900, 1, true, 3072), Some(900));
    assert_eq!(H20.vision_budget(3200, 1, true, 4096), Some(1024));
    for (pending, images, context) in [
        (0, true, 3072),
        (2, true, 2304),
        (1, false, 3072),
        (1, true, 512),
        (1, true, 4097),
    ] {
        assert_eq!(H20.vision_budget(2048, pending, images, context), None);
    }
    assert_eq!(Legacy.vision_budget(2048, 1, true, 2304), None);
}

#[test]
fn ranked_sampling_reproduces_the_full_vocabulary_including_ties() {
    use perence_a100::policy::Ranked;
    use qwen4_server::qwen4_sampler::{SamplingParams, TokenSampler};
    let sampler = TokenSampler::new(123);
    let scores: Vec<_> = (0..248320)
        .map(|i| (((i * 513 + 12) % 19171) as f32 - 5000.0) / 711.0)
        .collect();
    for (k, t, p, m) in [
        (1, 0.5, 1., 0.),
        (20, 0.7, 0.91, 0.),
        (32, 1.8, 0.84, 0.87),
        (9, 0.2, 1., 0.),
    ] {
        let params = SamplingParams {
            top_k: k,
            temperature: t,
            top_p: p,
            min_p: m,
            ..SamplingParams::default()
        };
        let expected = sampler.build_distribution(&scores, &params, &[]).entries;
        let scaled: Vec<f32> = scores
            .iter()
            .map(|&x| if k == 1 { x } else { x * (1. / t) })
            .collect();
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.select_nth_unstable_by(32, |&a, &b| scaled[b].total_cmp(&scaled[a]).then(a.cmp(&b)));
        order[..32].sort_by(|&a, &b| scaled[b].total_cmp(&scaled[a]).then(a.cmp(&b)));
        let row = Ranked {
            ids: std::array::from_fn(|i| order[i] as i32),
            scores: std::array::from_fn(|i| scaled[order[i]]),
        };
        let got = row.distribution(&sampler, &params).unwrap().entries;
        assert_eq!(got, expected);
    }
}

#[test]
fn vision_rejects_a_combined_grid_larger_than_the_image_buffer() {
    let tokens = vec![IMAGE_PAD_ID; 8192 + 1];
    let mut grids = vec![(1, 64, 64); 8];
    assert!(vision_positions(&tokens[..8192], &grids).is_ok());
    grids.push((1, 2, 2));
    assert!(vision_positions(&tokens, &grids).is_err());
}

#[test]
fn short_prompts_stay_whole_and_long_inputs_yield() {
    use perence_a100::policy::{active_budget, next_piece};
    assert_eq!(active_budget(2048, None, 0, 0), 0);
    assert_eq!(active_budget(2048, None, 1, 1_000_000), 48);
    assert_eq!(active_budget(2048, None, 1, 96), 96);
    assert_eq!(active_budget(2048, None, 4, 58), 256);
    assert_eq!(active_budget(2048, None, 3, 344), 256);
    assert_eq!(active_budget(2048, None, 12, 100_000), 48);
    assert_eq!(active_budget(2048, None, 8, 512), 768);
    assert_eq!(active_budget(2048, None, 8, 513), 48);
    assert_eq!(active_budget(2048, None, 7, 128), 256);
    assert_eq!(active_budget(2048, None, 63, 38), 768);
    assert_eq!(active_budget(120, None, 9, 310), 120);
    assert_eq!(active_budget(120, Some(51), 9, 310), 51);
    assert_eq!(active_budget(130, Some(512), 1, 51_200), 130);
    assert_eq!(next_piece(0, 53, 64, None, 16), Some(53));
    assert_eq!(next_piece(0, 53, 38, None, 16), None);
    assert_eq!(next_piece(0, 53, 38, None, 0), Some(38));
    assert_eq!(next_piece(32, 1200, 68, Some(71), 15), Some(71));
    assert_eq!(next_piece(2048, 2048, 38, None, 0), Some(2048));
    assert_eq!(next_piece(0, 194, 4096, None, 926), None);
    assert_eq!(next_piece(0, 194, 4096, None, 830), Some(194));
    assert_eq!(next_piece(0, 1, 4096, None, 1024), None);
    assert_eq!(next_piece(0, 8192, 6144, None, 0), Some(6144));
    assert_eq!(next_piece(1024, 1218, 4096, None, 830), Some(1218));
}

#[test]
fn short_replies_never_lower_greedy_batch_depth_with_spare_page_space() {
    use perence_a100::policy::batch_depth;
    assert_eq!(batch_depth(7, []), 0);
    assert_eq!(batch_depth(7, [(1, 120)]), 0);
    assert_eq!(batch_depth(7, [(4, 128), (2, 64)]), 3);
    assert_eq!(batch_depth(7, [(1, 60), (20, 30)]), 7);
    assert_eq!(batch_depth(7, [(4, 4), (20, 30)]), 4);
    assert_eq!(batch_depth(7, [(1, 0), (20, 30)]), 0);
    assert_eq!(batch_depth(0, [(20, 30)]), 0);
    for n in 0..=7 {
        for left in 1..=130 {
            for tokens in 240..260usize {
                let spare = (tokens + left - 1).next_multiple_of(256) - tokens;
                let k = batch_depth(n, [(left, spare), (17, 32)]);
                assert!(k <= n && tokens + k <= tokens + spare);
                assert_eq!(k, n.min(spare));
            }
        }
    }
}

#[test]
fn lookahead_tracks_useful_proposals_without_changing_seeded_sampling() {
    use perence_a100::policy::{Lookahead, depth_cap};
    let mut history = Lookahead::default();
    assert_eq!(depth_cap(None, false, &[history]), 7);
    assert_eq!(depth_cap(None, false, &[history; 32]), 3);
    for _ in 0..8 {
        history.observe(7, 0);
    }
    assert_eq!(depth_cap(None, false, &[history]), 3);
    assert_eq!(depth_cap(None, true, &[history; 8]), 7);
    for k in 0..=7 {
        assert_eq!(depth_cap(Some(k), false, &[history; 4]), k);
    }
    for _ in 0..8 {
        history.observe(3, 3);
    }
    assert_eq!(depth_cap(None, false, &[history; 16]), 7);
    for _ in 0..8 {
        history.observe(2, 1);
    }
    assert_eq!(depth_cap(None, false, &[history; 16]), 7);
}

#[test]
fn idle_coalescing_is_bounded_and_never_delays_an_active_answer() {
    use perence_a100::policy::gather_more;
    assert!(!gather_more(0, 1, 8, 0, 0));
    assert!(!gather_more(1, 1, 8, 5, 0));
    assert!(!gather_more(0, 0, 8, 5, 0));
    assert!(!gather_more(0, 8, 8, 5, 0));
    assert!(gather_more(0, 1, 8, 1, 0));
    assert!(gather_more(0, 4, 8, 6, 499));
    assert!(!gather_more(0, 4, 8, 6, 1500));
}

#[test]
fn snapshots_replaced_in_the_same_prompt_batch_skip_the_copy() {
    use perence_a100::policy::snapshot_mask;
    let group = [
        (true, false),
        (false, false),
        (true, true),
        (true, false),
        (false, false),
        (true, false),
    ];
    assert_eq!(snapshot_mask(0, group), 0);
    assert_eq!(snapshot_mask(1, group), 0b100100);
    assert_eq!(snapshot_mask(2, group), 0b101100);
    assert_eq!(snapshot_mask(4, group), 0b101101);
    assert_eq!(snapshot_mask(12, [(true, false); 64]), u64::MAX << 52);
    assert_eq!(snapshot_mask(64, [(true, false); 64]), u64::MAX);
    assert_eq!(snapshot_mask(1, [(false, true); 2]), 0);
}

#[test]
fn visual_snapshots_need_the_same_run_and_the_same_complete_image_sequence() {
    let mut cache = Prefixes::new(8, 3);
    let now = Instant::now();
    let ids = [1, IMAGE_PAD_ID, IMAGE_PAD_ID, 2, 3];
    let blue = Some([31; 32]);
    let red = Some([37; 32]);
    cache.insert(8, "a", blue, &ids[..4], None);
    cache.insert(9, "a", red, &ids, None);
    cache.insert(10, "b", blue, &ids, None);
    assert_eq!(cache.probe("a", blue, &ids, now).hit, Some((8, 4)));
    assert_eq!(cache.probe("a", red, &ids, now).hit, Some((9, 5)));
    assert_eq!(cache.probe("b", blue, &ids, now).hit, Some((10, 5)));
    assert_eq!(cache.probe("b", red, &ids, now).common, 0);
    assert_eq!(cache.probe("b", None, &ids, now).hit, None);
    assert_eq!(cache.delete("a"), [8, 9]);
    assert_eq!(cache.probe("a", red, &ids, now).hit, None);
    assert_eq!(cache.probe("b", blue, &ids, now).hit, Some((10, 5)));
}

#[test]
fn hopper_mixed_pass_reserves_verifier_rows() {
    use perence_a100::policy::hopper_window;
    for width in [4, 8] {
        for batch in 1..=64 {
            let used = batch * width;
            let space = 8192 - used;
            assert_eq!(used + hopper_window(space, used), 1024);
            assert_eq!(hopper_window(32, used), 32);
            assert_eq!(hopper_window(0, used), 0);
        }
    }
    assert_eq!(hopper_window(8192, 0), 1024);
    assert_eq!(hopper_window(8192, 1024), 0);
    assert_eq!(hopper_window(8192, 1025), 0);
}

#[test]
fn hopper_finishes_short_prompts_in_few_passes_and_bounds_background_work() {
    use perence_a100::policy::hopper_budget;
    assert_eq!(hopper_budget(2048, 0, 300), 1024);
    assert_eq!(hopper_budget(2048, 0, 1800), 1024);
    assert_eq!(hopper_budget(2048, 0, 2049), 128);
    assert_eq!(hopper_budget(2048, 0, 80000), 128);
    assert_eq!(hopper_budget(2048, 79000, 80000), 128);
    assert_eq!(hopper_budget(2048, 79000, 79040), 40);
    assert_eq!(hopper_budget(90, 400, 8000), 90);
    assert_eq!(hopper_budget(0, 0, 50), 0);
}

#[test]
fn long_snapshot_does_not_split_the_last_recurrent_tile_on_reuse() {
    use perence_a100::policy::hopper_intermediate;
    for shared in [8192, 262144, 524288] {
        let cut = shared + 64;
        assert_eq!(hopper_intermediate(0, 0, shared + 114), Some(cut));
        for tail in 9..32 {
            assert_eq!(hopper_intermediate(0, 0, shared + 96 + tail), Some(cut));
            assert_eq!(
                hopper_intermediate(cut, shared + 96, shared + 96 + tail),
                None
            );
        }
    }
    assert_eq!(hopper_intermediate(0, 8191, 9435), Some(8128));
    assert_eq!(hopper_intermediate(0, 29, 143), Some(29));
    assert_eq!(hopper_intermediate(8192, 8192, 9435), None);
    assert_eq!(hopper_intermediate(0, 9435, 9435), None);
    assert_eq!(hopper_intermediate(0, 234, 9435), Some(9344));
    assert_eq!(hopper_intermediate(8000, 8392, 9435), Some(8384));
}

#[test]
fn h20_packs_complete_prompts_in_space_left_by_verification() {
    use perence_a100::policy::PrefillSchedule::{self, H20, Legacy};

    for sms in [0, 78, 108, 132] {
        for fp8 in [false, true] {
            let expected = if fp8 && sms == 78 { H20 } else { Legacy };
            assert_eq!(PrefillSchedule::select(true, fp8, sms, None), expected);
            assert_eq!(PrefillSchedule::select(false, fp8, sms, None), Legacy);
            assert_eq!(PrefillSchedule::select(true, fp8, sms, Some(1024)), Legacy);
        }
    }
    for verifying in [0, 4, 64, 128, 256, 512] {
        assert_eq!(H20.window(8192 - verifying, verifying), 2048);
        assert_eq!(H20.window(48, verifying), 48);
        assert_eq!(H20.window(0, verifying), 0);
        assert_eq!(Legacy.window(8192 - verifying, verifying), 1024 - verifying);
    }
    assert_eq!(H20.piece(0, 1024, 1024, None, 1024), Some(1024));
    assert_eq!(Legacy.piece(0, 1024, 1024, None, 1024), None);
    assert_eq!(H20.piece(0, 1024, 1023, None, 1024), None);
    assert_eq!(H20.piece(0, 1024, 1024, None, 1025), None);
    assert_eq!(H20.piece(512, 1500, 800, Some(1280), 1024), Some(1280));
    assert_eq!(H20.piece(1024, 2050, 128, None, 0), Some(1152));
    assert_eq!(H20.piece(0, 8192, 4096, None, 0), Some(4096));
    assert_eq!(H20.piece(1024, 1024, 48, None, 0), Some(1024));
}

#[test]
fn h20_burst_is_bounded_by_slots_space_and_complete_uniform_prompts() {
    use perence_a100::policy::PrefillSchedule::{H20, Legacy};
    let initial = |live, space, widths: &[usize]| {
        H20.burst(
            PromptWindow::Expanded,
            live,
            space,
            widths.iter().copied(),
            [],
        )
    };
    for c in [24, 32, 64] {
        for (room, count, rows) in [
            (8192, 16, 4096),
            (8192 - 512, 16, 4096),
            (4095, 16, 3072),
            (3072, 3, 3072),
            (8192, 1, 1024),
            (8192, 2, 2048),
        ] {
            assert_eq!(initial(c, room, &vec![1024; count]).unwrap().rows(), rows);
        }
        assert_eq!(initial(c, 8192, &[768; 5]).unwrap().rows(), 3072);
        assert_eq!(initial(c, 8192, &[528; 8]).unwrap().rows(), 2112);
        for (remaining, count) in [([99, 13], 3), ([12, 128], 2), ([50, 1], 2)] {
            let group = H20
                .burst(
                    PromptWindow::Expanded,
                    c,
                    8192 - c * 4,
                    [1024; 8],
                    remaining,
                )
                .unwrap();
            assert_eq!(group.rows(), count * 1024);
        }
    }
    for c in [0, 8, 16, 23] {
        assert!(initial(c, 8192, &[1024; 4]).is_none());
    }
    for w in [0, 512, 529, 1023, 1040, 2048, usize::MAX] {
        assert!(initial(32, 8192, &[w; 6]).is_none());
    }
    for w in [
        &[][..],
        &[1024, 1024, 0, 1024],
        &[1024, 1024, 1024, 1024, 768],
    ] {
        assert!(initial(64, 8192, w).is_none());
    }
    assert!(initial(64, 3071, &[1024; 4]).is_none());
    assert!(
        Legacy
            .burst(PromptWindow::Expanded, 64, 8192, [1024; 4], [1])
            .is_none()
    );
}

#[test]
fn h20_releases_full_packs_and_bounds_extra_decode_steps_at_the_tail() {
    use perence_a100::policy::PrefillSchedule::H20;
    use std::time::Duration;
    let us = Duration::from_micros;
    let refill = |n, left| {
        H20.burst(PromptWindow::Expanded, 64, 8192, vec![1024; n], [123, left])
            .unwrap()
    };
    assert!(!refill(4, 13).defer(0, us(0)));
    assert!(!refill(3, 13).defer(0, us(0)));
    assert!(refill(2, 13).defer(0, us(39_999)));
    assert!(!refill(2, 13).defer(0, us(40_000)));
    assert!(!refill(1, 13).defer(24, us(0)));
    for n in [1, 2, 4, 24, 48] {
        let batch = refill(n, 12);
        assert_eq!(batch.rows(), n.min(2) * 1024);
        assert!(batch.defer(23, us(159_999)));
        assert!(!batch.defer(24, us(1)));
        assert!(!batch.defer(5, us(160_000)));
    }
    assert_eq!(
        H20.burst(PromptWindow::Expanded, 32, 8192, [1024; 32], [])
            .unwrap()
            .rows(),
        4096
    );
}

#[test]
fn h20_finishes_recent_prompt_tails_without_starving_old_requests() {
    use perence_a100::policy::PrefillSchedule::{H20, Legacy};
    let first = H20.priority(20, 0, 1024, 1024);
    let finish = H20.priority(21, 1008, 1024, 1024);
    assert!(finish < first);
    assert!(H20.priority(15, 0, 8192, 1024) < finish);
    assert!(H20.priority(21, 256, 2048, 1024) > first);
    assert!(H20.priority(21, 4096, 4112, 1024) > first);
    assert!(Legacy.priority(20, 0, 1024, 1024) < Legacy.priority(21, 1008, 1024, 1024));
    assert_eq!(H20.priority(0, 999, 1024, 1024).0, 0);
    assert_eq!(H20.priority(usize::MAX, 0, 2048, 1024).0, usize::MAX);
}

#[test]
fn h20_decode_head_start_is_bounded_by_both_steps_and_wall_time() {
    use perence_a100::policy::PrefillSchedule::{H20, Legacy};
    let ms = Duration::from_millis;
    assert!(H20.defer(16, 1, 0, ms(0)));
    assert!(H20.defer(32, 10, 5, ms(100)));
    assert!(!H20.defer(15, 1, 0, ms(1)));
    assert!(!H20.defer(32, 0, 0, ms(20)));
    assert!(!H20.defer(32, 24, 0, ms(1)));
    assert!(!H20.defer(32, 1, 24, ms(80)));
    assert!(!H20.defer(32, 1, 1, ms(400)));
    assert!(!Legacy.defer(32, 1, 0, ms(1)));
    assert!(H20.can_wait(0, 1024, false));
    assert!(!H20.can_wait(0, 128, false));
    assert!(!H20.can_wait(0, 2049, false));
    assert!(!H20.can_wait(0, 1024, true));
    assert!(!H20.can_wait(16, 1024, false));
    assert!(!Legacy.can_wait(0, 1024, false));
}

#[test]
fn h20_keeps_short_and_visual_work_on_the_small_prefill_path() {
    use perence_a100::policy::PrefillSchedule::{H20, Legacy};
    for n in [0, 128, 256, 257, 511, 512] {
        assert_eq!(H20.with_prompt(n, false), Legacy);
        assert!(!H20.can_wait(0, n, false));
    }
    for n in [513, 1023, 1024, 1536, 2048, 8192] {
        assert_eq!(H20.with_prompt(n, false), H20);
        assert_eq!(H20.with_prompt(n, true), Legacy);
        assert_eq!(Legacy.with_prompt(n, false), Legacy);
    }
    for prompts in [[512, 1024], [2048, 80]] {
        let mode = prompts
            .into_iter()
            .fold(H20, |mode, n| mode.with_prompt(n, false));
        assert_eq!(mode, Legacy);
        assert_eq!(mode.window(8192, 64), 960);
        assert_eq!(mode.piece(0, 128, 512, None, 1024), None);
    }
}
