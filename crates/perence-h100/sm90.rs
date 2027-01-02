#[path = "../perence-a100/instructions.rs"]
mod instructions;

pub fn verify(code: &str, assembler: &str) -> Result<(), String> {
    instructions::verify_instructions(
        code,
        assembler,
        "sm_90a",
        [
            "QGMMA.64x8x32.F32.E4M3.E4M3",
            "QGMMA.64x64x32.F32.E4M3.E4M3",
            "QGMMA.64x128x32.F32.E4M3.E4M3",
            "F2FP.SATFINITE.E4M3.F32",
            "UTMALDG.2D",
            "HGMMA.64x64x16.F32.BF16",
            "HMMA.16816.F32.BF16",
            "LDGSTS",
        ],
    )?;
    let panel = ["UTMALDG.2D"].as_slice();
    let quarters = ["UTMALDG.3D", "UTMALDG.4D"].as_slice();
    for (symbol, product, loads) in [
        (
            "hopper7experts7verify47gate_upE",
            "QGMMA.64x8x32.F32.E4M3.E4M3",
            ["LDGSTS"].as_slice(),
        ),
        (
            "hopper7experts7verify412quant_sharedE",
            "F2FP.SATFINITE.E4M3.F32",
            ["PREEXIT", "ACQBULK", "HMMA.16816.F32.BF16"].as_slice(),
        ),
        (
            "hopper7experts7verify44downE",
            "QGMMA.64x8x32.F32.E4M3.E4M3",
            ["LDGSTS"].as_slice(),
        ),
        ("hopper7experts7groupedILb1ELi8E", "PREEXIT", &[][..]),
        ("hopper7experts7groupedILb1ELi16E", "PREEXIT", &[][..]),
        ("hopper7experts7groupedILb0ELi8E", "ACQBULK", &[][..]),
        ("hopper7experts7groupedILb0ELi16E", "ACQBULK", &[][..]),
        ("hopper9quant_vecILi2E", "PREEXIT", &[][..]),
        ("hopper9quant_vecILi4E", "PREEXIT", &[][..]),
        ("hopper10gate_quantE", "PREEXIT", &[][..]),
        ("hc8010side_quantILb0ELi1E", "PREEXIT", &[][..]),
        ("hc8010side_quantILb1ELi1E", "PREEXIT", &[][..]),
        ("hc8010side_quantILb1ELi2E", "PREEXIT", &[][..]),
        ("hc804normILb0ELb0ELi0E", "PREEXIT", &[][..]),
        (
            "hc804normILb1ELb0ELi0ELb0ELb0ELb0ELb0ELb0E",
            "PREEXIT",
            &[][..],
        ),
        ("hc804normILb1ELb0ELi1E", "PREEXIT", &[][..]),
        (
            "hopper15verify_four_qkvILi3EE",
            "HMMA.16816.F32.BF16",
            ["PREEXIT", "ACQBULK"].as_slice(),
        ),
        (
            "hopper15verify_four_qkvILi4EE",
            "HMMA.16816.F32.BF16",
            ["PREEXIT", "ACQBULK"].as_slice(),
        ),
        (
            "hopper11verify_out4E",
            "HGMMA.64x8x16.F32.BF16",
            ["UTMALDG.3D", "SYNCS.PHASECHK"].as_slice(),
        ),
        (
            "hc8012verify_pair4E",
            "HMMA.16816.F32.BF16",
            ["PREEXIT", "ACQBULK"].as_slice(),
        ),
        (
            "hc8010verify_up4E",
            "HMMA.16816.F32.BF16",
            ["PREEXIT", "ACQBULK"].as_slice(),
        ),
        (
            "hopper7experts8row_warpILb1E",
            "QGMMA.64x8x32.F32.E4M3.E4M3",
            ["LDGSTS", "PREEXIT"].as_slice(),
        ),
        (
            "hopper7experts8row_warpILb0E",
            "QGMMA.64x8x32.F32.E4M3.E4M3",
            ["LDGSTS", "ACQBULK"].as_slice(),
        ),
        (
            "sparse809verify_qkILb1EP13__nv_bfloat16Lb0E",
            "PREEXIT",
            &[][..],
        ),
        (
            "sparse809verify_qkILb1EN6hopper7HistoryELb0E",
            "PREEXIT",
            ["F2FP.F16.E4M3"].as_slice(),
        ),
        (
            "sparse809verify_qkILb1EP13__nv_bfloat16Lb1E",
            "PREEXIT",
            &[][..],
        ),
        (
            "sparse809verify_qkILb1EN6hopper7HistoryELb1E",
            "PREEXIT",
            ["F2FP.F16.E4M3"].as_slice(),
        ),
        ("hopper12verify_head4E", "HMMA.16816.F32.BF16", &[][..]),
        ("hc804downILb1E", "PREEXIT", &[][..]),
        ("hc802upILb0ELb0ELb1E", "ACQBULK", &[][..]),
        ("hc802upILb1ELb0ELb1E", "ACQBULK", &[][..]),
        (
            "hopper10mix_promptILb0E",
            "HGMMA.64x64x16.F32.BF16",
            ["LDGSTS", "STG.E.EF.128", "STG.E.64"].as_slice(),
        ),
        (
            "hopper10mix_promptILb1E",
            "HGMMA.64x64x16.F32.BF16",
            ["LDGSTS", "STG.E.64"].as_slice(),
        ),
        (
            "hopper7experts7groupedILb1ELi32ELb1ELb0ELb0ELb0ELb1E",
            "QGMMA.64x32x32.F32.E4M3.E4M3",
            ["LDGSTS", "SHFL.BFLY"].as_slice(),
        ),
        (
            "hopper7experts7groupedILb0ELi32ELb1ELb0ELb0ELb0ELb1E",
            "QGMMA.64x32x32.F32.E4M3.E4M3",
            ["UTMALDG.2D", "SHFL.BFLY"].as_slice(),
        ),
        (
            "hopper7experts14quant_mid_bf16E",
            "F2FP.SATFINITE.E4M3.F32",
            ["LDG.E.64"].as_slice(),
        ),
        (
            "hopper12route_packedE",
            "F2FP.SATFINITE.E4M3.F32",
            ["SHFL.BFLY"].as_slice(),
        ),
        (
            "hc808mix_rowsILi256ELb0E",
            "STG.E.EF.128",
            ["STG.E.64"].as_slice(),
        ),
        (
            "hopper7experts7groupedILb0ELi96E",
            "QGMMA.64x96x32.F32.E4M3.E4M3",
            panel,
        ),
        (
            "hopper15quarter_productILi32E",
            "QGMMA.64x128x32.F32.E4M3.E4M3",
            quarters,
        ),
        (
            "hopper13slice_productILi48E",
            "QGMMA.64x96x32.F32.E4M3.E4M3",
            &[][..],
        ),
        (
            "hopper13slice_productILi64E",
            "QGMMA.64x128x32.F32.E4M3.E4M3",
            &[][..],
        ),
        (
            "hopper12batch_linearILb1ELi32E",
            "HGMMA.64x32x16.F32.BF16",
            ["LDGSTS"].as_slice(),
        ),
        (
            "hopper12batch_linearILb1ELi16E",
            "HGMMA.64x16x16.F32.BF16",
            ["LDGSTS"].as_slice(),
        ),
        ("hopper11batch_eightILb1E", "HMMA.16816.F32.BF16", &[][..]),
        ("hopper8contract", "HGMMA.64x136x16.F32.BF16", panel),
        (
            "hopper15quarter_productILi8E",
            "QGMMA.64x32x32.F32.E4M3.E4M3",
            quarters,
        ),
        (
            "hopper15quarter_productILi16E",
            "QGMMA.64x64x32.F32.E4M3.E4M3",
            quarters,
        ),
    ] {
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|name| name.contains(symbol))
                && loads.iter().all(|op| f.contains(op))
                && f.contains(product)
        }) {
            return Err(format!("missing {loads:?} and {product} in {symbol}"));
        }
    }
    // The packed-only mixer must not write the unused FP32 residual.
    if code.split("Function :").skip(1).any(|f| {
        f.lines()
            .next()
            .is_some_and(|s| s.contains("hopper10mix_promptILb1E"))
            && (f.contains("STG.E.EF.128") || f.contains("STG.E.128"))
    }) {
        return Err("unexpected FP32 write from BF16-only mix_prompt".into());
    }
    for symbol in [
        "hc804downILb0E",
        "hc804joinE",
        "hopper9quant_vecILi1ELb1E",
        "hopper7experts7verify47gate_upE",
        "hopper11verify_out4E",
    ] {
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(symbol))
                && f.split_once("ACQBULK").is_some_and(|(head, tail)| {
                    !head.contains("PREEXIT") && tail.contains("PREEXIT")
                })
        }) {
            return Err(format!(
                "expected wait before issuing next projection in {symbol}"
            ));
        }
    }
    for symbol in ["hc8012verify_pair4E", "hc805pair1E"] {
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(symbol))
                && f.split_once("ACQBULK").is_some_and(|(before, after)| {
                    before.contains("LDG.E.EF.128")
                        && !before.contains("PREEXIT")
                        && !before.contains(".STRONG.SM")
                        && after.contains("PREEXIT")
                        && after.contains("LDG.E.128.STRONG.SM")
                        && after.contains("HMMA.16816.F32.BF16")
                        && after.matches("SHFL.").count() <= 3
                })
        }) {
            return Err(format!(
                "expected ordered HC pair loads and at most three shuffles in {symbol}"
            ));
        }
    }
    // HC Up may prefetch all weight pairs. Low channels and normalized
    // strands are not valid until the preceding pair reduction is complete.
    for symbol in ["hc8010verify_up4E", "hc808pair_up1E"] {
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(symbol))
                && f.split_once("ACQBULK").is_some_and(|(before, after)| {
                    before.contains("PREEXIT")
                        && before.matches("LDG.E.EF.128").count() == 8
                        && after.contains("HMMA.16816.F32.BF16")
                        && !before.contains(".STRONG.SM")
                        && after.contains("LDG.E.128.STRONG.SM")
                        && after.contains("LDG.E.STRONG.SM")
                })
        }) {
            return Err(format!(
                "expected streaming HC Up weights before the dependency in {symbol}"
            ));
        }
    }
    // Only immutable BF16 weights can be staged before the HC dependency.
    for (symbol, early) in [
        ("hopper15verify_four_qkvILi3EE", 6),
        ("hopper15verify_four_qkvILi4EE", 8),
    ] {
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(symbol))
                && f.split_once("ACQBULK").is_some_and(|(before, after)| {
                    before.matches("LDG.E.NA.LTC128B.128").count() == early
                        && !before.contains("LDG.E.128.STRONG.SM")
                        && after.contains("LDG.E.128.STRONG.SM")
                        && after.contains("LDG.E.NA.LTC128B.128")
                })
        }) {
            return Err(format!(
                "expected streaming BF16 weights and ordered HC loads in {symbol}"
            ));
        }
    }
    if !code.split("Function :").skip(1).any(|f| {
        f.lines()
            .next()
            .is_some_and(|n| n.contains("hopper12verify_head4E"))
            && f.matches("LDG.E.NA.LTC128B.128").count() == 16
            && f.contains("LDG.E.128.STRONG.SM")
    }) {
        return Err("expected streaming BF16 LM head and coherent input reads".into());
    }
    // QSA may stage V or read the gate in parallel with its predecessor,
    // but scores and partition outputs are not valid until the PDL wait.
    for (symbol, pv) in [
        ("sparse809verify_pvILb1EP13__nv_bfloat16Li1ELb0E", true),
        ("sparse809verify_pvILb1EN6hopper7HistoryELi1ELb0E", true),
        ("sparse809verify_pvILb1EP13__nv_bfloat16Li2ELb1E", true),
        ("sparse809verify_pvILb1EN6hopper7HistoryELi2ELb1E", true),
        ("sparse8013verify_merge4E", false),
        ("sparse8010row_merge4E", false),
    ] {
        let data = if pv {
            "LDG.E.128.STRONG.SM"
        } else {
            "LDG.E.STRONG.SM"
        };
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(symbol))
                && f.split_once("ACQBULK").is_some_and(|(before, after)| {
                    before.contains("PREEXIT")
                        && (!pv || before.contains("LDGSTS.E"))
                        && (!symbol.contains("History") || after.contains("F2FP.F16.E4M3"))
                        && !before.contains(".STRONG.SM")
                        && after.contains(data)
                        && after.contains("LDG.E.64.STRONG.SM")
                })
        }) {
            return Err(format!("missing QSA projection dependency in {symbol}"));
        }
    }
    // In single-row GDN only the existing convolution history and recurrent
    // state may be fetched early. Current tokens require the producer wait.
    for (symbol, state) in [
        ("hopper11decode_convE", false),
        ("hopper12decode_stateILi30ELi4E", true),
    ] {
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(symbol))
                && f.split_once("ACQBULK").is_some_and(|(before, after)| {
                    !before.contains("PREEXIT")
                        && after.contains("PREEXIT")
                        && if state {
                            before.contains("LDG.E.EF.128")
                                && !before.contains("LDG.E.128.STRONG.SM")
                                && after.contains("LDG.E.128.STRONG.SM")
                                && after.contains("LDG.E.64.STRONG.SM")
                        } else {
                            before.contains("LDG.E.64") && after.contains("LDG.E.STRONG.SM")
                        }
                })
        }) {
            return Err(format!("missing single-row state dependency in {symbol}"));
        }
    }
    // The linked four-row GDN kernel consumes both QKV projections.
    // The pack can read z while waiting for the recurrent result.
    for (symbol, state) in [
        ("verification6singleILi30ELb1E", true),
        ("hopper13overlap_deltaE", false),
        ("hopper12overlap_gateE", false),
    ] {
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(symbol))
                && f.split_once("ACQBULK").is_some_and(|(before, after)| {
                    if state {
                        before.contains("LDG.E.EF.128")
                            && !before.contains("PREEXIT")
                            && after.contains("PREEXIT")
                    } else {
                        before.contains("PREEXIT")
                            && before.contains("LDG.E.128")
                            && after.contains("LDG.E.128")
                            && (!symbol.contains("overlap_gate")
                                || (!before.contains(".STRONG.SM")
                                    && after.contains("LDG.E.128.STRONG.SM")
                                    && after.contains("F2FP.SATFINITE.E4M3.F32")))
                    }
                })
        }) {
            return Err(format!("missing GDN projection dependency in {symbol}"));
        }
    }
    // The compiler can hoist ordinary const loads across a PDL wait.
    // Both FP32 halves must use ordered reads in the linked HC consumer.
    let consumer = "hc804normILb1ELb0ELi0ELb0ELb1ELb0ELb0ELb1E";
    if !code.split("Function :").skip(1).any(|f| {
        f.lines().next().is_some_and(|n| n.contains(consumer))
            && f.split_once("ACQBULK").is_some_and(|(before, after)| {
                before.contains("PREEXIT")
                    && !before.contains("LDG.E.128.CONSTANT")
                    && after.matches("LDG.E.128.STRONG.SM").count() == 2
            })
    }) {
        return Err("expected both output partials after the HC dependency".into());
    }
    // The native FP8 side projection may issue read-only weight loads
    // early. The preceding HC still owns both live activation views.
    if !code.split("Function :").skip(1).any(|f| {
        f.lines()
            .next()
            .is_some_and(|n| n.contains("hc808row_sideE"))
            && !f.contains("LDG.E.128.CONSTANT")
            && f.split_once("LDG.E.EF.128")
                .and_then(|(_, body)| body.split_once("ACQBULK"))
                .is_some_and(|(before, after)| {
                    !before.contains("LDG.E.128.STRONG.SM")
                        && after.contains("PREEXIT")
                        && after.contains("LDG.E.128.STRONG.SM")
                })
    }) {
        return Err("expected current HC rows after the side projection wait".into());
    }
    if !code.split("Function :").skip(1).any(|f| {
        f.lines()
            .next()
            .is_some_and(|n| n.contains("hopper13slice_productILi8ELb1E"))
            && f.split_once("ACQBULK").is_some_and(|(before, after)| {
                !before.contains("PREEXIT")
                    && before.contains("LDGSTS")
                    && after.contains("LDGSTS")
                    && after.contains("PREEXIT")
            })
    }) {
        return Err("expected row FP8 input dependency before the GDN signal".into());
    }
    let slices = [8, 16, 32, 48, 64]
        .into_iter()
        .map(|w| format!("hopper13slice_productILi{w}ELb0E"));
    for symbol in slices.chain([
        "hopper7experts7verify44downE".to_owned(),
        "hopper11verify_out4E".to_owned(),
    ]) {
        let load = if symbol == "hopper11verify_out4E" {
            "UTMALDG.3D"
        } else {
            "LDGSTS"
        };
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(&symbol))
                && f.split_once("ACQBULK")
                    .is_some_and(|(before, after)| before.contains(load) && after.contains(load))
        }) {
            return Err(format!(
                "expected separate weight and input loads in {symbol}"
            ));
        }
    }
    for w in [8, 16, 32] {
        let symbol = format!("hopper15quarter_productILi{w}E");
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(&symbol))
                && f.split_once("ACQBULK").is_some_and(|(before, after)| {
                    before.contains("UTMALDG.4D")
                        && !before.contains("UTMALDG.3D")
                        && after.contains("UTMALDG.3D")
                })
        }) {
            return Err(format!("missing activation dependency in {symbol}"));
        }
    }
    Ok(())
}
