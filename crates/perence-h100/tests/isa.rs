#[path = "../sm90.rs"]
mod sm90;

const CODE: &str = "arch = sm_90a
/*0100*/ QGMMA.64x8x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
Function : _ZN6hopper15quarter_productILi8EEEv
/*0102*/ UTMALDG.4D [UR8], [UR12] ;
/*00f1*/ ACQBULK ;
/*0101*/ UTMALDG.3D [UR8], [UR12] ;
/*0103*/ QGMMA.64x32x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
Function : _ZN6hopper15quarter_productILi16EEEv
/*0105*/ UTMALDG.4D [UR8], [UR12] ;
/*00f4*/ ACQBULK ;
/*0104*/ UTMALDG.3D [UR8], [UR12] ;
/*0110*/ QGMMA.64x64x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
Function : _ZN6hopper15quarter_productILi32EEEv
/*01c0*/ UTMALDG.4D [UR8], [UR12] ;
/*01c1*/ ACQBULK ;
/*01c2*/ UTMALDG.3D [UR8], [UR12] ;
/*0118*/ QGMMA.64x128x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
/*0120*/ F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R1, R2, R3, RZ ;
/*0130*/ HMMA.16816.F32.BF16 R4, R8, R12, R4 ;
/*0138*/ HGMMA.64x64x16.F32.BF16 R24, R56, gdesc[UR4], RZ, !UPT ;
Function : _ZN6hopper8contract
/*0139*/ HGMMA.64x136x16.F32.BF16 R20, gdesc[UR4], gdesc[UR6], R20 ;
/*013a*/ UTMALDG.2D [UR8], [UR12] ;
Function : _ZN6hopper12batch_linearILb1ELi32E
/*0490*/ LDGSTS.E.64 R8 ;
/*0491*/ HGMMA.64x32x16.F32.BF16 R0 ;
Function : _ZN6hopper12batch_linearILb1ELi16E
/*0492*/ LDGSTS.E.64 R8 ;
/*0493*/ HGMMA.64x16x16.F32.BF16 R0 ;
Function : _ZN6hopper11batch_eightILb1E
/*0494*/ HMMA.16816.F32.BF16 R0 ;
Function : _ZN6hopper7experts7groupedILb0ELi96ELb0ELb0ELb0ELb0ELb0EEEv
/*013b*/ QGMMA.64x96x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
/*013c*/ UTMALDG.2D [UR8], [UR12] ;
/*0140*/ LDGSTS.E.BYPASS.128 [R5], desc[UR6][R20.64] ;
Function : _ZN6hopper10mix_promptILb0EEEv
/*0141*/ HGMMA.64x64x16.F32.BF16 R0 ;
/*0142*/ LDGSTS.E.BYPASS.128 [R5], desc[UR6][R20.64] ;
/*0143*/ STG.E.EF.128 desc[UR6][R26.64], R4 ;
/*0144*/ STG.E.64 desc[UR6][R22.64], R8 ;
Function : _ZN6hopper10mix_promptILb1EEEv
/*0145*/ HGMMA.64x64x16.F32.BF16 R0 ;
/*0146*/ LDGSTS.E.BYPASS.128 [R5], desc[UR6][R20.64] ;
/*0147*/ STG.E.64 desc[UR6][R22.64], R8 ;
Function : _ZN6hopper7experts7groupedILb1ELi32ELb1ELb0ELb0ELb0ELb1EEEv
/*a101*/ QGMMA.64x32x32.F32.E4M3.E4M3 R0 ;
/*a102*/ SHFL.BFLY R8 ;
/*a103*/ LDGSTS.E.BYPASS.128 [R5], desc[UR6][R20.64] ;
Function : _ZN6hopper7experts7groupedILb0ELi32ELb1ELb0ELb0ELb0ELb1EEEv
/*a104*/ QGMMA.64x32x32.F32.E4M3.E4M3 R0 ;
/*a105*/ SHFL.BFLY R8 ;
/*a106*/ UTMALDG.2D [UR8], [UR12] ;
Function : _ZN6hopper7experts14quant_mid_bf16E
/*a107*/ LDG.E.64 R0 ;
/*a108*/ F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R8, R9, R8, RZ ;
Function : _ZN6hopper12route_packedE
/*a109*/ SHFL.BFLY R8 ;
/*a110*/ F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R8, R9, R8, RZ ;
Function : _ZN4hc808mix_rowsILi256ELb0EEE
/*0148*/ STG.E.EF.128 desc[UR6][R26.64], R4 ;
/*0150*/ STG.E.64 desc[UR6][R22.64], R8 ;
Function : _ZN4hc804downILb0EEEv
/*0156*/ ACQBULK ;
/*0158*/ PREEXIT ;
Function : _ZN4hc804downILb1EEEv
/*0160*/ PREEXIT ;
Function : _ZN4hc804joinE
/*0168*/ ACQBULK ;
/*0170*/ PREEXIT ;
Function : _ZN4hc802upILb0ELb0ELb1EEEv
/*0178*/ ACQBULK ;
Function : _ZN4hc802upILb1ELb0ELb1EEEv
/*0180*/ ACQBULK ;
Function : _ZN6hopper13slice_productILi8ELb0E
/*0190*/ LDGSTS.E.BYPASS.128 ;
/*0191*/ ACQBULK ;
/*0192*/ LDGSTS.E.BYPASS.128 ;
Function : _ZN6hopper13slice_productILi16ELb0E
/*0193*/ LDGSTS.E.BYPASS.128 ;
/*0194*/ ACQBULK ;
/*0195*/ LDGSTS.E.BYPASS.128 ;
Function : _ZN6hopper13slice_productILi32ELb0E
/*0196*/ LDGSTS.E.BYPASS.128 ;
/*0197*/ ACQBULK ;
/*0198*/ LDGSTS.E.BYPASS.128 ;
Function : _ZN6hopper13slice_productILi48ELb0E
/*01d0*/ LDGSTS.E.BYPASS.128 ;
/*01d1*/ ACQBULK ;
/*01d2*/ LDGSTS.E.BYPASS.128 ;
/*01d3*/ QGMMA.64x96x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
Function : _ZN6hopper13slice_productILi64ELb0E
/*01d4*/ LDGSTS.E.BYPASS.128 ;
/*01d5*/ ACQBULK ;
/*01d6*/ LDGSTS.E.BYPASS.128 ;
/*01d7*/ QGMMA.64x128x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
Function : _ZN6hopper9quant_vecILi2E
/*01a0*/ PREEXIT ;
Function : _ZN6hopper9quant_vecILi4E
/*01a1*/ PREEXIT ;
Function : _ZN6hopper10gate_quantE
/*01a2*/ PREEXIT ;
Function : _ZN4hc8010side_quantILb0ELi1E
/*01a3*/ PREEXIT ;
Function : _ZN4hc8010side_quantILb1ELi1E
/*01a4*/ PREEXIT ;
Function : _ZN4hc8010side_quantILb1ELi2E
/*01a5*/ PREEXIT ;
Function : _ZN6hopper7experts7groupedILb1ELi8EEE
/*01b0*/ PREEXIT ;
Function : _ZN6hopper7experts7groupedILb1ELi16EEE
/*01b1*/ PREEXIT ;
Function : _ZN6hopper9quant_vecILi1ELb1EEE
/*01b2*/ ACQBULK ;
/*01b3*/ PREEXIT ;
Function : _ZN6hopper7experts7groupedILb0ELi8EEE
/*01b4*/ ACQBULK ;
Function : _ZN6hopper7experts7groupedILb0ELi16EEE
/*01b5*/ ACQBULK ;
Function : _ZN4hc804normILb0ELb0ELi0ELb0EEEv
/*01f0*/ PREEXIT ;
Function : _ZN4hc804normILb1ELb0ELi0ELb0ELb0ELb0ELb0ELb0EEEv
/*01f1*/ PREEXIT ;
Function : _ZN4hc804normILb1ELb0ELi1ELb0EEEv
/*01f2*/ PREEXIT ;
Function : _ZN6hopper12verify_head4E
/*0230*/ HMMA.16816.F32.BF16 ;
/*0300*/ LDG.E.NA.LTC128B.128 ;
/*0301*/ LDG.E.NA.LTC128B.128 ;
/*0302*/ LDG.E.NA.LTC128B.128 ;
/*0303*/ LDG.E.NA.LTC128B.128 ;
/*0304*/ LDG.E.NA.LTC128B.128 ;
/*0305*/ LDG.E.NA.LTC128B.128 ;
/*0306*/ LDG.E.NA.LTC128B.128 ;
/*0307*/ LDG.E.NA.LTC128B.128 ;
/*0308*/ LDG.E.NA.LTC128B.128 ;
/*0309*/ LDG.E.NA.LTC128B.128 ;
/*030a*/ LDG.E.NA.LTC128B.128 ;
/*030b*/ LDG.E.NA.LTC128B.128 ;
/*030c*/ LDG.E.NA.LTC128B.128 ;
/*030d*/ LDG.E.NA.LTC128B.128 ;
/*030e*/ LDG.E.NA.LTC128B.128 ;
/*030f*/ LDG.E.NA.LTC128B.128 ;
/*0310*/ LDG.E.128.STRONG.SM ;
Function : _ZN6hopper15verify_four_qkvILi3EE
/*0240*/ PREEXIT ;
/*0243*/ LDG.E.NA.LTC128B.128 ;
/*0244*/ LDG.E.NA.LTC128B.128 ;
/*0245*/ LDG.E.NA.LTC128B.128 ;
/*0246*/ LDG.E.NA.LTC128B.128 ;
/*0247*/ LDG.E.NA.LTC128B.128 ;
/*0248*/ LDG.E.NA.LTC128B.128 ;
/*0241*/ ACQBULK ;
/*0249*/ LDG.E.128.STRONG.SM ;
/*024a*/ LDG.E.NA.LTC128B.128 ;
/*0242*/ HMMA.16816.F32.BF16 ;
Function : _ZN6hopper15verify_four_qkvILi4EE
/*0250*/ PREEXIT ;
/*0320*/ LDG.E.NA.LTC128B.128 ;
/*0321*/ LDG.E.NA.LTC128B.128 ;
/*0322*/ LDG.E.NA.LTC128B.128 ;
/*0323*/ LDG.E.NA.LTC128B.128 ;
/*0324*/ LDG.E.NA.LTC128B.128 ;
/*0325*/ LDG.E.NA.LTC128B.128 ;
/*0326*/ LDG.E.NA.LTC128B.128 ;
/*0327*/ LDG.E.NA.LTC128B.128 ;
/*0251*/ ACQBULK ;
/*0328*/ LDG.E.128.STRONG.SM ;
/*0329*/ LDG.E.NA.LTC128B.128 ;
/*0252*/ HMMA.16816.F32.BF16 ;
Function : _ZN12verification6singleILi30ELb1EEEv
/*0253*/ LDG.E.EF.128 R16 ;
/*0254*/ ACQBULK ;
/*0255*/ PREEXIT ;
Function : _ZN6hopper13overlap_deltaE
/*0256*/ PREEXIT ;
/*0257*/ LDG.E.128 R12 ;
/*0258*/ ACQBULK ;
/*0259*/ LDG.E.128 R4 ;
Function : _ZN6hopper12overlap_gateE
/*04c0*/ PREEXIT ;
/*04c1*/ LDG.E.128 R12 ;
/*04c2*/ ACQBULK ;
/*04c3*/ LDG.E.128.STRONG.SM R4 ;
/*04c4*/ F2FP.SATFINITE.E4M3.F32 R4 ;
Function : _ZN6hopper11verify_out4E
/*0260*/ UTMALDG.3D [UR24], [UR4] ;
/*0261*/ ACQBULK ;
/*0262*/ UTMALDG.3D [UR16], [UR6] ;
/*0265*/ SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR25], R4 ;
/*0263*/ HGMMA.64x8x16.F32.BF16 ;
/*0264*/ PREEXIT ;
Function : _ZN4hc804normILb1ELb0ELi0ELb0ELb1ELb0ELb0ELb1EEEv
/*0270*/ PREEXIT ;
/*0271*/ LDG.E.128 R4 ;
/*0272*/ ACQBULK ;
/*0273*/ LDG.E.128.STRONG.SM R8 ;
/*0274*/ LDG.E.128.STRONG.SM R12 ;
Function : _ZN8sparse809verify_qkILb1EP13__nv_bfloat16Lb0EEEv
/*02d0*/ PREEXIT ;
Function : _ZN8sparse809verify_pvILb1EP13__nv_bfloat16Li1ELb0EEEv
/*02d1*/ LDGSTS.E.BYPASS.128 ;
/*02d2*/ PREEXIT ;
/*02d3*/ ACQBULK ;
/*02d4*/ LDG.E.128.STRONG.SM ;
/*02d5*/ LDG.E.64.STRONG.SM ;
Function : _ZN8sparse809verify_qkILb1EN6hopper7HistoryELb0EEEv
/*04a0*/ PREEXIT ;
/*04a1*/ F2FP.F16.E4M3.UNPACK_B ;
Function : _ZN8sparse809verify_pvILb1EN6hopper7HistoryELi1ELb0EEEv
/*04b1*/ LDGSTS.E.BYPASS.128 ;
/*04b2*/ PREEXIT ;
/*04b3*/ ACQBULK ;
/*04b4*/ LDG.E.128.STRONG.SM ;
/*04b5*/ LDG.E.64.STRONG.SM ;
/*04b6*/ F2FP.F16.E4M3.UNPACK_B ;
Function : _ZN8sparse809verify_qkILb1EP13__nv_bfloat16Lb1EEEv
/*05d0*/ PREEXIT ;
Function : _ZN8sparse809verify_pvILb1EP13__nv_bfloat16Li2ELb1EEEv
/*05d1*/ LDGSTS.E.BYPASS.128 ;
/*05d2*/ PREEXIT ;
/*05d3*/ ACQBULK ;
/*05d4*/ LDG.E.128.STRONG.SM ;
/*05d5*/ LDG.E.64.STRONG.SM ;
Function : _ZN8sparse809verify_qkILb1EN6hopper7HistoryELb1EEEv
/*06a0*/ PREEXIT ;
/*06a1*/ F2FP.F16.E4M3.UNPACK_B ;
Function : _ZN8sparse809verify_pvILb1EN6hopper7HistoryELi2ELb1EEEv
/*06b1*/ LDGSTS.E.BYPASS.128 ;
/*06b2*/ PREEXIT ;
/*06b3*/ ACQBULK ;
/*06b4*/ LDG.E.128.STRONG.SM ;
/*06b5*/ LDG.E.64.STRONG.SM ;
/*06b6*/ F2FP.F16.E4M3.UNPACK_B ;
Function : _ZN8sparse8013verify_merge4E
/*02e1*/ PREEXIT ;
/*02e2*/ ACQBULK ;
/*02e3*/ LDG.E.STRONG.SM ;
/*02e4*/ LDG.E.64.STRONG.SM ;
Function : _ZN8sparse8010row_merge4E
/*02f1*/ PREEXIT ;
/*02f2*/ ACQBULK ;
/*02f3*/ LDG.E.STRONG.SM ;
/*02f4*/ LDG.E.64.STRONG.SM ;
Function : _ZN4hc805pair1E
/*c100*/ LDG.E.EF.128 ;
/*c101*/ ACQBULK ;
/*c102*/ PREEXIT ;
/*c103*/ LDG.E.128.STRONG.SM ;
/*c104*/ HMMA.16816.F32.BF16 ;
Function : _ZN4hc808pair_up1E
/*c110*/ PREEXIT ;
/*c111*/ LDG.E.EF.128 ;
/*c112*/ LDG.E.EF.128 ;
/*c113*/ LDG.E.EF.128 ;
/*c114*/ LDG.E.EF.128 ;
/*c115*/ LDG.E.EF.128 ;
/*c116*/ LDG.E.EF.128 ;
/*c117*/ LDG.E.EF.128 ;
/*c118*/ LDG.E.EF.128 ;
/*c119*/ ACQBULK ;
/*c120*/ LDG.E.128.STRONG.SM ;
/*c121*/ LDG.E.STRONG.SM ;
/*c122*/ HMMA.16816.F32.BF16 ;
Function : _ZN6hopper11decode_convE
/*d100*/ LDG.E.64 ;
/*d101*/ ACQBULK ;
/*d102*/ PREEXIT ;
/*d103*/ LDG.E.STRONG.SM ;
Function : _ZN6hopper12decode_stateILi30ELi4E
/*d110*/ LDG.E.EF.128 ;
/*d111*/ ACQBULK ;
/*d112*/ PREEXIT ;
/*d113*/ LDG.E.128.STRONG.SM ;
/*d114*/ LDG.E.64.STRONG.SM ;
Function : _ZN6hopper7experts8row_warpILb1E
/*e100*/ LDGSTS.E.BYPASS.128 ;
/*e101*/ QGMMA.64x8x32.F32.E4M3.E4M3 ;
/*e102*/ PREEXIT ;
Function : _ZN6hopper7experts8row_warpILb0E
/*e110*/ LDGSTS.E.BYPASS.128 ;
/*e111*/ ACQBULK ;
/*e112*/ QGMMA.64x8x32.F32.E4M3.E4M3 ;
Function : _ZN4hc8012verify_pair4E
/*0290*/ LDG.E.EF.128 ;
/*0291*/ ACQBULK ;
/*0292*/ PREEXIT ;
/*0293*/ LDG.E.128.STRONG.SM ;
/*0294*/ HMMA.16816.F32.BF16 ;
/*0295*/ SHFL.IDX ;
/*0296*/ SHFL.IDX ;
/*0297*/ SHFL.IDX ;
Function : _ZN4hc8010verify_up4E
/*0280*/ PREEXIT ;
/*0340*/ LDG.E.EF.128 ;
/*0341*/ LDG.E.EF.128 ;
/*0342*/ LDG.E.EF.128 ;
/*0343*/ LDG.E.EF.128 ;
/*0344*/ LDG.E.EF.128 ;
/*0345*/ LDG.E.EF.128 ;
/*0346*/ LDG.E.EF.128 ;
/*0347*/ LDG.E.EF.128 ;
/*0281*/ ACQBULK ;
/*0348*/ LDG.E.128.STRONG.SM ;
/*0349*/ LDG.E.STRONG.SM ;
/*0282*/ HMMA.16816.F32.BF16 ;
Function : _ZN4hc808row_sideE
/*0410*/ ACQBULK ;
/*0411*/ PREEXIT ;
/*0412*/ LDG.E.128.STRONG.GPU ;
/*0413*/ LDG.E.EF.128 ;
/*0414*/ ACQBULK ;
/*0415*/ PREEXIT ;
/*0416*/ LDG.E.128.STRONG.SM ;
/*0417*/ HMMA.16816.F32.BF16 ;
Function : _ZN6hopper13slice_productILi8ELb1E
/*0420*/ LDGSTS.E.BYPASS.128 ;
/*0421*/ ACQBULK ;
/*0422*/ LDGSTS.E.BYPASS.128 ;
/*0423*/ PREEXIT ;
/*0424*/ QGMMA.64x16x32.F32.E4M3.E4M3 ;
Function : _ZN6hopper7experts7verify47gate_upE
/*02a0*/ ACQBULK ;
/*02a1*/ PREEXIT ;
/*02a2*/ LDGSTS.E.BYPASS.128 ;
/*02a3*/ QGMMA.64x8x32.F32.E4M3.E4M3 ;
Function : _ZN6hopper7experts7verify412quant_sharedE
/*02b0*/ PREEXIT ;
/*02b1*/ ACQBULK ;
/*02b2*/ F2FP.SATFINITE.E4M3.F32.PACK_AB ;
/*02b3*/ HMMA.16816.F32.BF16 ;
Function : _ZN6hopper7experts7verify44downE
/*02c0*/ LDGSTS.E.BYPASS.128 ;
/*02c1*/ ACQBULK ;
/*02c2*/ LDGSTS.E.BYPASS.128 ;
/*02c3*/ QGMMA.64x8x32.F32.E4M3.E4M3 ;";
const REPORT: &str = "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads";

#[test]
fn batch_projection_uses_bf16_math_and_async_loads_for_warp_groups() {
    sm90::verify(CODE, REPORT).unwrap();
    for op in [
        "/*0490*/ LDGSTS",
        "/*0491*/ HGMMA.64x32x16.F32.BF16",
        "/*0492*/ LDGSTS",
        "/*0493*/ HGMMA.64x16x16.F32.BF16",
        "/*0494*/ HMMA.16816.F32.BF16",
    ] {
        assert!(sm90::verify(&CODE.replace(op, ""), REPORT).is_err(), "{op}");
    }
}

#[test]
fn row_fp8_waits_for_hc_and_publishes_the_activations_to_gdn_in_order() {
    sm90::verify(CODE, REPORT).unwrap();
    for op in [
        "/*0413*/ LDG.E.EF.128",
        "/*0414*/ ACQBULK",
        "/*0415*/ PREEXIT",
        "/*0416*/ LDG.E.128.STRONG.SM",
        "/*0420*/ LDGSTS.E.BYPASS.128",
        "/*0421*/ ACQBULK",
        "/*0422*/ LDGSTS.E.BYPASS.128",
        "/*0423*/ PREEXIT",
    ] {
        assert!(sm90::verify(&CODE.replace(op, ""), REPORT).is_err(), "{op}");
    }
    let early = CODE.replace("/*0423*/ PREEXIT ;", "").replace(
        "/*0421*/ ACQBULK ;",
        "/*0423*/ PREEXIT ;\n/*0421*/ ACQBULK ;",
    );
    assert!(sm90::verify(&early, REPORT).is_err());
}

#[test]
fn four_row_head_keeps_bf16_weights_and_fp32_accumulation() {
    let no_head = CODE.replace("/*0230*/ HMMA.16816.F32.BF16", "/*0230*/ FFMA");
    assert!(sm90::verify(&no_head, REPORT).is_err());
}

#[test]
fn state_loads_overlap_qkv_and_the_output_pack_waits_for_recurrence() {
    sm90::verify(CODE, REPORT).unwrap();
    for label in ["0253", "0254", "0255", "0256", "0257", "0258", "0259"] {
        let changed = CODE
            .lines()
            .filter(|line| !line.contains(label))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&changed, REPORT).is_err(), "{label}");
    }
    let early = CODE.replace("ACQBULK ;\n/*0255*/ PREEXIT", "PREEXIT ;\n/*0255*/ ACQBULK");
    assert!(sm90::verify(&early, REPORT).is_err());
    let late = CODE.replace(
        "LDG.E.EF.128 R16 ;\n/*0254*/ ACQBULK",
        "ACQBULK ;\n/*0254*/ LDG.E.EF.128 R16",
    );
    assert!(sm90::verify(&late, REPORT).is_err());
}

#[test]
fn output_chain_reads_both_fp32_parts_only_after_the_wait() {
    sm90::verify(CODE, REPORT).unwrap();
    for label in ["0264", "0270", "0272", "0273", "0274"] {
        let changed = CODE
            .lines()
            .filter(|line| !line.contains(label))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&changed, REPORT).is_err(), "{label}");
    }
    // A plain const vector read used to move above the dependency.
    let early = CODE.replace(
        "ACQBULK ;\n/*0273*/ LDG.E.128.STRONG.SM R8 ;",
        "LDG.E.128.CONSTANT R8 ;\n/*0273*/ ACQBULK ;",
    );
    assert!(sm90::verify(&early, REPORT).is_err());
    let stale = CODE.replace("LDG.E.128.STRONG.SM R12", "LDG.E.128.CONSTANT R12");
    assert!(sm90::verify(&stale, REPORT).is_err());
    let signal = CODE.replace("/*0264*/ PREEXIT ;", "").replace(
        "/*0261*/ ACQBULK ;",
        "/*0264*/ PREEXIT ;\n/*0261*/ ACQBULK ;",
    );
    assert!(sm90::verify(&signal, REPORT).is_err());
}

#[test]
fn four_row_output_loads_bf16_weights_before_waiting_for_activations() {
    sm90::verify(CODE, REPORT).unwrap();
    let swapped = CODE.replace("/*0260*/ UTMALDG.3D", "/*0260*/ LDGSTS.E.BYPASS.128");
    assert!(sm90::verify(&swapped, REPORT).is_err());
    for label in ["0260", "0261", "0262", "0263", "0265"] {
        let changed = CODE
            .lines()
            .filter(|line| !line.contains(label))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&changed, REPORT).is_err(), "{label}");
    }
}

#[test]
fn gdn_streams_three_weight_pairs_before_consuming_hc() {
    sm90::verify(CODE, REPORT).unwrap();
    for label in [
        "0243", "0244", "0245", "0246", "0247", "0248", "0249", "024a",
    ] {
        let changed = CODE
            .lines()
            .filter(|s| !s.contains(label))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&changed, REPORT).is_err(), "{label}");
    }
    let early = CODE.replace(
        "/*0241*/ ACQBULK",
        "LDG.E.128.STRONG.SM ;\n/*0241*/ ACQBULK",
    );
    assert!(sm90::verify(&early, REPORT).is_err());
    for key in ["ILi3EE", "ILi4EE"] {
        let bad = CODE.replace(&format!("verify_four_qkv{key}"), "verify_four_qkvILi2EE");
        assert!(sm90::verify(&bad, REPORT).is_err());
    }
}

#[test]
fn qsa_and_lm_head_stream_weight_lines_and_keep_coherent_activation_reads() {
    sm90::verify(CODE, REPORT).unwrap();
    for offset in (0x300..=0x310).chain(0x320..=0x329) {
        let marker = format!("/*{offset:04x}*/");
        let changed = CODE
            .lines()
            .filter(|line| !line.contains(&marker))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&changed, REPORT).is_err(), "{marker}");
    }
    let early = CODE.replace(
        "/*0251*/ ACQBULK",
        "LDG.E.128.STRONG.SM ;\n/*0251*/ ACQBULK",
    );
    assert!(sm90::verify(&early, REPORT).is_err());
}

#[test]
fn qsa_reads_scores_and_partial_outputs_only_after_their_producers() {
    sm90::verify(CODE, REPORT).unwrap();
    for label in [
        "02d0", "02d1", "02d2", "02d3", "02d4", "02d5", "02e1", "02e2", "02e3", "02e4",
    ] {
        let changed = CODE
            .lines()
            .filter(|line| !line.contains(label))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&changed, REPORT).is_err(), "{label}");
    }
    for (wait, read) in [("02d3", "02d4"), ("02e2", "02e3")] {
        let changed = CODE
            .replace(&format!("/*{wait}*/ ACQBULK ;\n"), "")
            .replace(
                &format!("/*{read}*/"),
                "/*early*/ LDG.E.64.STRONG.SM ;\nACQBULK ;",
            );
        assert!(sm90::verify(&changed, REPORT).is_err(), "{read}");
    }
}

#[test]
fn row_gate_waits_for_recurrent_output_and_converts_to_e4m3() {
    sm90::verify(CODE, REPORT).unwrap();
    for marker in ["04c0", "04c1", "04c2", "04c3", "04c4"] {
        let edited = CODE
            .lines()
            .filter(|line| !line.contains(marker))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&edited, REPORT).is_err(), "{marker}");
    }
    let early = CODE.replace("/*04c2*/", "/*early*/ LDG.E.128.STRONG.SM R4 ;\n/*04c2*/");
    assert!(sm90::verify(&early, REPORT).is_err());
}

#[test]
fn single_row_links_state_and_row_warp_dependencies_cannot_disappear() {
    sm90::verify(CODE, REPORT).unwrap();
    for mark in [
        "c100", "c101", "c102", "c103", "c104", "c110", "c118", "c119", "c120", "c121", "c122",
        "d100", "d101", "d102", "d103", "d110", "d111", "d112", "d113", "d114", "e100", "e101",
        "e102", "e110", "e111", "e112",
    ] {
        let changed = CODE
            .lines()
            .filter(|s| !s.contains(&format!("/*{mark}*/")))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&changed, REPORT).is_err(), "{mark}");
    }
    for mark in ["c101", "c119", "d111"] {
        let early = CODE.replace(
            &format!("/*{mark}*/ ACQBULK"),
            "LDG.E.128.STRONG.SM ;\nACQBULK",
        );
        assert!(sm90::verify(&early, REPORT).is_err(), "{mark}");
    }
}

#[test]
fn paired_hc_down_prefetches_weights_then_waits_for_activations() {
    sm90::verify(CODE, REPORT).unwrap();
    for label in ["0290", "0291", "0292", "0293", "0294"] {
        let changed = CODE
            .lines()
            .filter(|line| !line.contains(label))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&changed, REPORT).is_err(), "{label}");
    }
    let redundant = CODE.replace("/*0297*/", "SHFL.IDX ;\n/*0297*/");
    assert!(sm90::verify(&redundant, REPORT).is_err());
    let early = CODE.replace("ACQBULK ;\n/*0292*/ PREEXIT", "PREEXIT ;\n/*0292*/ ACQBULK");
    assert!(sm90::verify(&early, REPORT).is_err());
}

#[test]
fn four_row_hc_up_prefetches_weight_pairs_before_consuming_the_low_channels() {
    sm90::verify(CODE, REPORT).unwrap();
    for i in 0..10 {
        let mark = format!("/*034{i}*/");
        let changed = CODE
            .lines()
            .filter(|s| !s.contains(&mark))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&changed, REPORT).is_err(), "{mark}");
    }
    for op in ["LDG.E.128.STRONG.SM", "LDG.E.STRONG.SM"] {
        let early = CODE.replace("/*0281*/ ACQBULK", &format!("{op} ;\n/*0281*/ ACQBULK"));
        assert!(sm90::verify(&early, REPORT).is_err());
    }
}

#[test]
fn four_row_links_and_qkv_keep_bf16_products_and_programmatic_launch() {
    for label in [
        "0240", "0241", "0242", "0250", "0251", "0252", "0280", "0281", "0282",
    ] {
        let changed = CODE
            .lines()
            .filter(|line| !line.contains(label))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&changed, REPORT).is_err(), "{label}");
    }
}

#[test]
fn verifier_keeps_native_fp8_and_orders_the_weight_and_activation_loads() {
    sm90::verify(CODE, REPORT).unwrap();
    for op in [
        "02a0", "02a1", "02a2", "02a3", "02b0", "02b1", "02b2", "02b3", "02c0", "02c1", "02c2",
        "02c3",
    ] {
        let tag = format!("/*{op}*/");
        let code = CODE
            .lines()
            .filter(|line| !line.contains(&tag))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&code, REPORT).is_err(), "{op}");
    }
    let early = CODE.replace("ACQBULK ;\n/*02a1*/ PREEXIT", "PREEXIT ;\n/*02a1*/ ACQBULK");
    assert!(sm90::verify(&early, REPORT).is_err());
}

#[test]
fn requires_native_fp8_for_both_large_and_small_expert_tiles() {
    sm90::verify(CODE, REPORT).unwrap();
    for name in [
        "sm_90a",
        "64x8x32",
        "64x64x32",
        "64x128x32",
        "E4M3",
        "BF16",
        "HGMMA.",
        "UTMALDG.",
        "LDGSTS.",
        "F2FP.",
    ] {
        assert!(
            sm90::verify(&CODE.replace(name, "absent"), REPORT).is_err(),
            "{name}"
        );
    }
}

#[test]
fn rejects_local_memory_even_in_predicated_code_and_reports_failures() {
    for op in ["LDL", "STL.128", "LDL.64", "STL"] {
        let code = format!("{CODE}\n/*ffa0*/ @!P2 {op} R4, [R1+0x50] ;");
        assert!(sm90::verify(&code, REPORT).is_err());
    }
    for report in [
        "",
        "0 bytes spill stores",
        "16 bytes spill loads, 0 bytes spill stores",
        "4 bytes spill stores, 0 bytes spill loads",
    ] {
        assert!(sm90::verify(CODE, report).is_err());
    }
    assert!(sm90::verify(&format!("{CODE}\narch = sm_80"), REPORT).is_err());
}

#[test]
fn requires_two_dimensional_tensor_loads_inside_the_expert_product() {
    let split = CODE.replace("/*013c*/", "Function : dense\n/*013c*/");
    assert!(sm90::verify(&split, REPORT).is_err());
    let dense = CODE.replace("hopper7experts", "hopper7project");
    assert!(sm90::verify(&dense, REPORT).is_err());
    assert!(sm90::verify(&CODE.replace("QGMMA.64x96", "HMMA.64x96"), REPORT).is_err());
}

#[test]
fn requires_tensor_loads_inside_long_prompt_compression() {
    let split = CODE.replace("/*013a*/", "Function : dense\n/*013a*/");
    assert!(sm90::verify(&split, REPORT).is_err());
    assert!(sm90::verify(&CODE.replace("hopper8contract", "hopper5other"), REPORT).is_err());
    assert!(sm90::verify(&CODE.replace("64x136x16", "64x8x16"), REPORT).is_err());
}

#[test]
fn requires_both_tensor_loads_in_each_four_part_product() {
    for marker in ["/*0102*/", "/*0103*/", "/*0105*/", "/*0110*/"] {
        let split = CODE.replace(marker, &format!("Function : other\n{marker}"));
        assert!(sm90::verify(&split, REPORT).is_err(), "{marker}");
    }
    for name in [
        "UTMALDG.4D",
        "UTMALDG.3D",
        "hopper15quarter_product",
        "64x32x32",
    ] {
        assert!(
            sm90::verify(&CODE.replace(name, "absent"), REPORT).is_err(),
            "{name}"
        );
    }
}

#[test]
fn wide_h20_mixer_needs_async_loads_and_both_outputs_in_one_gmma_kernel() {
    sm90::verify(CODE, REPORT).unwrap();
    for marker in [
        "0141",
        "0142",
        "0143",
        "0144",
        "hopper10mix_promptILb0E",
        "0145",
        "0146",
        "0147",
        "hopper10mix_promptILb1E",
    ] {
        let missing = CODE
            .lines()
            .filter(|line| !line.contains(marker))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&missing, REPORT).is_err(), "{marker}");
    }
}

#[test]
fn packed_only_prompt_mixer_omits_float_output() {
    sm90::verify(CODE, REPORT).unwrap();
    for op in ["STG.E.128", "STG.E.EF.128"] {
        let extra = CODE.replace("/*0147*/", &format!("{op} R2 ;\n/*0147*/"));
        assert!(sm90::verify(&extra, REPORT).is_err());
    }
}

#[test]
fn packed_experts_keep_bf16_transfers_and_block_fp8_math() {
    sm90::verify(CODE, REPORT).unwrap();
    for marker in [
        "a101", "a102", "a103", "a104", "a105", "a106", "a107", "a108", "a109", "a110",
    ] {
        let missing = CODE
            .lines()
            .filter(|line| !line.contains(marker))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&missing, REPORT).is_err(), "{marker}");
    }
}

#[test]
fn full_hopper_mixer_streams_float_outputs_and_retains_the_packed_copy() {
    for marker in ["STG.E.EF.128", "STG.E.64", "mix_rowsILi256ELb0E"] {
        assert!(sm90::verify(&CODE.replace(marker, "STG.E.128"), REPORT).is_err());
    }
    let split = CODE.replace("/*0148*/", "Function : elsewhere\n/*0148*/");
    assert!(sm90::verify(&split, REPORT).is_err());
}

#[test]
fn hopper_waits_before_reading_dependent_results() {
    for marker in [
        "/*0156*/", "/*01f0*/", "/*01f1*/", "/*01f2*/", "/*0158*/", "/*0160*/", "/*0168*/",
        "/*0170*/", "/*0178*/", "/*0180*/",
    ] {
        let split = CODE.replace(marker, &format!("Function : unrelated\n{marker}"));
        assert!(sm90::verify(&split, REPORT).is_err(), "{marker}");
    }
    let reversed = CODE.replace("ACQBULK ;\n/*0170*/ PREEXIT", "PREEXIT ;\n/*0170*/ ACQBULK");
    assert!(sm90::verify(&reversed, REPORT).is_err());
}

#[test]
fn short_and_indexed_kv_each_need_two_ordered_attention_chains() {
    sm90::verify(CODE, REPORT).unwrap();
    for marker in [
        "02d0", "02d1", "02d2", "02d3", "02d4", "02d5", "04a0", "04a1", "04b1", "04b2", "04b3",
        "04b4", "04b5", "04b6", "05d0", "05d1", "05d2", "05d3", "05d4", "05d5", "06a0", "06a1",
        "06b1", "06b2", "06b3", "06b4", "06b5", "06b6",
    ] {
        let tag = format!("/*{marker}*/");
        let code = CODE
            .lines()
            .filter(|line| !line.starts_with(&tag))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sm90::verify(&code, REPORT).is_err(), "{marker}");
    }
    let early = CODE.replace("/*04b2*/", "/*0000*/ LDG.E.128.STRONG.SM ;\n/*04b2*/");
    assert!(sm90::verify(&early, REPORT).is_err());
}

#[test]
fn row_attention_merge_waits_for_fp32_partitions() {
    sm90::verify(CODE, REPORT).unwrap();
    for instruction in [
        "/*02f1*/ PREEXIT",
        "/*02f2*/ ACQBULK",
        "/*02f3*/ LDG.E.STRONG.SM",
        "/*02f4*/ LDG.E.64.STRONG.SM",
    ] {
        let missing = CODE.replace(instruction, "NOP");
        assert!(sm90::verify(&missing, REPORT).is_err(), "{instruction}");
    }
}

#[test]
fn rejects_early_projection_reads() {
    for marker in [
        "00f1", "00f4", "0190", "0191", "0192", "0193", "0194", "0195", "0196", "0197", "0198",
        "01c0", "01c1", "01c2", "0118", "01d0", "01d1", "01d2", "01d3", "01d4", "01d5", "01d6",
        "01d7", "01a0", "01a1", "01a2", "01a3", "01a4", "01a5",
    ] {
        let tag = format!("/*{marker}*/");
        let lines = CODE.lines().filter(|line| !line.starts_with(&tag));
        assert!(
            sm90::verify(&lines.collect::<Vec<_>>().join("\n"), REPORT).is_err(),
            "{marker}"
        );
    }
    let early = CODE.replace("/*00f1*/", "/*0001*/ UTMALDG.3D ;\n/*00f1*/");
    assert!(sm90::verify(&early, REPORT).is_err());
    let late = CODE.replace(
        "/*0102*/ UTMALDG.4D [UR8], [UR12] ;\n/*00f1*/ ACQBULK ;",
        "/*00f1*/ ACQBULK ;\n/*0102*/ UTMALDG.4D [UR8], [UR12] ;",
    );
    assert!(sm90::verify(&late, REPORT).is_err());
}

#[test]
fn expert_projections_wait_for_the_preceding_stage() {
    for marker in ["01b0", "01b1", "01b2", "01b3", "01b4", "01b5"] {
        let tag = format!("/*{marker}*/");
        let code = CODE.replace(
            &tag,
            &format!(
                "Function : unrelated
{tag}"
            ),
        );
        assert!(sm90::verify(&code, REPORT).is_err(), "{marker}");
    }
    let reversed = CODE.replace(
        "ACQBULK ;
/*01b3*/ PREEXIT",
        "PREEXIT ;
/*01b3*/ ACQBULK",
    );
    assert!(sm90::verify(&reversed, REPORT).is_err());
}
