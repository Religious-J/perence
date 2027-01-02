use super::*;

#[test]
fn official_full_schema_rejects_missing_or_requantized_weights() {
    let expected = official_schema().unwrap();
    assert_eq!(expected.len(), 1228);
    assert_eq!(
        expected.values().filter(|(k, _)| *k == Kind::BF16).count(),
        1225
    );
    assert_eq!(expected.keys().filter(|k| projection(k)).count(), 251);
    let mut tensors = Tensors::new();
    let mut end = 0usize;
    let mut add = |name: String, kind, shape: Vec<usize>| {
        let bytes = byte_size(&shape, kind).unwrap();
        let offset = end.next_multiple_of(if name == PLE_TABLE { 4096 } else { 256 });
        tensors.insert(
            name,
            Tensor {
                offset,
                shape,
                bytes,
                kind,
            },
        );
        end = offset + bytes;
    };
    for (name, (kind, shape)) in expected {
        add(name, kind, shape);
    }
    for layer in 0..40 {
        for (suffix, n, k) in [("gate_up_proj", 1024, 2048), ("down_proj", 2048, 512)] {
            let name = format!("model.language_model.layers.{layer}.mlp.experts.{suffix}");
            add(name.clone(), Kind::E4M3, vec![256, n, k]);
            add(
                format!("{name}.scale"),
                Kind::F32,
                vec![256, n / 128, k / 128],
            );
        }
    }
    add(PLE_TABLE.into(), Kind::E4M3, vec![160003584, 128]);
    let check = |tensors: &Tensors| validate(Format::Fp8, tensors, end, Layout::Official);
    check(&tensors).unwrap();
    assert!(validate(Format::Fp8, &tensors, end, Layout::MoeBf16).is_err());
    for name in [
        "lm_head.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.visual.merger.linear_fc2.weight",
        PLE_SCALE,
    ] {
        let mut t = tensors.remove(name).unwrap();
        assert!(check(&tensors).is_err());
        t.kind = Kind::E4M3;
        t.bytes /= 2;
        tensors.insert(name.into(), t);
        assert!(check(&tensors).is_err());
        let t = tensors.get_mut(name).unwrap();
        t.kind = Kind::BF16;
        t.bytes *= 2;
    }
    check(&tensors).unwrap();
    tensors.get_mut("lm_head.weight").unwrap().shape.reverse();
    assert!(check(&tensors).is_err());
}
