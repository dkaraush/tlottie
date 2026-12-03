use super::*;
use crate::FitzModifier;
use alloc::format;
use alloc::string::String;
use alloc::vec;

const MINIMAL: &str = r#"{"v":"5.5.2","fr":60,"ip":0,"op":180,"w":512,"h":512,"nm":"t","layers":[]}"#;

fn parse(s: &str) -> Result<Composition> {
  parse_composition(s.as_bytes(), &Limits::default(), &ParseOptions::default())
}

#[test]
fn minimal_composition() {
  let comp = parse(MINIMAL).unwrap();
  assert_eq!(comp.width, 512);
  assert_eq!(comp.height, 512);
  assert_eq!(comp.frame_rate, 60.0);
  assert_eq!(comp.frame_count(), 180);
}

#[test]
fn skips_unknown_fields() {
  let comp = parse(r#"{"junk":{"a":[1,2,{"b":"\" }"}]},"fr":30,"ip":5,"op":65,"w":100,"h":50}"#).unwrap();
  assert_eq!((comp.width, comp.height), (100, 50));
  assert_eq!(comp.frame_count(), 60);
}

#[test]
fn rejects_truncated_input() {
  let bytes = MINIMAL.as_bytes();
  for cut in 1..bytes.len() {
    let sliced = &bytes[..cut];
    assert!(parse_composition(sliced, &Limits::default(), &ParseOptions::default()).is_err(), "accepted truncation at {cut}");
  }
}

#[test]
fn rejects_missing_header_fields() {
  assert!(matches!(parse(r#"{"fr":30,"ip":0,"op":60,"w":100}"#), Err(Error::InvalidLottie { .. })));
}

#[test]
fn rejects_deep_nesting() {
  let mut s = String::from(r#"{"a":"#);
  for _ in 0..1000 {
    s.push('[');
  }
  assert!(matches!(parse(&s), Err(Error::LimitExceeded(Limit::NestingDepth))));
}

#[test]
fn rejects_oversized_dimensions() {
  assert!(matches!(parse(r#"{"fr":30,"ip":0,"op":60,"w":1e9,"h":100}"#), Err(Error::LimitExceeded(Limit::CompositionSize))));
}

#[test]
fn rejects_too_many_solid_layers() {
  let mut layers = String::new();
  for i in 0..=Limits::default().max_solid_layers {
    if i > 0 {
      layers.push(',');
    }
    layers.push_str(&format!(r##"{{"ty":1,"ind":{i},"sw":64,"sh":64,"sc":"#ff0000","ip":0,"op":60,"st":0,"ks":{{}}}}"##));
  }
  let json = format!(r#"{{"fr":30,"ip":0,"op":60,"w":64,"h":64,"layers":[{layers}]}}"#);
  assert!(matches!(parse(&json), Err(Error::LimitExceeded(Limit::SolidLayers))));
}

#[test]
fn rejects_trailing_data() {
  let with_trailer = format!("{MINIMAL}x");
  assert!(matches!(
    parse(&with_trailer),
    Err(Error::Json {
      kind: JsonErrorKind::TrailingData,
      ..
    })
  ));
}

#[test]
fn rejects_non_finite_numbers() {
  assert!(parse(r#"{"fr":1e999,"ip":0,"op":60,"w":10,"h":10}"#).is_err());
}

#[test]
fn parses_shape_layer() {
  let comp = parse(
    r#"{"fr":30,"ip":0,"op":30,"w":100,"h":100,"layers":[
              {"ty":4,"ind":1,"ip":0,"op":30,"st":0,
               "ks":{"o":{"a":0,"k":100},"p":{"a":0,"k":[50,50]},"a":{"a":0,"k":[0,0]},"s":{"a":0,"k":[100,100]},"r":{"a":0,"k":0}},
               "shapes":[{"ty":"gr","it":[
                  {"ty":"sh","ks":{"a":0,"k":{"c":true,"v":[[0,0],[10,0],[10,10]],"i":[[0,0],[0,0],[0,0]],"o":[[0,0],[0,0],[0,0]]}}},
                  {"ty":"fl","c":{"a":0,"k":[1,0,0,1]},"o":{"a":0,"k":100},"r":1},
                  {"ty":"tr","p":{"a":0,"k":[0,0]},"a":{"a":0,"k":[0,0]},"s":{"a":0,"k":[100,100]},"r":{"a":0,"k":0},"o":{"a":0,"k":100}}
               ]}]}
          ]}"#,
  )
  .unwrap();
  assert_eq!(comp.layers.len(), 1);
  let Layer { kind, shapes, .. } = comp.layers.first().unwrap();
  assert_eq!(*kind, LayerKind::Shape);
  assert_eq!(shapes.len(), 1);
  let Some(Shape::Group(g)) = shapes.first() else {
    panic!("expected group");
  };
  assert_eq!(g.shapes.len(), 2); // path + fill; tr became the group transform
  assert!(matches!(g.shapes.first(), Some(Shape::Path(_))));
  assert!(matches!(g.shapes.get(1), Some(Shape::Fill(_))));
  assert!(comp.is_static());
  assert_eq!(comp.frame_count(), 1);
}

#[test]
fn primitive_direction_matches_rlottie_field_order() {
  for ty in ["el", "rc", "sr"] {
    for (fields, reversed) in [
      (format!(r#""d":3,"ty":"{ty}""#), false),
      (format!(r#""ty":"{ty}","d":3"#), true),
      (format!(r#""d":1,"ty":"{ty}""#), false),
      (format!(r#""ty":"{ty}","d":1"#), false),
    ] {
      let json = format!(
        r#"{{"fr":30,"ip":0,"op":30,"w":100,"h":100,"layers":[{{"ty":4,"ip":0,"op":30,"shapes":[{{{fields},"p":{{"k":[50,50]}},"s":{{"k":[10,10]}},"pt":{{"k":5}},"or":{{"k":10}},"ir":{{"k":5}}}}]}}]}}"#
      );
      let comp = parse(&json).unwrap();
      let actual = match &comp.layers[0].shapes[0] {
        Shape::Ellipse(shape) => shape.reversed,
        Shape::Rect(shape) => shape.reversed,
        Shape::Polystar(shape) => shape.reversed,
        _ => panic!("expected primitive"),
      };
      assert_eq!(actual, reversed, "{fields}");
    }
  }
}

#[test]
fn empty_path_tangents_are_corners() {
  let path = r#"{"v":[[0,0],[10,0],[10,10]],"i":[[],[1,2],[]],"o":[[],[],[]],"c":true}"#;
  for json in [String::from(path), format!("[{path}]")] {
    let data = parse_path_value(&mut Cursor::new(json.as_bytes(), 128), &Limits::default()).unwrap();
    assert_eq!(data.in_tangents, vec![Vec2::ZERO, Vec2::new(1.0, 2.0), Vec2::ZERO]);
    assert_eq!(data.out_tangents, vec![Vec2::ZERO; 3]);
  }
}

#[test]
fn empty_tangent_compatibility_preserves_validation() {
  let limits = Limits { max_path_points: 2, max_path_coordinate_abs: 10.0, ..Limits::default() };
  for json in [r#"{"v":[[]]}"#, r#"{"i":[[null]]}"#, r#"{"o":[[0,]]}"#] {
    assert!(parse_path_value(&mut Cursor::new(json.as_bytes(), 128), &limits).is_err());
  }
  assert!(parse_vec2(&mut Cursor::new(b"[]", 128)).is_err());
  for key in ["i", "o"] {
    let json = format!(r#"{{"{key}":[[],[],[]]}}"#);
    assert!(matches!(parse_path_value(&mut Cursor::new(json.as_bytes(), 128), &limits), Err(Error::LimitExceeded(Limit::PathPoints))));
    let json = format!(r#"{{"{key}":[[],[11,0]]}}"#);
    assert!(matches!(parse_path_value(&mut Cursor::new(json.as_bytes(), 128), &limits), Err(Error::LimitExceeded(Limit::PathCoordinate))));
  }
}

#[test]
fn stroke_dash_array_before_type_is_preserved() {
  let comp =
    parse(r#"{"fr":30,"ip":0,"op":30,"w":100,"h":100,"layers":[{"ty":4,"ip":0,"op":30,"shapes":[{"d":[{"n":"d","v":{"k":4}},{"n":"g","v":{"k":2}}],"ty":"st","c":{"k":[1,0,0,1]},"w":{"k":2}}]}]}"#)
      .unwrap();
  let Shape::Stroke(stroke) = &comp.layers[0].shapes[0] else { panic!("expected stroke") };
  assert_eq!(stroke.dashes.len(), 2);
}

#[test]
fn applies_fitz_table_once_during_parse() {
  let json = r#"{"fr":30,"ip":0,"op":30,"w":16,"h":16,
    "fitz":[{"o":16711680,"f3":255}],
    "layers":[{"ty":4,"nm":"Skin","ind":1,"ip":0,"op":30,"ks":{},"shapes":[
      {"ty":"fl","c":{"a":0,"k":[1,0,0,1]},"o":{"a":0,"k":100}}
    ]}]}"#;
  let options = ParseOptions {
    fitz_modifier: FitzModifier::Type3,
    ..ParseOptions::default()
  };
  let comp = parse_composition(json.as_bytes(), &Limits::default(), &options).unwrap();
  let Some(Shape::Fill(fill)) = comp.layers[0].shapes.first() else {
    panic!("expected fill");
  };
  assert_eq!(fill.color.eval(0.0), Color { r: 0.0, g: 0.0, b: 1.0, a: 1.0 });
}

#[test]
fn replaces_exact_source_colors_once_during_parse() {
  let json = r#"{"fr":30,"ip":0,"op":30,"w":16,"h":16,
    "layers":[
      {"ty":4,"nm":"Paints","ind":1,"ip":0,"op":30,"ks":{},"shapes":[
        {"ty":"fl","c":{"a":0,"k":[0.2,0.4,0.6,0.5]},"o":{"a":0,"k":100}},
        {"ty":"st","c":{"a":0,"k":[1,0,0,1]},"o":{"a":0,"k":100},"w":{"a":0,"k":1}},
        {"ty":"gf","s":{"a":0,"k":[0,0]},"e":{"a":0,"k":[16,0]},
         "g":{"p":2,"k":{"a":0,"k":[0,0.2,0.4,0.6,1,1,0,0]}},"o":{"a":0,"k":100},"r":1}
      ]}
    ]}"#;
  let options = ParseOptions {
    source_color_replacements: vec![SourceColorReplacement {
      source_color: 0x7f33_6699,
      target_color: 0x80aa_bbcc,
    }],
    ..ParseOptions::default()
  };
  let comp = parse_composition(json.as_bytes(), &Limits::default(), &options).unwrap();
  let Shape::Fill(fill) = &comp.layers[0].shapes[0] else {
    panic!("expected fill");
  };
  assert_eq!(
    fill.color.eval(0.0),
    Color {
      r: 0xaa as f32 / 255.0,
      g: 0xbb as f32 / 255.0,
      b: 0xcc as f32 / 255.0,
      a: 1.0
    }
  );
  let Shape::Stroke(stroke) = &comp.layers[0].shapes[1] else {
    panic!("expected stroke");
  };
  assert_eq!(stroke.color.eval(0.0), Color { r: 1.0, g: 0.0, b: 0.0, a: 1.0 });
  let Shape::GradientFill(gradient) = &comp.layers[0].shapes[2] else {
    panic!("expected gradient");
  };
  let stops = gradient.stops.eval(0.0);
  assert_eq!(&stops.0[1..4], &[0xaa as f32 / 255.0, 0xbb as f32 / 255.0, 0xcc as f32 / 255.0]);
  assert_eq!(&stops.0[5..8], &[1.0, 0.0, 0.0]);
}

#[test]
fn layer_prefix_color_is_full_argb_and_wins_over_fitz() {
  let json = r#"{"fr":30,"ip":0,"op":30,"w":16,"h":16,
    "fitz":[{"o":16711680,"f3":255}],
    "layers":[
      {"ty":4,"nm":"Accent primary","ind":1,"ip":0,"op":30,"ks":{},"shapes":[
        {"ty":"fl","c":{"a":0,"k":[1,0,0,1]},"o":{"a":0,"k":100}}
      ]},
      {"ty":4,"nm":"Other","ind":2,"ip":0,"op":30,"ks":{},"shapes":[
        {"ty":"fl","c":{"a":0,"k":[1,0,0,1]},"o":{"a":0,"k":100}}
      ]}
    ]}"#;
  let options = ParseOptions {
    fitz_modifier: FitzModifier::Type3,
    layer_color_replacements: vec![LayerColorReplacement {
      layer_name_prefix: "Accent".into(),
      color: 0x8040_80c0,
    }],
    ..ParseOptions::default()
  };
  let comp = parse_composition(json.as_bytes(), &Limits::default(), &options).unwrap();
  assert_eq!(
    comp.layers[0].color_override,
    Some(Color {
      r: 64.0 / 255.0,
      g: 128.0 / 255.0,
      b: 192.0 / 255.0,
      a: 128.0 / 255.0
    })
  );
  let Some(Shape::Fill(other)) = comp.layers[1].shapes.first() else {
    panic!("expected other fill");
  };
  assert_eq!(other.color.eval(0.0), Color { r: 0.0, g: 0.0, b: 1.0, a: 1.0 });
}

#[cfg(feature = "cpu")]
#[test]
fn layer_prefix_color_propagates_through_a_precomp_instance() {
  let json = r##"{"fr":30,"ip":0,"op":30,"w":1,"h":1,
    "assets":[{"id":"asset","layers":[
      {"ty":1,"nm":"shared solid","ind":1,"ip":0,"op":30,"sw":1,"sh":1,"sc":"#ff0000","ks":{}}
    ]}],
    "layers":[{"ty":0,"nm":"Comp 1","ind":1,"ip":0,"op":30,"w":1,"h":1,"refId":"asset","ks":{}}]
  }"##;
  let options = ParseOptions {
    layer_color_replacements: vec![LayerColorReplacement {
      layer_name_prefix: "Comp 1".into(),
      color: 0x8000_ff00,
    }],
    ..ParseOptions::default()
  };
  let comp = parse_composition(json.as_bytes(), &Limits::default(), &options).unwrap();
  let mut renderer = crate::CPURenderer::new(comp);
  let mut pixel = [0u32];
  renderer
    .render(
      0.0,
      &mut pixel,
      1,
      1,
      crate::RenderOptions {
        antialias: false,
        ..crate::RenderOptions::default()
      },
    )
    .unwrap();
  assert_eq!(pixel[0], 0x8000_8000);
}

#[test]
fn empty_prefix_overrides_layers_with_and_without_nm() {
  let json = r#"{"fr":30,"ip":0,"op":30,"w":16,"h":16,"layers":[
    {"ty":4,"nm":"Anything","ind":1,"ip":0,"op":30,"ks":{},"shapes":[]},
    {"ty":4,"ind":2,"ip":0,"op":30,"ks":{},"shapes":[]}
  ]}"#;
  let options = ParseOptions {
    layer_color_replacements: vec![LayerColorReplacement {
      layer_name_prefix: String::new(),
      color: 0xff00_00ff,
    }],
    ..ParseOptions::default()
  };
  let comp = parse_composition(json.as_bytes(), &Limits::default(), &options).unwrap();
  assert!(comp.layers.iter().all(|layer| layer.color_override.is_some()));
}

#[test]
fn parses_round_corners_modifier() {
  let comp = parse(
    r#"{"fr":30,"ip":0,"op":30,"w":100,"h":100,"layers":[
      {"ty":4,"ind":1,"ip":0,"op":30,"st":0,"ks":{},"shapes":[
        {"ty":"gr","it":[
          {"ty":"sh","ks":{"a":0,"k":{"c":true,"v":[[0,0],[20,0],[20,20]],"i":[[0,0],[0,0],[0,0]],"o":[[0,0],[0,0],[0,0]]}}},
          {"ty":"rd","r":{"a":0,"k":4}},
          {"ty":"fl","c":{"a":0,"k":[1,0,0,1]},"o":{"a":0,"k":100},"r":1}
        ]}
      ]}
    ]}"#,
  )
  .unwrap();
  let Some(Shape::Group(group)) = comp.layers[0].shapes.first() else {
    panic!("expected shape group");
  };
  let Some(Shape::RoundCorners(round)) = group.shapes.get(1) else {
    panic!("expected round-corners modifier");
  };
  assert_eq!(round.radius.eval(0.0), 4.0);
}

#[test]
fn parses_animated_position() {
  let comp = parse(
    r#"{"fr":30,"ip":0,"op":30,"w":100,"h":100,"layers":[
              {"ty":4,"ind":1,"ip":0,"op":30,"st":0,
               "ks":{"p":{"a":1,"k":[
                  {"t":0,"s":[0,0],"i":{"x":[0.5],"y":[0.5]},"o":{"x":[0.5],"y":[0.5]}},
                  {"t":30,"s":[100,100]}
               ]}},
               "shapes":[]}
          ]}"#,
  )
  .unwrap();
  let layer = comp.layers.first().unwrap();
  let p0 = layer.transform.position.eval(0.0);
  let p30 = layer.transform.position.eval(30.0);
  assert_eq!((p0.x, p0.y), (0.0, 0.0));
  assert_eq!((p30.x, p30.y), (100.0, 100.0));
  assert!(!comp.is_static());
  assert_eq!(comp.frame_count(), 30);
}

#[test]
fn static_content_with_a_visibility_transition_keeps_declared_frames() {
  let comp = parse(
    r##"{"fr":30,"ip":0,"op":30,"w":16,"h":16,"layers":[
      {"ty":1,"ind":1,"sw":16,"sh":16,"sc":"#ffffff","ip":10,"op":30,"st":0,"ks":{}}
    ]}"##,
  )
  .unwrap();
  assert!(!comp.is_static());
  assert_eq!(comp.frame_count(), 30);
}
#[test]
fn polystar_limit_checks_later_values_and_explicit_ends() {
  for keyframes in [r#"[{"t":0,"s":[5]},{"t":1,"s":[129]}]"#, r#"[{"t":0,"s":[5],"e":[129]},{"t":1,"s":[5]}]"#] {
    let json = alloc::format!(r#"{{"w":64,"h":64,"fr":60,"ip":0,"op":60,"layers":[{{"ty":4,"ip":0,"op":60,"shapes":[{{"ty":"sr","p":{{"k":[32,32]}},"pt":{{"a":1,"k":{keyframes}}}}}]}}]}}"#);
    assert!(matches!(Composition::parse(json.as_bytes(), &Limits::default()), Err(Error::LimitExceeded(Limit::PolystarPoints))));
    assert!(with_limits_check(false, || Composition::parse(json.as_bytes(), &Limits::default())).is_ok());
  }
}

#[test]
fn focal_gradient_limit_checks_fill_and_stroke_timelines() {
  for kind in ["gf", "gs"] {
    for keyframes in [r#"[{"t":0,"s":[0]},{"t":1,"s":[100]}]"#, r#"[{"t":0,"s":[0],"e":[100]},{"t":1,"s":[0]}]"#] {
      let json = alloc::format!(
        r#"{{"w":64,"h":64,"fr":60,"ip":0,"op":60,"layers":[{{"ty":4,"ip":0,"op":60,"shapes":[{{"ty":"{kind}","t":2,"s":{{"k":[0,0]}},"e":{{"k":[64,64]}},"w":{{"k":2}},"g":{{"p":2,"k":{{"k":[0,1,0,0,1,0,0,1]}}}},"h":{{"a":1,"k":{keyframes}}}}}]}}]}}"#
      );
      let limits = Limits {
        max_focal_radial_gradients_per_layer: 0,
        ..Limits::default()
      };
      assert!(matches!(Composition::parse(json.as_bytes(), &limits), Err(Error::LimitExceeded(Limit::FocalRadialGradientsPerLayer))));
      assert!(with_limits_check(false, || Composition::parse(json.as_bytes(), &limits)).is_ok());
    }
  }
}

#[test]
fn inherited_keyframe_heap_budget_is_cumulative_and_preserves_end_values() {
  // A missing start inherits the explicit segment end, then that same value
  // propagates to the next missing start. Check paths and gradient tables.
  for json in [r#"[{"t":0,"s":[1,2],"e":[3,4]},{"t":1},{"t":2}]"#, r#"[{"t":0,"s":[1,2]},{"t":1},{"t":2}]"#] {
    let limits = Limits {
      max_inherited_keyframe_bytes: 16,
      ..Limits::default()
    };
    let mut c = Cursor::new(json.as_bytes(), 128);
    let prop = parse_keyframes(&mut c, &limits, |c| parse_f32_list(c, limits.max_gradient_stop_values, Limit::GradientStopValues)).unwrap();
    let expected = if json.contains("\"e\"") { 3.0 } else { 1.0 };
    assert_eq!(prop.eval(2.0).0[0], expected);
    // A fork and another property share the same composition-wide counter.
    let mut fork = c.fork_at(0);
    assert!(matches!(
      parse_keyframes(&mut fork, &limits, |c| parse_f32_list(c, limits.max_gradient_stop_values, Limit::GradientStopValues)),
      Err(Error::LimitExceeded(Limit::InheritedKeyframeBytes))
    ));
    let limits = Limits {
      max_inherited_keyframe_bytes: 15,
      ..limits
    };
    assert!(matches!(
      parse_keyframes(&mut Cursor::new(json.as_bytes(), 128), &limits, |c| parse_f32_list(
        c,
        limits.max_gradient_stop_values,
        Limit::GradientStopValues
      )),
      Err(Error::LimitExceeded(Limit::InheritedKeyframeBytes))
    ));
  }
}

#[test]
fn inherited_path_budget_charges_padded_tangents_before_cloning() {
  let json = br#"[{"t":0,"s":[{"v":[[1,2],[3,4]],"i":[],"o":[]}]},{"t":1}]"#;
  for (maximum, succeeds) in [(48, true), (47, false)] {
    let limits = Limits {
      max_inherited_keyframe_bytes: maximum,
      ..Limits::default()
    };
    let result = with_limits_check(false, || parse_keyframes(&mut Cursor::new(json, 128), &limits, |c| parse_path_value(c, &limits)));
    assert_eq!(result.is_ok(), succeeds);
    if !succeeds {
      assert!(matches!(result, Err(Error::LimitExceeded(Limit::InheritedKeyframeBytes))));
    }
  }
}

#[test]
fn group_walk_preserves_siblings_transforms_and_shared_limits() {
  // Exercise both field orders and resume the parent after the child list.
  for group in [
    r#"{"ty":"gr","it":[{"ty":"tr","p":{"k":[3,4]}},{"ty":"gr","it":[{"ty":"rc","p":{"k":[5,6]},"s":{"k":[7,8]}}]},{"ty":"el","p":{"k":[9,10]},"s":{"k":[11,12]}}]}"#,
    r#"{"it":[{"ty":"tr","p":{"k":[3,4]}},{"it":[{"ty":"rc","p":{"k":[5,6]},"s":{"k":[7,8]}}],"ty":"gr"},{"ty":"el","p":{"k":[9,10]},"s":{"k":[11,12]}}],"ty":"gr"}"#,
  ] {
    let json = alloc::format!(r#"[{group},{{"ty":"fl","c":{{"k":[1,0,0,1]}}}}]"#);
    let mut counts = ShapeCounts::default();
    let limits = Limits::default();
    let (shapes, _) = parse_shape_list(&mut Cursor::new(json.as_bytes(), 128), &limits, 0, &mut counts).unwrap();
    assert_eq!(counts.items, 6);
    assert_eq!(counts.paints, 1);
    assert_eq!(counts.paint_source_items, 1);
    let Shape::Group(group) = &shapes[0] else { panic!("expected group") };
    assert_eq!(group.transform.position.eval(0.0), Vec2::new(3.0, 4.0));
    assert!(matches!(&group.shapes[..], [Shape::Group(_), Shape::Ellipse(_)]));
    let Shape::Group(child) = &group.shapes[0] else { panic!("expected child group") };
    assert!(matches!(&child.shapes[..], [Shape::Rect(_)]));
    assert!(matches!(shapes[1], Shape::Fill(_)));
    let limits = Limits { max_shapes_per_layer: 5, ..limits };
    assert!(matches!(
      parse_shape_list(&mut Cursor::new(json.as_bytes(), 128), &limits, 0, &mut ShapeCounts::default()),
      Err(Error::LimitExceeded(Limit::ShapesPerLayer))
    ));
  }
  for json in [br#"[{"ty":"gr","it":[]},]"#.as_slice(), br#"[{"ty":"gr","it":[,]}]"#] {
    assert!(parse_shape_list(&mut Cursor::new(json, 128), &Limits::default(), 0, &mut ShapeCounts::default()).is_err());
  }
}

#[test]
fn asset_indices_resolve_forward_missing_and_duplicate_ids() {
  let comp = parse(r#"{"w":8,"h":8,"fr":60,"ip":0,"op":2,"layers":[{"ty":0,"refId":"later"},{"ty":0,"refId":"missing"}],"assets":[{"id":"later","layers":[{"ty":0,"refId":"leaf"}]},{"id":"later","layers":[]},{"id":"leaf","layers":[]}]}"#).unwrap();
  for comp in [&comp, &comp.clone()] {
    assert_eq!(comp.layers[0].asset_index, Some(0));
    assert_eq!(comp.layers[1].asset_index, None);
    assert_eq!(comp.assets[0].layers[0].asset_index, Some(2));
  }
}

#[test]
fn repeater_product_limit_enforces_stacked_and_nested_groups() {
  // 15 * 15 * 15 = 3375 > default 256 in one group.
  let stacked = r#"{"w":64,"h":64,"fr":60,"ip":0,"op":2,"layers":[{"ty":4,"shapes":[{"ty":"gr","it":[
    {"ty":"rc","p":{"k":[0,0]},"s":{"k":[10,10]}},
    {"ty":"fl","c":{"k":[1,1,1,1]}},
    {"ty":"rp","c":{"k":15},"o":{"k":0},"tr":{}},
    {"ty":"rp","c":{"k":15},"o":{"k":0},"tr":{}},
    {"ty":"rp","c":{"k":15},"o":{"k":0},"tr":{}}
  ]}]}]}"#;
  assert_eq!(parse(stacked).unwrap_err(), Error::LimitExceeded(Limit::RepeaterProductPerGroup));

  // Nested groups: inner 16 * outer 17 = 272 > default 256.
  let nested = r#"{"w":64,"h":64,"fr":60,"ip":0,"op":2,"layers":[{"ty":4,"shapes":[{"ty":"gr","it":[
    {"ty":"gr","it":[
      {"ty":"rc","p":{"k":[0,0]},"s":{"k":[10,10]}},
      {"ty":"fl","c":{"k":[1,1,1,1]}},
      {"ty":"rp","c":{"k":16},"o":{"k":0},"tr":{}}
    ]},
    {"ty":"rp","c":{"k":17},"o":{"k":0},"tr":{}}
  ]}]}]}"#;
  assert_eq!(parse(nested).unwrap_err(), Error::LimitExceeded(Limit::RepeaterProductPerGroup));

  // Sibling groups with no compounding outer repeater stay within limit (16 + 16 = 32 <= 256).
  let siblings = r#"{"w":64,"h":64,"fr":60,"ip":0,"op":2,"layers":[{"ty":4,"shapes":[{"ty":"gr","it":[
    {"ty":"gr","it":[
      {"ty":"rc","p":{"k":[0,0]},"s":{"k":[10,10]}},
      {"ty":"fl","c":{"k":[1,1,1,1]}},
      {"ty":"rp","c":{"k":16},"o":{"k":0},"tr":{}}
    ]},
    {"ty":"gr","it":[
      {"ty":"rc","p":{"k":[20,0]},"s":{"k":[10,10]}},
      {"ty":"fl","c":{"k":[1,1,1,1]}},
      {"ty":"rp","c":{"k":16},"o":{"k":0},"tr":{}}
    ]}
  ]}]}]}"#;
  assert!(parse(siblings).is_ok());

  // Sibling fan-out exceeding the cumulative repeater cap (200 + 200 = 400 > 256) is rejected.
  let sibling_fanout = r#"{"w":64,"h":64,"fr":60,"ip":0,"op":2,"layers":[{"ty":4,"shapes":[
    {"ty":"gr","it":[
      {"ty":"rc","p":{"k":[0,0]},"s":{"k":[10,10]}},
      {"ty":"fl","c":{"k":[1,1,1,1]}},
      {"ty":"rp","c":{"k":20},"o":{"k":0},"tr":{}},
      {"ty":"rp","c":{"k":10},"o":{"k":0},"tr":{}}
    ]},
    {"ty":"gr","it":[
      {"ty":"rc","p":{"k":[20,0]},"s":{"k":[10,10]}},
      {"ty":"fl","c":{"k":[1,1,1,1]}},
      {"ty":"rp","c":{"k":20},"o":{"k":0},"tr":{}},
      {"ty":"rp","c":{"k":10},"o":{"k":0},"tr":{}}
    ]}
  ]}]}"#;
  assert_eq!(parse(sibling_fanout).unwrap_err(), Error::LimitExceeded(Limit::RepeaterProductPerGroup));

  // Multi-layer fan-out exceeding the composition-wide cap (200 + 200 = 400 > 256) is rejected.
  let layer_fanout = r#"{"w":64,"h":64,"fr":60,"ip":0,"op":2,"layers":[
    {"ty":4,"shapes":[{"ty":"gr","it":[
      {"ty":"rc","p":{"k":[0,0]},"s":{"k":[10,10]}},
      {"ty":"fl","c":{"k":[1,1,1,1]}},
      {"ty":"rp","c":{"k":20},"o":{"k":0},"tr":{}},
      {"ty":"rp","c":{"k":10},"o":{"k":0},"tr":{}}
    ]}]},
    {"ty":4,"shapes":[{"ty":"gr","it":[
      {"ty":"rc","p":{"k":[20,0]},"s":{"k":[10,10]}},
      {"ty":"fl","c":{"k":[1,1,1,1]}},
      {"ty":"rp","c":{"k":20},"o":{"k":0},"tr":{}},
      {"ty":"rp","c":{"k":10},"o":{"k":0},"tr":{}}
    ]}]}
  ]}"#;
  assert_eq!(parse(layer_fanout).unwrap_err(), Error::LimitExceeded(Limit::RepeaterProductPerGroup));
}
