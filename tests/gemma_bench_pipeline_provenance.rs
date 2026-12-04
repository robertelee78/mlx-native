#[path = "../benches/support/gemma_pipeline_provenance.rs"]
mod gemma_pipeline_provenance;

use gemma_pipeline_provenance::summarize;
use mlx_native::{
    KernelPipelineIdentity, KernelPipelineOrigin, MlxError, KERNEL_PIPELINE_IDENTITY_SCHEMA_VERSION,
};

fn precompiled(label: &str, hash_digit: char) -> KernelPipelineIdentity {
    KernelPipelineIdentity {
        schema_version: KERNEL_PIPELINE_IDENTITY_SCHEMA_VERSION,
        pipeline_label: label.into(),
        kernel_name: label.split('|').next().unwrap().into(),
        origin: KernelPipelineOrigin::PrecompiledMetallib,
        runtime_source_sha256: None,
        embedded_metallib_sha256: Some(hash_digit.to_string().repeat(64)),
        precise_fp32_math: false,
        threadgroup_size_multiple_hint: false,
    }
}

fn runtime(label: &str) -> KernelPipelineIdentity {
    KernelPipelineIdentity {
        origin: KernelPipelineOrigin::RuntimeSource,
        runtime_source_sha256: Some("c".repeat(64)),
        embedded_metallib_sha256: None,
        ..precompiled(label, 'a')
    }
}

#[test]
fn image_identity_comes_from_the_whole_selected_compute_inventory() {
    let fused = precompiled("kernel_mul_mv_id_q4_K_f32_grouped_geglu_rt4", 'a');
    let stock = precompiled("kernel_mul_mv_id_q4_K_f32|700:i1|701:i1|702:i1", 'a');
    let attn = precompiled("flash_attn_vec_hybrid|0:i256|1:i2", 'a');
    let reduce = precompiled("flash_attn_vec_hybrid_reduce|0:i256", 'a');
    // F2-only, attention-only, and their union need no unrelated dense kernel.
    // Adding the blit-only roofline family contributes no cache entries.
    for selected in [
        vec![&fused, &stock],
        vec![&attn, &reduce],
        vec![&attn, &fused, &reduce, &stock],
    ] {
        let report = summarize(selected.iter().map(|id| (id.pipeline_label.as_str(), Ok(*id))));
        assert_eq!(report.disposition, "precompiled_metallib");
        assert_eq!(report.embedded_metallib_sha256, Some("a".repeat(64).as_str()));
        assert!(report.pipelines.iter().all(|entry| entry.error.is_none()));
    }
}

#[test]
fn blits_do_not_claim_a_compute_image() {
    let report = summarize(std::iter::empty());
    assert_eq!(report.disposition, "no_compute_pipelines");
    assert!(report.embedded_metallib_sha256.is_none());
    assert!(report.pipelines.is_empty());
}

#[test]
fn runtime_fallback_prevents_an_embedded_image_claim_even_when_seen_last() {
    let embedded = precompiled("fused", 'a');
    let fallback = runtime("epilogue");
    for selected in [vec![&embedded, &fallback], vec![&fallback, &embedded]] {
        let report = summarize(selected.iter().map(|id| (id.pipeline_label.as_str(), Ok(*id))));
        assert_eq!(report.disposition, "mixed_origins");
        assert!(report.embedded_metallib_sha256.is_none());
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["pipelines"][0]["identity"]["origin"], "runtime_source");
        assert_eq!(
            json["pipelines"][0]["identity"]["runtime_source_sha256"],
            "c".repeat(64)
        );
        assert!(json["pipelines"][0]["identity"]["embedded_metallib_sha256"].is_null());
    }
    let report = summarize([("epilogue", Ok(&fallback))]);
    assert_eq!(report.disposition, "runtime_source");
    assert!(report.embedded_metallib_sha256.is_none());
}

#[test]
fn different_precompiled_images_are_not_collapsed_to_one() {
    let first = precompiled("first", 'a');
    let second = precompiled("second", 'b');
    let report = summarize([("first", Ok(&first)), ("second", Ok(&second))]);
    assert_eq!(report.disposition, "mixed_metallibs");
    assert!(report.embedded_metallib_sha256.is_none());
    assert_ne!(
        report.pipelines[0].identity.unwrap().embedded_metallib_sha256,
        report.pipelines[1].identity.unwrap().embedded_metallib_sha256
    );
}

#[test]
fn missing_cache_identity_is_retained_and_blocks_image_claim() {
    let known = precompiled("known", 'a');
    let report = summarize([
        ("known", Ok(&known)),
        ("missing", Err(MlxError::KernelNotFound("missing".into()))),
    ]);
    assert_eq!(report.disposition, "missing_identity");
    assert!(report.embedded_metallib_sha256.is_none());
    assert!(report.pipelines[1].identity.is_none());
    assert!(report.pipelines[1].error.as_ref().unwrap().contains("missing"));
}

#[test]
fn inconsistent_identity_cannot_authenticate_a_precompiled_image() {
    let mut wrong_label = precompiled("other", 'a');
    let mut wrong_source = precompiled("cached", 'a');
    wrong_source.runtime_source_sha256 = Some("c".repeat(64));
    let mut no_image = precompiled("cached", 'a');
    no_image.embedded_metallib_sha256 = None;
    let mut wrong_schema = precompiled("cached", 'a');
    wrong_schema.schema_version += 1;
    let mut runtime_with_image = runtime("cached");
    runtime_with_image.embedded_metallib_sha256 = Some("a".repeat(64));
    for identity in [
        &mut wrong_label,
        &mut wrong_source,
        &mut no_image,
        &mut wrong_schema,
        &mut runtime_with_image,
    ] {
        let report = summarize([("cached", Ok(&*identity))]);
        assert_eq!(report.disposition, "invalid_identity");
        assert!(report.embedded_metallib_sha256.is_none());
        assert!(report.pipelines[0].identity.is_some());
        assert!(report.pipelines[0].error.is_some());
    }
}

#[test]
fn inventory_serialization_is_order_independent_and_preserves_specializations() {
    let narrow = precompiled("attention|0:i256|1:i2", 'a');
    let wide = precompiled("attention|0:i512|1:i4", 'a');
    let forward = summarize([
        (narrow.pipeline_label.as_str(), Ok(&narrow)),
        (wide.pipeline_label.as_str(), Ok(&wide)),
    ]);
    let reverse = summarize([
        (wide.pipeline_label.as_str(), Ok(&wide)),
        (narrow.pipeline_label.as_str(), Ok(&narrow)),
    ]);
    assert_eq!(
        serde_json::to_string(&forward).unwrap(),
        serde_json::to_string(&reverse).unwrap()
    );
    assert_eq!(forward.pipelines[0].pipeline_label, "attention|0:i256|1:i2");
    assert_eq!(forward.pipelines[1].pipeline_label, "attention|0:i512|1:i4");
}
