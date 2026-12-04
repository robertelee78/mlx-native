use mlx_native::{
    KernelPipelineIdentity, KernelPipelineOrigin, Result, KERNEL_PIPELINE_IDENTITY_SCHEMA_VERSION,
};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct PipelineRecord<'a> {
    pub pipeline_label: &'a str,
    pub identity: Option<&'a KernelPipelineIdentity>,
    pub error: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct PipelineProvenance<'a> {
    pub scope: &'static str,
    pub disposition: &'static str,
    pub embedded_metallib_sha256: Option<&'a str>,
    pub pipelines: Vec<PipelineRecord<'a>>,
}

/// Summarize compiled cache entries, not registered kernels or presumed routes.
/// A single embedded image is reported only when every entry has a consistent
/// precompiled identity for that image. The complete inventory is always kept.
pub fn summarize<'a>(
    entries: impl IntoIterator<Item = (&'a str, Result<&'a KernelPipelineIdentity>)>,
) -> PipelineProvenance<'a> {
    let mut pipelines = Vec::new();
    let mut missing = false;
    let mut invalid = false;
    let mut precompiled = false;
    let mut runtime = false;
    let mut embedded_hash = None;
    let mut mixed_metallibs = false;
    for (label, result) in entries {
        let (identity, error) = match result {
            Err(error) => {
                missing = true;
                (None, Some(error.to_string()))
            }
            Ok(identity) => {
                let source_disposition_matches = match identity.origin {
                    KernelPipelineOrigin::PrecompiledMetallib => {
                        precompiled = true;
                        if let Some(hash) = identity.embedded_metallib_sha256.as_deref() {
                            match embedded_hash {
                                None => embedded_hash = Some(hash),
                                Some(previous) if previous != hash => mixed_metallibs = true,
                                Some(_) => {}
                            }
                        }
                        identity.embedded_metallib_sha256.is_some()
                            && identity.runtime_source_sha256.is_none()
                    }
                    KernelPipelineOrigin::RuntimeSource => {
                        runtime = true;
                        identity.runtime_source_sha256.is_some()
                            && identity.embedded_metallib_sha256.is_none()
                    }
                };
                let error = if identity.pipeline_label != label
                    || identity.schema_version != KERNEL_PIPELINE_IDENTITY_SCHEMA_VERSION
                    || !source_disposition_matches
                {
                    invalid = true;
                    Some("inconsistent pipeline label, schema or source disposition".to_string())
                } else {
                    None
                };
                (Some(identity), error)
            }
        };
        pipelines.push(PipelineRecord {
            pipeline_label: label,
            identity,
            error,
        });
    }
    // HashMap iteration order must not affect the serialized receipt.
    pipelines.sort_unstable_by_key(|pipeline| pipeline.pipeline_label);
    let disposition = if missing {
        "missing_identity"
    } else if invalid {
        "invalid_identity"
    } else if runtime && precompiled {
        "mixed_origins"
    } else if mixed_metallibs {
        "mixed_metallibs"
    } else if runtime {
        "runtime_source"
    } else if precompiled {
        "precompiled_metallib"
    } else {
        "no_compute_pipelines"
    };
    PipelineProvenance {
        scope: "benchmark_registry_compiled_pipelines",
        disposition,
        embedded_metallib_sha256: if disposition == "precompiled_metallib" {
            embedded_hash
        } else {
            None
        },
        pipelines,
    }
}
