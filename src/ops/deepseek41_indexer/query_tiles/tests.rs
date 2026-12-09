use super::*;
#[test]
fn tiles_cover_ratio_positions_and_workspace_edges() {
    for ratio in [1, 2] {
        for queries in [1, 8, 9, 255, 256, 257, 513] {
            for keys in [511, 512, 513, 1023, 1024, 1025] {
                let p = DeepSeek41IndexerParams {
                    batch: 1,
                    query_len: queries,
                    kv_len: keys,
                    start_pos: 3,
                    ratio,
                    heads: 32,
                    head_dim: 128,
                    top_k: 512,
                    offset: 17,
                };
                if (3 + queries) / ratio > keys {
                    continue;
                }
                let plan = deepseek41_indexer_query_tile_plan(&p, 520, 4).unwrap();
                assert_eq!(
                    plan.tiles.iter().map(|t| t.rows).sum::<usize>(),
                    queries as usize
                );
                assert_eq!(plan.workspace_rows, (queries as usize).min(256));
                for tile in &plan.tiles {
                    assert_eq!(tile.q_byte_offset, tile.origin * 32 * 128 * 2);
                    assert_eq!(tile.weight_byte_offset, tile.origin * 32 * 4);
                    for row in 0..tile.rows {
                        assert_eq!(
                            (tile.start_pos as usize + row + 1) / ratio as usize,
                            (p.start_pos as usize + tile.origin + row + 1) / ratio as usize
                        );
                    }
                }
                assert_eq!(
                    plan.topk_row_elements,
                    2 * (keys as usize).div_ceil(1024) * 512
                );
            }
        }
    }
}
#[test]
fn invalid_ratios_positions_layouts_and_aliases_reject() {
    let p = DeepSeek41IndexerParams {
        batch: 1,
        query_len: 257,
        kv_len: 1025,
        start_pos: 0,
        ratio: 2,
        heads: 32,
        head_dim: 128,
        top_k: 512,
        offset: 0,
    };
    for ratio in [0, 3, 4, 128] {
        assert!(deepseek41_indexer_query_tile_plan(
            &DeepSeek41IndexerParams { ratio, ..p },
            512,
            0
        )
        .is_err());
    }
    assert!(deepseek41_indexer_query_tile_plan(
        &DeepSeek41IndexerParams {
            start_pos: u32::MAX,
            ..p
        },
        512,
        0
    )
    .is_err());
    assert!(deepseek41_indexer_query_tile_plan(
        &DeepSeek41IndexerParams {
            offset: i32::MAX,
            ..p
        },
        512,
        0
    )
    .is_err());
    assert!(deepseek41_indexer_query_tile_plan(&p, 515, 4).is_err());
    assert!(deepseek41_indexer_query_tile_plan(&p, usize::MAX, 0).is_err());
    let ranges = [
        (100, 200),
        (100, 200),
        (120, 180),
        (200, 300),
        (300, 400),
        (400, 500),
    ];
    assert!(no_alias(&ranges).is_ok());
    for writer in 3..6 {
        let mut ranges = ranges;
        ranges[writer] = (150, 250);
        assert!(no_alias(&ranges).is_err());
    }
    assert!(validate_spec(
        DType::BF16,
        &[1, 257, 32, 128],
        257 * 32 * 128 * 2 - 2,
        DType::BF16,
        &[1, 257, 32, 128]
    )
    .is_err());
    assert!(checked_range(100, 20, 11, 30).is_err());
}
