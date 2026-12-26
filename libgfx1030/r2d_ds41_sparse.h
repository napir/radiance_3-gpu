/* r2d_ds41_sparse.h -- launches and shape hooks of DeepSeek-V4.1's sparse ops; included by r2d_plugin.h
 * inside its extern "C". */
#ifndef R2D_DS41_SPARSE_H
#define R2D_DS41_SPARSE_H

/* r2d_ds41_sparse.hip */
int     r2d_rad_ds41_index_score(const RadArgs*, RadStream);
int     r2d_rad_ds41_index_candidates(const RadArgs*, RadStream);
int     r2d_rad_ds41_index_topk(const RadArgs*, RadStream);
int64_t r2d_rad_ds41_index_topk_scratch(const RadArgs*);
int     r2d_rad_ds41_attn_sparse_sink(const RadArgs*, RadStream);

/* r2d_ds41_sparse_shapes.inc */
int r2d_shape_index_score(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_index_candidates(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_index_topk(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_attn_sparse_sink(const RadParam*, int, int, RadOpdDesc*);

int r2d_rad_ds41_index_score_pos(const RadArgs*, RadStream);
int r2d_rad_ds41_index_pos_pairs(const RadArgs*, RadStream);
int64_t r2d_rad_ds41_index_pos_pairs_scratch(const RadArgs*);
int r2d_rad_ds41_index_pos_merge(const RadArgs*, RadStream);
int r2d_shape_index_score_pos(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_index_pos_pairs(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_index_pos_merge(const RadParam*, int, int, RadOpdDesc*);
int r2d_rad_ds41_attn_materialize(const RadArgs*, RadStream);
int r2d_shape_attn_sparse_materialize(const RadParam*, int, int, RadOpdDesc*);

#endif
