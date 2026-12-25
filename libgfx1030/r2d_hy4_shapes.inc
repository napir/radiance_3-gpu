// Ported from libr4d/r4d_shapes.cpp for hyv4flash

extern "C" int r2d_shape_attn_kv_sink(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), N = pi(p, n_p, "N"), h = pi(p, n_p, "heads"),
                  d = pi(p, n_p, "head_dim");
    if (M <= 0 || h <= 0 || d <= 0 || N < M) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_BF16, M, h, d),
        opd((uint32_t)RAD_BF16, N, h, d),
        opd((uint32_t)RAD_BF16, N, h, d),
        opd_idx(2, 0, M, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd_idx(2, 0, N, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_F32, h),
        opd((uint32_t)RAD_BF16, M, h, d),
    };
    R2D_PICK(l);
}

extern "C" int r2d_shape_engram_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    long long hcn = 0;
    if (!r2d_mul_ok(hc, n, &hcn)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, hcn), opd(D, M, n), opd_idx(M, 0, 0, 1), opd(D, hcn),
        opd(D, hcn), opd(D, n), opd(D, hcn), opd(D, M, hcn) };
    R2D_PICK(l);
}

extern "C" int r2d_shape_engram_gate_ihc_attn(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows"), group = pi(p, n_p, "group", 0);
    if (M <= 0 || n <= 0 || hc < 1 || (rows != hc && rows != 2 * hc)) return RAD_E_UNSUPPORTED;
    if (group != 0 && (group != R2D_FP8_BLOCK || (n % R2D_FP8_BLOCK) != 0))
        return RAD_E_UNSUPPORTED;
    long long hcn = 0;
    if (!r2d_mul_ok(hc, n, &hcn)) return RAD_E_UNSUPPORTED;
    const bool post = rows == 2 * hc;
    const bool codes = group == R2D_FP8_BLOCK;
    const uint32_t D = dt_act(p, n_p, "dtype"), F = (uint32_t)RAD_F32;
    const RadOpdDesc l[] = { opd(D, M, hcn), opd(D, M, n), opd_idx(M, 0, 0, 1), opd(D, hcn),
        opd(D, hcn), opd(D, n), opd(D, hcn), opd(D, M, hcn), opd(F, rows, hcn),
        opd(F, post ? 2 : 1), opd(F, rows), opd(F, n), opd(D, M, n),
        post ? opd(F, M, hc) : opd_none(), opd(D, M, n),
        codes ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        codes ? opd(F, M, n / R2D_FP8_BLOCK) : opd_none() };
    R2D_PICK(l);
}

extern "C" int r2d_shape_engram_norm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), H = pi(p, n_p, "heads"), n = pi(p, n_p, "n");
    long long hn = 0;
    if (!r2d_mul_ok(H, n, &hn)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, hn), opd(D, hn), opd(D, M, hn) };
    R2D_PICK(l);
}

extern "C" int r2d_shape_gate_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(D, M, n) };
    R2D_PICK(l);
}

extern "C" int r2d_shape_ihc_post(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    long long hcn = 0;
    if (!r2d_mul_ok(hc, n, &hcn)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_F32, M, hc), opd(D, M, hcn) };
    R2D_PICK(l);
}

extern "C" int r2d_shape_ihc_pre(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows");
    long long hcn = 0, hc2 = 0;
    if (hc < 1 || !r2d_mul_ok(2LL, hc, &hc2) || (rows != hc && rows != hc2) ||
        !r2d_mul_ok(hc, n, &hcn))
        return RAD_E_UNSUPPORTED;
    const bool post = rows == hc2;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, hcn), opd((uint32_t)RAD_F32, rows, hcn),
        opd((uint32_t)RAD_F32, post ? 2 : 1), opd((uint32_t)RAD_F32, rows), opd(D, M, n),
        post ? opd((uint32_t)RAD_F32, M, hc) : opd_none() };
    R2D_PICK(l);
}

extern "C" int r2d_shape_mla_attn_paged_sink(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), bs = pi(p, n_p, "block_size");
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    /* The cache row: bf16's L + R columns, or, the int8 latent row's bytes, which the
     * readers of r2d_mla_sink.hip take at `kv_dtype i8` (kv_store_i8 writes them). */
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    int64_t kvrow = L + R;
    if (KV == (uint32_t)RAD_I8) {
        kvrow = r2d_row_i8::row_elems((L + R) / 2, R);
        if (kvrow <= 0) return RAD_E_UNSUPPORTED;
    }
    int64_t ctx = pi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t blocks = (ctx + bs - 1) / bs;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, L),
                                opd((uint32_t)RAD_BF16, M, h, R),
                                opd(KV, blocks, 1, bs, kvrow),
                                opd_idx(1, blocks, blocks),
                                opd_idx(1, 0, 0, ctx),
                                opd_idx(2, 0, M + 1, -1, (uint32_t)RAD_OPD_F_IDX_CU),
                                opd((uint32_t)RAD_F32, h),
                                opd((uint32_t)RAD_BF16, M, h, L),
                                /* the folded rotary's positions (optional): this geometry is the
                                 * one without them, so q_rope arrives rotated */
                                opd_none() };
    R2D_PICK(list);
}

extern "C" int r2d_shape_mla_attn_sel_sink(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), B = pi(p, n_p, "blocks"),
                  bs = pi(p, n_p, "block_size");
    long long bm = 0, bbs = 0;
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || B <= 0 || bs <= 0 ||
        !r2d_mul_ok(B, M, &bm) || !r2d_mul_ok(B, bs, &bbs))
        return RAD_E_UNSUPPORTED;
    const int64_t pages = std::max<int64_t>(2, bm);
    /* kv_dtype as the paged sink's: bf16 columns, or the int8 latent row's bytes. */
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    int64_t kvrow = L + R;
    if (KV == (uint32_t)RAD_I8) {
        kvrow = r2d_row_i8::row_elems((L + R) / 2, R);
        if (kvrow <= 0) return RAD_E_UNSUPPORTED;
    }
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, L),
                                opd((uint32_t)RAD_BF16, M, h, R),
                                opd(KV, pages, 1, bs, kvrow),
                                opd_idx(M, B, pages),
                                opd_idx(M, 0, 0, bbs),
                                opd((uint32_t)RAD_F32, h),
                                opd((uint32_t)RAD_BF16, M, h, L),
                                opd_none() };             /* the folded rotary's positions */
    R2D_PICK(list);
}

extern "C" int r2d_shape_mla_expand_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim");
    long long kdv = 0, hkdv = 0, hvd = 0;
    if (!r2d_add_ok(kd, vd, &kdv) || !r2d_mul_ok(h, kdv, &hkdv) || !r2d_mul_ok(h, vd, &hvd))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc d[] = { opd(D, M, h, l), opd(D, hkdv, l), opd(D, M, hvd),
        opd(D, M, h, vd) };
    R2D_PICK(d);
}

extern "C" int r2d_shape_mla_expand_gate_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                       RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim"),
                  g = pi(p, n_p, "group", R2D_FP8_BLOCK);
    const uint32_t D = dt_act(p, n_p, "dtype");
    long long kdv = 0, hkdv = 0, hvd = 0;
    if (g != R2D_FP8_BLOCK || !r2d_add_ok(kd, vd, &kdv) || !r2d_mul_ok(h, kdv, &hkdv) ||
        !r2d_mul_ok(h, vd, &hvd) || (hvd % g))
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc d[] = { opd(D, M, h, l), opd(D, hkdv, l), opd(D, M, hvd),
        opd((uint32_t)RAD_I8, M, hvd), opd((uint32_t)RAD_F32, M, hvd / g), opd(D, M, hvd) };
    R2D_PICK(d);
}

extern "C" int r2d_shape_mla_kv_split(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), r = pi(p, n_p, "rope_dim");
    long long kdv = 0, hkdv = 0, kdr = 0, hvd = 0;
    if (!r2d_add_ok(kd, vd, &kdv) || !r2d_mul_ok(h, kdv, &hkdv) ||
        !r2d_add_ok(kd, r, &kdr) || !r2d_mul_ok(h, vd, &hvd))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, hkdv), opd(D, M, r), opd(D, M, h, kdr),
        opd(D, M, h, vd) };
    R2D_PICK(l);
}

extern "C" int r2d_shape_mla_project_kv(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), kd = pi(p, n_p, "k_dim"),
                  vd = pi(p, n_p, "v_dim"), l = pi(p, n_p, "latent_dim");
    const char* mode = rad_param_gets(p, n_p, "mode", "");
    const bool absorb = !std::strcmp(mode, "absorb");
    if (!absorb && std::strcmp(mode, "expand")) return RAD_E_UNSUPPORTED;
    long long kdv = 0, hkdv = 0;
    if (!r2d_add_ok(kd, vd, &kdv) || !r2d_mul_ok(h, kdv, &hkdv)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc d[] = { opd(D, M, h, absorb ? kd : l), opd(D, hkdv, l),
        opd(D, M, h, absorb ? l : vd) };
    R2D_PICK(d);
}

extern "C" int r2d_shape_rmsnorm_ihc_junction(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows"), tail = pi(p, n_p, "tail", 1);
    long long hcn = 0, hc2 = 0;
    if (hc < 1 || !r2d_mul_ok(2LL, hc, &hc2) || (tail && rows != hc && rows != hc2) ||
        !r2d_mul_ok(hc, n, &hcn))
        return RAD_E_UNSUPPORTED;
    const bool post = rows == hc2;
    const bool codes = pi(p, n_p, "group", 0) == R2D_FP8_BLOCK;
    const uint32_t D = dt_act(p, n_p, "dtype"), F = (uint32_t)RAD_F32;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(F, n), opd(F, M, hc), opd(D, M, hcn),
        tail ? opd(F, rows, hcn) : opd_none(), tail ? opd(F, post ? 2 : 1) : opd_none(),
        tail ? opd(F, rows) : opd_none(), tail ? opd(F, n) : opd_none(),
        tail ? opd(D, M, n) : opd_none(), opd(D, M, n), tail ? opd(D, M, n) : opd_none(),
        tail && codes ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        tail && codes ? opd((uint32_t)RAD_F32, M, n / R2D_FP8_BLOCK) : opd_none() };
    R2D_PICK(l);
}

extern "C" int r2d_shape_engram_ids(const RadParam* p, int n_p, int operand,
                                    RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), heads = pi(p, n_p, "heads"), ngram = pi(p, n_p, "ngram"),
                  msize = pi(p, n_p, "map_size");
    if (ngram < 2 || ngram > 8 || heads < 1 || heads % (ngram - 1) || msize < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t ctx = ngram - 1, depth = ctx - 1 + M;
    auto idx64 = [](int64_t n0, int64_t max, int64_t konst) {
        RadOpdDesc d = opd((uint32_t)RAD_I64, n0);
        d.fill = RAD_FILL_INDEX;
        d.idx_max = max;
        d.idx_const = konst;
        return d;
    };
    const RadOpdDesc l[] = {
        opd_idx(M, 0, msize), opd_idx(1, depth, msize),
        opd_idx(2, 0, M, -1, RAD_OPD_F_IDX_CU), opd_idx(M, 0, 0, 1 << 20),
        opd_idx(msize, 0, 1000), idx64(ngram, 0, 1000003),
        idx64(heads, 0, 997), idx64(heads, 0, -1),
        opd_idx(1, 0, 0, M), opd_none(),
        opd((uint32_t)RAD_I32, M, heads), opd((uint32_t)RAD_I32, M), opd_none()
    };
    R2D_PICK(l);
}

extern "C" int r2d_shape_engram_ids_multi(const RadParam* p, int n_p, int operand,
                                          RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), heads = pi(p, n_p, "heads"), ngram = pi(p, n_p, "ngram"),
                  msize = pi(p, n_p, "map_size"), n_layers = pi(p, n_p, "n_layers");
    if (ngram < 2 || ngram > 8 || heads < 1 || heads % (ngram - 1) || msize < 1 || n_layers < 1)
        return RAD_E_UNSUPPORTED;
    long long nlm = 0;
    if (!r2d_mul_ok(n_layers, M, &nlm)) return RAD_E_UNSUPPORTED;
    const int64_t ctx = ngram - 1, depth = ctx - 1 + M;
    auto idx64_2d = [](int64_t n0, int64_t n1, int64_t max, int64_t konst) {
        RadOpdDesc d = opd((uint32_t)RAD_I64, n0, n1);
        d.fill = RAD_FILL_INDEX;
        d.idx_max = max;
        d.idx_const = konst;
        return d;
    };
    const RadOpdDesc l[] = { opd_idx(M, 0, msize), opd_idx(1, depth, msize),
        opd_idx(2, 0, M, -1, RAD_OPD_F_IDX_CU), opd_idx(M, 0, 0, 1 << 20),
        opd_idx(n_layers, msize, 1000), idx64_2d(n_layers, ngram, 0, 1000003),
        idx64_2d(n_layers, heads, 0, 997), idx64_2d(n_layers, heads, 0, -1),
        opd_idx(1, 0, 0, M), opd_none(), opd((uint32_t)RAD_I32, nlm, heads),
        opd((uint32_t)RAD_I32, M), opd_none() };
    R2D_PICK(l);
}

extern "C" int r2d_shape_dfly_sel(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), blocks = pi(p, n_p, "blocks"), bin = pi(p, n_p, "blocks_in"),
                  ratio = pi(p, n_p, "ratio");
    long long r2 = 0, sb = 0;
    if (M <= 0 || blocks <= 0 || bin <= 0 || ratio <= 0 || blocks < bin + 2 ||
        !r2d_mul_ok(2LL, ratio, &r2))
        return RAD_E_UNSUPPORTED;
    const int64_t S = std::max<int64_t>(1, std::min<int64_t>(pi(p, n_p, "seqs", 1), M));
    if (!r2d_mul_ok(S, blocks, &sb)) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd_idx(M, bin, sb),                          /* sel -- page ids, by trunk row */
        opd_idx(M, 0, bin + 1),                       /* nsel -- 0 .. blocks_in */
        opd_idx(S, 0, M),                             /* src -- trunk rows */
        opd_idx(S, blocks, sb),                       /* bt -- page ids */
        opd_idx(M, 0, r2),                            /* pos */
        opd_idx(S + 1, 0, 0, -1, RAD_OPD_F_IDX_CU),   /* cu */
        opd((uint32_t)RAD_I32, M, blocks),
        opd((uint32_t)RAD_I32, M),
        opd((uint32_t)RAD_I32, M),
    };
    R2D_PICK(l);
}

