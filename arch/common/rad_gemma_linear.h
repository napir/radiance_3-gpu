/* rad_gemma_linear.h -- shared G4Linear projection block for gemma3, gemma4, gemma4_bf16,
 * and museglimmer. Intentionally has no include guard: included inside each plugin's own namespace
 * (after rad_arch.h and rad_linear.h). */

struct G4Linear {
    rad_weight w = 0, ws = 0;   /* the codes + scale (w4a8), or the single bf16 weight */
    rad_op     op = 0, op_q = 0;   /* the quantised GEMM and, for w4a8, its activation quantiser */
    rad_buf    q8 = 0, s8 = 0;     /* the int8 pair (i8 codes + f32 row scale) the quantiser writes */
    int64_t    N = 0, K = 0;
    bool       quant = false;   /* true: w4a8 / w8a8 over a per-row int8 activation */
    /* true: i8a8 as arch/gemma3's G3Linear: int8 codes with a bf16 scale per [1 x 128] (libquant
     * `codes=i8 group=128 scale=bf16`) over quant_act_i8g, an activation scale per (row, 128).
     * Gemma 4 E4B's activations carry a few channels 40-200 times the row's median (the down
     * projection's input most), and one int8 scale a row spends its codes on them. Its junctions
     * are the `_i8g` twins (see "Residual junctions" above). */
    bool       i8g = false;
    /* true: asymmetric int4 as arch/gemma3's G3Linear: u4 codes, a u8 zero point and an f16 scale
     * per [1 x 128] (libquant `codes=u4 zero=u8 group=128 scale=f16`), gemm_nt_q at w4a8i8_asym
     * over the same per-(row, 128) int8 activation as i8g. */
    bool       a4 = false;
    /* true with a4: the same grid at five bits, u5 codes and a zero point 0..31 (libquant
     * `codes=u5 zero=u8 group=128 scale=f16`), ParoQuant int5's grid with no rotation. Read by
     * w5a8i8 and w5a16 where a4 reads w4a8i8_asym and w4a16_asym, over the same activations. */
    bool       w5 = false;
    bool       grouped() const { return i8g || a4; }
    /* reads an int8 pair a junction can write, at either grid */
    bool       pair() const { return quant || grouped(); }
    /* the pair's scales a row: one, or one per 128 columns */
    int64_t    scale_w() const { return grouped() ? K / RAD_SCALE_GROUP : 1; }
    rad_buf    in = 0;            /* the bf16 input row `a` given at declare */
    /* a4 at decode heights, as LinearQ's w4 (rad_linear.h): up to kA4Split rows the bf16 input is
     * cast to f16 (`a16`) for w4a16_asym's skinny kernel; w4a8i8_asym has only a prefill kernel,
     * which at one row does 16 times the matrix work and reads its weight a quarter as fast. */
    static constexpr int64_t kA4Split = 64;
    int64_t    a4_split = 0;      /* rows up to which op_dec serves; 0: no decode band */
    rad_buf    a16 = 0;
    rad_op     op_a16 = 0, op_dec = 0;
    /* Reads another linear's int8 pair. q, k and v quantise the same norm output on the same
     * per-row grid, so with `in_from` set at declare this linear reads that linear's pair and
     * declares no quantiser of its own: one dispatch instead of three. */
    bool       shared_in = false;

    int  declare(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                 std::initializer_list<const char*> src,
                 int64_t n_out, int64_t n_in, int shard, RadWeightGroup grp,
                 rad_buf a, rad_buf y,
                 std::initializer_list<int64_t> row_parts = {},
                 const G4Linear* in_from = nullptr);
    void step(RadCtx* c, rad_buf a, rad_buf y, int64_t T) const;
    /* the GEMM alone, for a caller that wrote the int8 pair itself (a fused norm + quantiser); an
     * a4 linear's decode band reads the bf16 input row instead, which that caller then wrote */
    void gemm(RadCtx* c, rad_buf y, int64_t T) const;
    /* The same two over rows [r0, r0 + n) of the step: a slice of the prefill overlap. The
     * quantiser and the GEMM are a row at a time above their bands, so a slice's rows are the
     * whole step's (see "the prefill overlap" below). */
    void step_rows(RadCtx* c, rad_buf a, rad_buf y, int64_t r0, int64_t n) const;
    void gemm_rows(RadCtx* c, rad_buf y, int64_t r0, int64_t n) const;
    /* This rank's rows of each row part where they are not an even share (a replicated KV head),
     * on the weight and on its scale plane: every grid here keeps one scale row a weight row. */
    int  span_parts(RadBuilder* b, const int64_t* lo, const int64_t* hi, const int64_t* total,
                    int n) const {
        for (rad_weight x : { w, ws }) {
            if (!x) continue;
            RAD_ARCH_TRY(n == 1 ? rad_weight_shard_span(b, x, lo[0], hi[0])
                                : rad_weight_shard_span_parts(b, x, lo, hi, total, n));
        }
        return RAD_OK;
    }
    /* This rank's [lo, hi) rows of a RAD_SHARD_ROW weight where the even share is the wrong cut
     * (a replicated KV head); the scale plane keeps one scale row a weight row on every grid. */
    int  span(RadBuilder* b, int64_t lo, int64_t hi) const {
        RAD_ARCH_TRY(rad_weight_shard_span(b, w, lo, hi));
        return ws ? rad_weight_shard_span(b, ws, lo, hi) : RAD_OK;
    }
};

/* An empty `src` means the caller made the weight's name map (a probe asked it first). */
inline int G4Linear::declare(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                            std::initializer_list<const char*> src,
                            int64_t n_out, int64_t n_in, int shard, RadWeightGroup grp,
                            rad_buf a, rad_buf y,
                            std::initializer_list<int64_t> row_parts,
                            const G4Linear* in_from) {
    N = n_out; K = n_in; in = a;
    if (N <= 0 || K <= 0) return RAD_E_INVAL;
    const char* wn = nm.f("%s.weight", base);
    if (src.size() == 1)     RAD_ARCH_TRY(map_copy(b, wn, *src.begin()));
    else if (src.size() > 1) RAD_ARCH_TRY(map_concat(b, wn, src, 0));
    RadEncoding enc{};
    const bool known = weight_enc(b, wn, &enc);
    /* A builder with no model behind it (a test, a synthetic tool) answers RAD_E_NOTFOUND, and
     * the weight is read as plain bf16. */
    const bool plain = !known || (rad_enc_is(&enc, "plain") && enc.n_planes == 1 &&
                                  enc.plane[0].dtype == RAD_BF16);
    int64_t parts[RAD_MAX_ROW_PARTS] = {0};
    int np = 0;
    for (int64_t p : row_parts) if (np < RAD_MAX_ROW_PARTS) parts[np++] = p;

    if (plain) {
        w = decl_w(b, wn, RAD_BF16, { N, K }, RAD_ACCESS_PER_TOKEN, shard, grp, 0, row_parts);
        if (!w) return RAD_E_INVAL;
        op = decl_gemm_nt(b, g, N, K, w, a, y);
        return op ? RAD_OK : RAD_E_INVAL;
    }

    /* Block fp8 and MXFP4 are forms this build does not serve, in any plugin. */
    if (known)
        if (const char* gone = linear_retired(enc)) return linear_refuse_retired(wn, gone);

    /* A w4 weight: i4 codes and an f16 scale per [1 x 128]. gemm_nt_q at w4a8 reads an int8
     * activation and an f32 per-row scale, so a quantiser over the bf16 plane `a` writes the int8
     * pair (q8, s8). The codes + scale layout is the same as w4a16's, so containers serve
     * unchanged. An 8-bit weight on the same grid (i8 codes, f16 scale per [1 x 128]): gemm_nt_q
     * at w8a8 reads the same int8 activation and per-row scale as w4a8, so the quantiser is
     * shared. A recipe uses it for linears int4 hurts (attention, down_proj). */
    const uint32_t cdt = known && enc.n_planes > 0 ? enc.plane[0].dtype : 0;
    i8g = known && linear_is_w8(enc);
    a4 = known && (linear_is_asym(enc, RAD_U4) || linear_is_asym(enc, RAD_U5));
    w5 = a4 && cdt == RAD_U5;
    if (i8g || a4) {
        if (N % 16 || K % RAD_SCALE_GROUP) {
            fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; it takes rows in 16s and K in "
                            "whole %d-column activation scale groups\n", base, (long long)N,
                    (long long)K, RAD_SCALE_GROUP);
            return RAD_E_INVAL;
        }
        if (a4) {
            w  = decl_view(b, wn, nullptr, "codes", w5 ? RAD_U5 : RAD_U4, { N, K }, RAD_ACCESS_PER_TOKEN,
                           shard, grp, parts, np);
            ws = decl_view(b, nm.f("%s.scale", base), wn, "scale,zero", RAD_F16, { N, K },
                           RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        } else {
            w  = decl_view(b, wn, nullptr, "codes", RAD_I8, { N, K }, RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
            ws = decl_view(b, nm.f("%s.scale", base), wn, "scale", RAD_BF16, { N, K / RAD_SCALE_GROUP },
                           RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        }
        if (!w || !ws) return RAD_E_INVAL;
        /* not an a4 linear's pair: below its decode band it writes none */
        if (in_from && in_from->grouped() && !in_from->a4 && in_from->q8 && in_from->K == K) {
            q8 = in_from->q8;
            s8 = in_from->s8;
            shared_in = true;
        } else {
            q8 = decl_b(b, nm.f("%s.q8", base), RAD_I8,  { g.max_tok, K });
            s8 = decl_b(b, nm.f("%s.s8", base), RAD_F32, { g.max_tok, K / RAD_SCALE_GROUP });
            if (!q8 || !s8) return RAD_E_INVAL;
            op_q = decl_quant_act(b, "quant_act_i8g", g.max_tok, K, RAD_SCALE_GROUP, a, q8, s8);
            if (!op_q) return RAD_E_INVAL;
        }
        op = decl_gemm_q(b, g.max_tok, N, K, RAD_SCALE_GROUP,
                         w5 ? "w5a8i8" : a4 ? "w4a8i8_asym" : "i8a8", w, ws, { q8, s8 }, y);
        if (!op) return RAD_E_INVAL;
        if (a4) {
            a4_split = std::min<int64_t>(kA4Split, g.max_tok);
            a16 = decl_b(b, nm.f("%s.a16", base), RAD_F16, { a4_split, K });
            if (!a16) return RAD_E_INVAL;
            op_a16 = cast_op(b, a4_split, K, g.dtype, "f16", a, a16);
            op_dec = decl_gemm_q(b, a4_split, N, K, RAD_SCALE_GROUP, w5 ? "w5a16" : "w4a16_asym", w,
                                 ws, { a16 }, y);
            if (!op_a16 || !op_dec) return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    if (known && linear_is_grid_w4(enc)) {
        if (N % 16 || K % 128) {
            fprintf(stderr, "radiance: '%s' is %lldx%lld per rank; a w4 weight takes rows in "
                            "16s and K in whole 128-column scale groups.\n", base,
                    (long long)N, (long long)K);
            return RAD_E_INVAL;
        }
        const char* sn = nm.f("%s.scale", base);
        w  = decl_view(b, wn, nullptr, "codes", cdt, { N, K }, RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        ws = decl_view(b, sn, wn, "scale", RAD_F16, { N, K / 128 }, RAD_ACCESS_PER_TOKEN, shard, grp, parts, np);
        if (!w || !ws) return RAD_E_INVAL;
        if (in_from && in_from->quant && in_from->q8 && in_from->K == K) {
            q8 = in_from->q8;
            s8 = in_from->s8;
            shared_in = true;
        } else {
            q8 = decl_b(b, nm.f("%s.q8", base), RAD_I8,  { g.max_tok, K });
            s8 = decl_b(b, nm.f("%s.s8", base), RAD_F32, { g.max_tok, 1 });
        }
        if (!q8 || !s8) return RAD_E_INVAL;
        /* quant_act_i8, not quant_act_i8g: the w4a8 and w8a8 GEMMs read codes in the int8 WMMA's
         * step order with one f32 scale a row (docs/OPS.md). quant_act_i8g writes row-major codes
         * with a scale per (row, group) for i8a8; paired with these GEMMs it produces NaN logits.
         * `group` only sizes the optional code sums, which this symmetric grid does not take. */
        if (!shared_in)
            op_q = decl_quant_act(b, "quant_act_i8", g.max_tok, K, 128, a, q8, s8);
        op = decl_gemm_q(b, g.max_tok, N, K, 128, cdt == RAD_I8 ? "w8a8" : "w4a8", w, ws,
                         { q8, s8 }, y);
        quant = true;
        return ((op_q || shared_in) && op) ? RAD_OK : RAD_E_INVAL;
    }

    char en[256];
    rad_enc_format(&enc, en, sizeof en);
    /* Rotated i8a8h encodings are served only as a whole trunk, decided by layer 0's q. */
    if (known && linear_is_w8h(enc)) {
        fprintf(stderr, "radiance: '%s' is a rotated i8a8h weight (%s), but layer 0's attn_q "
                        "does not select a matching whole-trunk path\n", wn, en);
        return RAD_E_DTYPE;
    }
    fprintf(stderr, "radiance: '%s' is %s, and this model's linears are plain bf16, w4a8, w8a8, "
                    "int8 a 128 (i8a8) or asymmetric int4 or int5 a 128 -- none matches\n", wn, en);
    return RAD_E_DTYPE;
}

inline void G4Linear::step(RadCtx* c, rad_buf a, rad_buf y, int64_t T) const {
    if (quant) {
        /* Quantise the bf16 activation into the int8 pair, then run the GEMM. quant_act_i8 takes
         * x, q, scale, asum; `asum` (the per-group row sums asymmetric grids subtract) is absent on
         * this symmetric grid and passed as a null tensor, since operands are positional. */
        if (!shared_in)
            RAD_ISSUE_N(c, op_q, T, brows(a, T), brows(q8, T), brows(s8, T), RAD_NONE);
        gemm(c, y, T);
    } else if (a4 && T <= a4_split) {
        /* the decode band: f16 copy of the input, the skinny kernel; operands as LinearQ's w4 */
        RAD_ISSUE_N(c, op_a16, T, brows(a, T), brows(a16, T));
        RAD_ISSUE_N(c, op_dec, T, brows(a16, T), RAD_NONE, RAD_W(w), RAD_W(ws), brows(y, T),
                    RAD_NONE, RAD_NONE);
    } else if (grouped()) {
        /* quant_act_i8g takes x, q, scale: no optional `asum`. */
        if (!shared_in)
            RAD_ISSUE_N(c, op_q, T, brows(a, T), brows(q8, T), brows(s8, T));
        gemm(c, y, T);
    } else
        RAD_ISSUE(c, op, brows(a, T), RAD_W(w), brows(y, T));
}

inline void G4Linear::gemm(RadCtx* c, rad_buf y, int64_t T) const {
    if (a4 && T <= a4_split) {
        /* the decode band reads no pair: the junction wrote the norm output into `in` instead */
        RAD_ISSUE_N(c, op_a16, T, brows(in, T), brows(a16, T));
        RAD_ISSUE_N(c, op_dec, T, brows(a16, T), RAD_NONE, RAD_W(w), RAD_W(ws), brows(y, T),
                    RAD_NONE, RAD_NONE);
        return;
    }
    RAD_ISSUE_N(c, op, T, brows(q8, T), brows(s8, T), RAD_W(w), RAD_W(ws),
                brows(y, T), RAD_NONE, RAD_NONE);
}

inline void G4Linear::step_rows(RadCtx* c, rad_buf a, rad_buf y, int64_t r0, int64_t n) const {
    if (a4 && n <= a4_split) {
        RAD_ISSUE_N(c, op_a16, n, brow_slice(a, r0, n, K), brows(a16, n));
        RAD_ISSUE_N(c, op_dec, n, brows(a16, n), RAD_NONE, RAD_W(w), RAD_W(ws),
                    brow_slice(y, r0, n, N), RAD_NONE, RAD_NONE);
        return;
    }
    if (!quant && !grouped()) {
        RAD_ISSUE_N(c, op, n, brow_slice(a, r0, n, K), RAD_W(w), brow_slice(y, r0, n, N));
        return;
    }
    if (!shared_in && grouped())
        RAD_ISSUE_N(c, op_q, n, brow_slice(a, r0, n, K), brow_slice(q8, r0, n, K),
                    brow_slice(s8, r0, n, scale_w()));
    else if (!shared_in)
        RAD_ISSUE_N(c, op_q, n, brow_slice(a, r0, n, K), brow_slice(q8, r0, n, K),
                    brow_slice(s8, r0, n, 1), RAD_NONE);
    gemm_rows(c, y, r0, n);
}

/* A slice of the prefill overlap only, which is above every decode band (kOverlapRows). */
inline void G4Linear::gemm_rows(RadCtx* c, rad_buf y, int64_t r0, int64_t n) const {
    RAD_ISSUE_N(c, op, n, brow_slice(q8, r0, n, K), brow_slice(s8, r0, n, scale_w()), RAD_W(w),
                RAD_W(ws), brow_slice(y, r0, n, N), RAD_NONE, RAD_NONE);
}
