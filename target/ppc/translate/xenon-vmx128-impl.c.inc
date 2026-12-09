/*
 * Xbox 360 VMX128: translate-time code for the common forms.
 *
 * xenon_vmx128_op() decodes at translation; loads/stores, logic,
 * splats/merges/word permutes become inline TCG and the float ops call
 * their per-op helpers on register pointers.  Everything else still goes
 * through the generic runtime-decoding helper (xenon_vmx128.c).
 * X360_VMX128_TCG=0 sends everything to the generic helper.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

static int x128_off(unsigned n)
{
    return n < 32
               ? avr_full_offset(n)
               : offsetof(CPUPPCState, vmx128) + (n - 32) * sizeof(ppc_avr_t);
}

/* ISA word i (0 = most significant) of VR n */
static int x128_w(unsigned n, int i)
{
    ppc_avr_t t;
    return x128_off(n) + (int)((uintptr_t)&t.VsrW(i) - (uintptr_t)&t);
}

static TCGv_ptr x128_ptr(unsigned n)
{
    TCGv_ptr p = tcg_temp_new_ptr();
    tcg_gen_addi_ptr(p, tcg_env, x128_off(n));
    return p;
}

/* VR at env offset ofs as (most, least significant) 64-bit halves */
static void x128_ld_hl(TCGv_i64 hi, TCGv_i64 lo, int ofs)
{
    TCGv_i128 q = tcg_temp_new_i128();
    tcg_gen_ld_i128(q, tcg_env, ofs);
    tcg_gen_extr_i128_i64(lo, hi, q);
}

static void x128_st_hl(int ofs, TCGv_i64 hi, TCGv_i64 lo)
{
    TCGv_i128 q = tcg_temp_new_i128();
    tcg_gen_concat_i64_i128(q, lo, hi);
    tcg_gen_st_i128(q, tcg_env, ofs);
}

static bool x128_tcg_enabled(void)
{
    static int en = -1;
    if (en < 0) {
        const char *s = getenv("X360_VMX128_TCG");
        en = !s || atoi(s) != 0;
    }
    return en;
}

static bool gen_xenon_vmx128(DisasContext *ctx, uint32_t insn, int op)
{
    unsigned vd = ((insn >> 21) & 31) | ((insn >> 2) & 3) << 5;
    unsigned va = ((insn >> 16) & 31) | ((insn >> 5) & 1) << 5 |
                  ((insn >> 10) & 1) << 6;
    unsigned vb = ((insn >> 11) & 31) | (insn & 3) << 5;
    unsigned uimm = (insn >> 16) & 31;
    unsigned gra = (insn >> 16) & 31, grb = (insn >> 11) & 31;
    int dofs = x128_off(vd), aofs = x128_off(va), bofs = x128_off(vb);
    TCGv_i32 w[4];
    TCGv ea;
    TCGv_i128 q;

    if (!x128_tcg_enabled()) {
        return false;
    }
    switch (op) {
    case X_LVX:
    case X_LVEWX:           /* the generic helper loads the quadword too */
    case X_STVX:
        gen_set_access_type(ctx, ACCESS_INT);
        ea = do_ea_calc(ctx, gra, cpu_gpr[grb]);
        tcg_gen_andi_tl(ea, ea, ~0xf);
        q = tcg_temp_new_i128();
        if (op == X_STVX) {
            tcg_gen_ld_i128(q, tcg_env, dofs);
            tcg_gen_qemu_st_i128(q, ea, ctx->mem_idx,
                                 DEF_MEMOP(MO_128 | MO_ATOM_IFALIGN_PAIR));
        } else {
            tcg_gen_qemu_ld_i128(q, ea, ctx->mem_idx,
                                 DEF_MEMOP(MO_128 | MO_ATOM_IFALIGN_PAIR));
            tcg_gen_st_i128(q, tcg_env, dofs);
        }
        return true;
    case X_LVSL:
    case X_LVSR: {
        /* bytes sh+i (lvsl) or 16-sh+i (lvsr); no carries between bytes */
        TCGv_i64 sh = tcg_temp_new_i64(), hi = tcg_temp_new_i64();
        TCGv_i64 lo = tcg_temp_new_i64();
        ea = do_ea_calc(ctx, gra, cpu_gpr[grb]);
        tcg_gen_andi_i64(sh, ea, 15);
        tcg_gen_muli_i64(sh, sh, 0x0101010101010101ull);
        if (op == X_LVSL) {
            tcg_gen_addi_i64(hi, sh, 0x0001020304050607ull);
            tcg_gen_addi_i64(lo, sh, 0x08090a0b0c0d0e0full);
        } else {
            tcg_gen_subfi_i64(hi, 0x1011121314151617ull, sh);
            tcg_gen_subfi_i64(lo, 0x18191a1b1c1d1e1full, sh);
        }
        x128_st_hl(dofs, hi, lo);
        return true;
    }
    case X_LVLX:
    case X31_LVLX:
    case X_LVRX:
    case X31_LVRX: {
        /*
         * One aligned 128-bit load on the inline TLB path, then a variable
         * 128-bit shift: lvlx = block << 8*sh (bytes ea..end, left
         * justified), lvrx = sh ? block >> 8*(16-sh) : 0.
         */
        bool left = op == X_LVLX || op == X31_LVLX;
        TCGv_i64 hi = tcg_temp_new_i64(), lo = tcg_temp_new_i64();
        TCGv_i64 s = tcg_temp_new_i64(), s6 = tcg_temp_new_i64();
        TCGv_i64 t = tcg_temp_new_i64(), u = tcg_temp_new_i64();
        TCGv_i64 ah = tcg_temp_new_i64(), al = tcg_temp_new_i64();
        TCGv_i64 bh = tcg_temp_new_i64(), bl = tcg_temp_new_i64();
        TCGv_i64 zero = tcg_constant_i64(0), c64 = tcg_constant_i64(64);
        TCGv blk = tcg_temp_new();

        if (op >= X31_LVLX) {
            dofs = x128_off((insn >> 21) & 31);
        }
        gen_set_access_type(ctx, ACCESS_INT);
        ea = do_ea_calc(ctx, gra, cpu_gpr[grb]);
        tcg_gen_andi_tl(blk, ea, ~0xf);
        q = tcg_temp_new_i128();
        tcg_gen_qemu_ld_i128(q, blk, ctx->mem_idx,
                             DEF_MEMOP(MO_128 | MO_ATOM_IFALIGN_PAIR));
        tcg_gen_extr_i128_i64(lo, hi, q);
        tcg_gen_andi_i64(s, ea, 15);
        if (left) {
            tcg_gen_shli_i64(s, s, 3);                  /* 0..120 */
            tcg_gen_andi_i64(s6, s, 63);
            /* s < 64: hi = hi<<s | lo>>1>>(63-s), lo = lo<<s */
            tcg_gen_shl_i64(ah, hi, s6);
            tcg_gen_shri_i64(t, lo, 1);
            tcg_gen_subfi_i64(u, 63, s6);
            tcg_gen_shr_i64(t, t, u);
            tcg_gen_or_i64(ah, ah, t);
            tcg_gen_shl_i64(al, lo, s6);
            /* s >= 64: hi = lo<<(s-64), lo = 0 */
            tcg_gen_shl_i64(bh, lo, s6);
            tcg_gen_movcond_i64(TCG_COND_LTU, hi, s, c64, ah, bh);
            tcg_gen_movcond_i64(TCG_COND_LTU, lo, s, c64, al, zero);
        } else {
            TCGv_i64 sh = tcg_temp_new_i64();
            tcg_gen_mov_i64(sh, s);
            tcg_gen_subfi_i64(s, 16, s);
            tcg_gen_shli_i64(s, s, 3);                  /* 8..128 */
            tcg_gen_andi_i64(s6, s, 63);
            /* s < 64: lo = lo>>s | hi<<1<<(63-s), hi = hi>>s */
            tcg_gen_shr_i64(al, lo, s6);
            tcg_gen_shli_i64(t, hi, 1);
            tcg_gen_subfi_i64(u, 63, s6);
            tcg_gen_shl_i64(t, t, u);
            tcg_gen_or_i64(al, al, t);
            tcg_gen_shr_i64(ah, hi, s6);
            /* s >= 64: lo = hi>>(s-64), hi = 0 */
            tcg_gen_shr_i64(bl, hi, s6);
            tcg_gen_movcond_i64(TCG_COND_LTU, lo, s, c64, al, bl);
            tcg_gen_movcond_i64(TCG_COND_LTU, hi, s, c64, ah, zero);
            /* sh == 0: nothing before ea in its block */
            tcg_gen_movcond_i64(TCG_COND_EQ, lo, sh, zero, zero, lo);
            tcg_gen_movcond_i64(TCG_COND_EQ, hi, sh, zero, zero, hi);
        }
        x128_st_hl(dofs, hi, lo);
        return true;
    }
    case X_STVLX:
    case X31_STVLX:
    case X_STVRX:
    case X31_STVRX:
    case X_STVEWX: {
        unsigned src = op >= X31_LVLX ? (insn >> 21) & 31 : vd;
        unsigned mode = op == X_STVEWX ? 2 :
                        (op == X_STVLX || op == X31_STVLX) ? 0 : 1;
        gen_set_access_type(ctx, ACCESS_INT);
        ea = do_ea_calc(ctx, gra, cpu_gpr[grb]);
        gen_helper_xenon_stvx128(tcg_env, x128_ptr(src), ea,
                                 tcg_constant_i32(mode));
        return true;
    }
    case X_VSLDOI: {
        /* (VA:VB) << 8*sh, top 128 bits; sh is an immediate */
        unsigned sh = (insn >> 6) & 0xf, idx = sh >> 3, bs = (sh & 7) * 8;
        TCGv_i64 wd[4], hi = tcg_temp_new_i64(), lo = tcg_temp_new_i64();
        for (int i = 0; i < 4; i++) {
            wd[i] = tcg_temp_new_i64();
        }
        x128_ld_hl(wd[0], wd[1], aofs);
        x128_ld_hl(wd[2], wd[3], bofs);
        if (bs) {
            tcg_gen_extract2_i64(hi, wd[idx + 1], wd[idx], 64 - bs);
            tcg_gen_extract2_i64(lo, wd[idx + 2], wd[idx + 1], 64 - bs);
        } else {
            tcg_gen_mov_i64(hi, wd[idx]);
            tcg_gen_mov_i64(lo, wd[idx + 1]);
        }
        x128_st_hl(dofs, hi, lo);
        return true;
    }
    case X_VAND:
        tcg_gen_gvec_and(MO_64, dofs, aofs, bofs, 16, 16);
        return true;
    case X_VANDC:
        tcg_gen_gvec_andc(MO_64, dofs, aofs, bofs, 16, 16);
        return true;
    case X_VNOR:
        tcg_gen_gvec_nor(MO_64, dofs, aofs, bofs, 16, 16);
        return true;
    case X_VOR:
        tcg_gen_gvec_or(MO_64, dofs, aofs, bofs, 16, 16);
        return true;
    case X_VXOR:
        tcg_gen_gvec_xor(MO_64, dofs, aofs, bofs, 16, 16);
        return true;
    case X_VSEL:            /* VD = (VA & ~VD) | (VB & VD) */
        tcg_gen_gvec_bitsel(MO_64, dofs, dofs, bofs, aofs, 16, 16);
        return true;
    case X_VSPLTW:
        tcg_gen_gvec_dup_mem(MO_32, dofs, x128_w(vb, uimm & 3), 16, 16);
        return true;
    case X_VSPLTISW:
        tcg_gen_gvec_dup_imm(MO_32, dofs, 16, 16, sextract32(uimm, 0, 5));
        return true;
    case X_VMRGHW:
    case X_VMRGLW: {
        int base = op == X_VMRGHW ? 0 : 2;
        for (int i = 0; i < 4; i++) {
            w[i] = tcg_temp_new_i32();
            tcg_gen_ld_i32(w[i], tcg_env,
                           x128_w(i & 1 ? vb : va, base + (i >> 1)));
        }
        for (int i = 0; i < 4; i++) {
            tcg_gen_st_i32(w[i], tcg_env, x128_w(vd, i));
        }
        return true;
    }
    case X_VPERMWI: {
        unsigned p = ((insn >> 16) & 31) | ((insn >> 6) & 7) << 5;
        for (int i = 0; i < 4; i++) {
            w[i] = tcg_temp_new_i32();
            tcg_gen_ld_i32(w[i], tcg_env, x128_w(vb, (p >> (6 - 2 * i)) & 3));
        }
        for (int i = 0; i < 4; i++) {
            tcg_gen_st_i32(w[i], tcg_env, x128_w(vd, i));
        }
        return true;
    }
    case X_VRLIMI: {
        unsigned rot = (insn >> 6) & 3;
        for (int i = 0; i < 4; i++) {
            w[i] = NULL;
            if (uimm & (8 >> i)) {
                w[i] = tcg_temp_new_i32();
                tcg_gen_ld_i32(w[i], tcg_env, x128_w(vb, (i + rot) & 3));
            }
        }
        for (int i = 0; i < 4; i++) {
            if (w[i]) {
                tcg_gen_st_i32(w[i], tcg_env, x128_w(vd, i));
            }
        }
        return true;
    }
    case X_VADDFP:
        gen_helper_vaddfp(tcg_env, x128_ptr(vd), x128_ptr(va), x128_ptr(vb));
        return true;
    case X_VSUBFP:
        gen_helper_vsubfp(tcg_env, x128_ptr(vd), x128_ptr(va), x128_ptr(vb));
        return true;
    case X_VMULFP:
        gen_helper_xenon_vmulfp(tcg_env, x128_ptr(vd), x128_ptr(va),
                                x128_ptr(vb));
        return true;
    case X_VMADDFP:         /* VD = VA * VB + VD */
        gen_helper_vmaddfp(tcg_env, x128_ptr(vd), x128_ptr(va),
                           x128_ptr(vd), x128_ptr(vb));
        return true;
    case X_VMADDCFP:        /* VD = VA * VD + VB */
        gen_helper_vmaddfp(tcg_env, x128_ptr(vd), x128_ptr(va),
                           x128_ptr(vb), x128_ptr(vd));
        return true;
    case X_VNMSUBFP:        /* VD = -(VA * VB - VD) */
        gen_helper_vnmsubfp(tcg_env, x128_ptr(vd), x128_ptr(va),
                            x128_ptr(vd), x128_ptr(vb));
        return true;
    case X_VMSUM3FP:
    case X_VMSUM4FP:
        gen_helper_xenon_vmsum(tcg_env, x128_ptr(vd), x128_ptr(va),
                               x128_ptr(vb),
                               tcg_constant_i32(op == X_VMSUM3FP ? 3 : 4));
        return true;
    case X_VPERM:
        gen_helper_VPERM(x128_ptr(vd), x128_ptr(va), x128_ptr(vb),
                         x128_ptr((insn >> 6) & 7));
        return true;
    case X_VREFP:
        gen_helper_vrefp(tcg_env, x128_ptr(vd), x128_ptr(vb));
        return true;
    case X_VRSQRTEFP:
        gen_helper_vrsqrtefp(tcg_env, x128_ptr(vd), x128_ptr(vb));
        return true;
    }
    return false;
}
