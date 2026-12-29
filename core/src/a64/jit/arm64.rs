//! AArch64 instruction encoder, register-field decoder/rewriter, and cache maintenance
//! for the AArch64-to-AArch64 translator.
//!
//! Host `x18` (Darwin platform register) and host `sp` are never used for guest state,
//! so the same register convention works on both Linux ARM64 and Apple Silicon macOS.
use super::super::cpu::Cpu;
use std::mem::offset_of;

/// Host register holding `*mut Cpu`.
pub const CPU_REG: u8 = 28;
/// Host register holding the remaining slice budget (`Cpu::left`).
pub const LEFT_REG: u8 = 27;
/// Scratch registers reserved for instruction rewriting, literal materialization, and dispatch.
pub const SCR0: u8 = 16;
pub const SCR1: u8 = 17;
pub const SCR2: u8 = 26;
pub const SCRATCHES: [u8; 3] = [SCR0, SCR1, SCR2];

/// Guest GPRs kept 1:1 in host registers inside translated units (excludes x16..x18, x26..x28, x31).
pub const DIRECT_REGS: [u8; 25] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    19, 20, 21, 22, 23, 24, 25,
    29, 30,
];

/// Bitmask of `DIRECT_REGS`.
pub const DIRECT_MASK: u32 = 0x63ff_ffff & !(1 << 16 | 1 << 17 | 1 << 18 | 1 << 26 | 1 << 27 | 1 << 28);

/// True if host register `r` cannot directly hold a guest register (reserved or `sp`/`xzr`).
#[inline(always)]
pub const fn is_reserved(r: u8) -> bool {
    matches!(r, 16 | 17 | 18 | 26 | 27 | 28 | 31)
}

/// Byte offset of guest GPR `r` (0..=30 -> `Cpu.x[r]`, 31 -> `Cpu.sp`) from `CPU_REG`.
#[inline(always)]
pub const fn x_off(r: u8) -> i32 {
    if r == 31 { offset_of!(Cpu, sp) as i32 } else { (offset_of!(Cpu, x) + r as usize * 8) as i32 }
}

/// Byte offset of guest SIMD register `v` (0..=31) from `CPU_REG`.
#[inline(always)]
pub const fn v_off(v: u8) -> i32 {
    (offset_of!(Cpu, v) + v as usize * 16) as i32
}

/// Wait-free D-cache clean on `rw` and I-cache invalidate on `rx` for `[0, len)`.
#[inline]
pub fn clear_cache(rw: usize, rx: usize, len: usize) {
    if len == 0 { return; }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let ctr: u64;
        core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
        let dline = 4usize << ((ctr >> 16) & 0xf);
        let iline = 4usize << (ctr & 0xf);
        let mut p = rw & !(dline - 1);
        let de = rw.wrapping_add(len);
        while p < de {
            core::arch::asm!("dc cvau, {}", in(reg) p, options(nostack, preserves_flags));
            p = p.wrapping_add(dline);
        }
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        let mut q = rx & !(iline - 1);
        let ie = rx.wrapping_add(len);
        while q < ie {
            core::arch::asm!("ic ivau, {}", in(reg) q, options(nostack, preserves_flags));
            q = q.wrapping_add(iline);
        }
        core::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (rw, rx, len);
}

/// Minimal AArch64 machine-code emitter.
pub struct Asm {
    pub b: Vec<u8>,
    pub base: u64,
}

impl Asm {
    pub fn new(base: u64) -> Asm { Asm { b: Vec::with_capacity(256), base } }
    #[inline(always)] pub fn off(&self) -> usize { self.b.len() }
    #[inline(always)] pub fn here(&self) -> u64 { self.base + self.b.len() as u64 }
    #[inline(always)] pub fn w(&mut self, ins: u32) { self.b.extend_from_slice(&ins.to_le_bytes()); }
    #[inline(always)] pub fn u32(&mut self, v: u32) { self.w(v); }
    #[inline(always)] pub fn i32(&mut self, v: i32) { self.w(v as u32); }
    #[inline(always)] pub fn u64(&mut self, v: u64) { self.b.extend_from_slice(&v.to_le_bytes()); }
    #[inline(always)] pub fn put_at(&mut self, at: usize, ins: u32) { self.b[at..at + 4].copy_from_slice(&ins.to_le_bytes()); }

    /// ORR Xd, XZR, Xm
    #[inline(always)] pub fn mov_x(&mut self, rd: u8, rm: u8) { self.w(0xaa00_03e0 | (rm as u32) << 16 | rd as u32); }
    #[inline(always)] pub fn movz_x(&mut self, rd: u8, imm16: u16, hw: u8) { self.w(0xd280_0000 | (hw as u32) << 21 | (imm16 as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn movk_x(&mut self, rd: u8, imm16: u16, hw: u8) { self.w(0xf280_0000 | (hw as u32) << 21 | (imm16 as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn movn_x(&mut self, rd: u8, imm16: u16, hw: u8) { self.w(0x9280_0000 | (hw as u32) << 21 | (imm16 as u32) << 5 | rd as u32); }

    /// Materialize any 64-bit constant into `rd` without touching flags.
    pub fn movi(&mut self, rd: u8, v: u64) {
        let h = [v as u16, (v >> 16) as u16, (v >> 32) as u16, (v >> 48) as u16];
        let ones = h.iter().filter(|&&x| x == 0xffff).count();
        let zeros = h.iter().filter(|&&x| x == 0).count();
        if ones > zeros {
            let first = h.iter().position(|&x| x != 0xffff).unwrap_or(0);
            self.movn_x(rd, !h[first], first as u8);
            for k in 0..4 { if k != first && h[k] != 0xffff { self.movk_x(rd, h[k], k as u8); } }
        } else {
            let first = h.iter().position(|&x| x != 0).unwrap_or(0);
            self.movz_x(rd, h[first], first as u8);
            for k in 0..4 { if k != first && h[k] != 0 { self.movk_x(rd, h[k], k as u8); } }
        }
    }

    /// Unsigned-offset loads/stores (never touch flags).
    #[inline(always)] pub fn ldr_x(&mut self, rt: u8, rn: u8, off: i32) { assert!(off >= 0 && off & 7 == 0 && (off >> 3) < 4096); self.w(0xf940_0000 | ((off as u32) >> 3) << 10 | (rn as u32) << 5 | rt as u32); }
    #[inline(always)] pub fn str_x(&mut self, rt: u8, rn: u8, off: i32) { assert!(off >= 0 && off & 7 == 0 && (off >> 3) < 4096); self.w(0xf900_0000 | ((off as u32) >> 3) << 10 | (rn as u32) << 5 | rt as u32); }
    #[inline(always)] pub fn ldr_w(&mut self, rt: u8, rn: u8, off: i32) { assert!(off >= 0 && off & 3 == 0 && (off >> 2) < 4096); self.w(0xb940_0000 | ((off as u32) >> 2) << 10 | (rn as u32) << 5 | rt as u32); }
    #[inline(always)] pub fn str_w(&mut self, rt: u8, rn: u8, off: i32) { assert!(off >= 0 && off & 3 == 0 && (off >> 2) < 4096); self.w(0xb900_0000 | ((off as u32) >> 2) << 10 | (rn as u32) << 5 | rt as u32); }
    #[inline(always)] pub fn ldrh(&mut self, rt: u8, rn: u8, off: i32) { assert!(off >= 0 && off & 1 == 0 && (off >> 1) < 4096); self.w(0x7940_0000 | ((off as u32) >> 1) << 10 | (rn as u32) << 5 | rt as u32); }
    #[inline(always)] pub fn strh(&mut self, rt: u8, rn: u8, off: i32) { assert!(off >= 0 && off & 1 == 0 && (off >> 1) < 4096); self.w(0x7900_0000 | ((off as u32) >> 1) << 10 | (rn as u32) << 5 | rt as u32); }
    #[inline(always)] pub fn ldr_q(&mut self, vt: u8, rn: u8, off: i32) { assert!(off >= 0 && off & 15 == 0 && (off >> 4) < 4096); self.w(0x3dc0_0000 | ((off as u32) >> 4) << 10 | (rn as u32) << 5 | vt as u32); }
    #[inline(always)] pub fn str_q(&mut self, vt: u8, rn: u8, off: i32) { assert!(off >= 0 && off & 15 == 0 && (off >> 4) < 4096); self.w(0x3d80_0000 | ((off as u32) >> 4) << 10 | (rn as u32) << 5 | vt as u32); }

    /// LDR Xt, [Xn, Xm, lsl #3] / LDR Wt, [Xn, Xm, lsl #2]
    #[inline(always)] pub fn ldr_x_reg(&mut self, rt: u8, rn: u8, rm: u8) { self.w(0xf860_7800 | (rm as u32) << 16 | (rn as u32) << 5 | rt as u32); }
    #[inline(always)] pub fn ldr_w_reg(&mut self, rt: u8, rn: u8, rm: u8) { self.w(0xb860_7800 | (rm as u32) << 16 | (rn as u32) << 5 | rt as u32); }

    /// Pair loads/stores for prologues/epilogues (`off` in bytes, multiple of 8, -512..=504).
    #[inline(always)] pub fn stp_x(&mut self, rt: u8, rt2: u8, rn: u8, off: i32) { assert!(off & 7 == 0 && (-512..=504).contains(&off)); self.w(0xa900_0000 | (((off >> 3) as u32) & 0x7f) << 15 | (rt2 as u32) << 10 | (rn as u32) << 5 | rt as u32); }
    #[inline(always)] pub fn ldp_x(&mut self, rt: u8, rt2: u8, rn: u8, off: i32) { assert!(off & 7 == 0 && (-512..=504).contains(&off)); self.w(0xa940_0000 | (((off >> 3) as u32) & 0x7f) << 15 | (rt2 as u32) << 10 | (rn as u32) << 5 | rt as u32); }
    #[inline(always)] pub fn stp_x_pre(&mut self, rt: u8, rt2: u8, rn: u8, off: i32) { assert!(off & 7 == 0 && (-512..=504).contains(&off)); self.w(0xa980_0000 | (((off >> 3) as u32) & 0x7f) << 15 | (rt2 as u32) << 10 | (rn as u32) << 5 | rt as u32); }
    #[inline(always)] pub fn ldp_x_post(&mut self, rt: u8, rt2: u8, rn: u8, off: i32) { assert!(off & 7 == 0 && (-512..=504).contains(&off)); self.w(0xa8c0_0000 | (((off >> 3) as u32) & 0x7f) << 15 | (rt2 as u32) << 10 | (rn as u32) << 5 | rt as u32); }
    #[inline(always)] pub fn stp_d(&mut self, vt: u8, vt2: u8, rn: u8, off: i32) { assert!(off & 7 == 0 && (-512..=504).contains(&off)); self.w(0x6d00_0000 | (((off >> 3) as u32) & 0x7f) << 15 | (vt2 as u32) << 10 | (rn as u32) << 5 | vt as u32); }
    #[inline(always)] pub fn ldp_d(&mut self, vt: u8, vt2: u8, rn: u8, off: i32) { assert!(off & 7 == 0 && (-512..=504).contains(&off)); self.w(0x6d40_0000 | (((off >> 3) as u32) & 0x7f) << 15 | (vt2 as u32) << 10 | (rn as u32) << 5 | vt as u32); }

    /// Non-flag-setting arithmetic/logical helpers.
    #[inline(always)] pub fn add_imm_x(&mut self, rd: u8, rn: u8, imm12: u32) { assert!(imm12 < 4096); self.w(0x9100_0000 | imm12 << 10 | (rn as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn sub_imm_x(&mut self, rd: u8, rn: u8, imm12: u32) { assert!(imm12 < 4096); self.w(0xd100_0000 | imm12 << 10 | (rn as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn add_imm_w(&mut self, rd: u8, rn: u8, imm12: u32) { assert!(imm12 < 4096); self.w(0x1100_0000 | imm12 << 10 | (rn as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn sub_imm_w(&mut self, rd: u8, rn: u8, imm12: u32) { assert!(imm12 < 4096); self.w(0x5100_0000 | imm12 << 10 | (rn as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn add_x(&mut self, rd: u8, rn: u8, rm: u8) { self.w(0x8b00_0000 | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn sub_x(&mut self, rd: u8, rn: u8, rm: u8) { self.w(0xcb00_0000 | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn sub_w(&mut self, rd: u8, rn: u8, rm: u8) { self.w(0x4b00_0000 | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn eor_x(&mut self, rd: u8, rn: u8, rm: u8) { self.w(0xca00_0000 | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn and_x(&mut self, rd: u8, rn: u8, rm: u8) { self.w(0x8a00_0000 | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn and_w(&mut self, rd: u8, rn: u8, rm: u8) { self.w(0x0a00_0000 | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn orr_x(&mut self, rd: u8, rn: u8, rm: u8) { self.w(0xaa00_0000 | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32); }
    #[inline(always)] pub fn mul_w(&mut self, rd: u8, rn: u8, rm: u8) { self.w(0x1b00_7c00 | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32); }
    /// UBFM Xd, Xn, #shift, #63 (LSR Xd, Xn, #shift)
    #[inline(always)] pub fn lsr_imm_x(&mut self, rd: u8, rn: u8, sh: u8) { self.w(0xd340_fc00 | (sh as u32) << 16 | (rn as u32) << 5 | rd as u32); }
    /// UBFM Wd, Wn, #shift, #31 (LSR Wd, Wn, #shift)
    #[inline(always)] pub fn lsr_imm_w(&mut self, rd: u8, rn: u8, sh: u8) { self.w(0x5300_7c00 | (sh as u32) << 16 | (rn as u32) << 5 | rd as u32); }
    /// UBFM Xd, Xn, #(-sh & 63), #(63 - sh) (LSL Xd, Xn, #sh)
    #[inline(always)] pub fn lsl_imm_x(&mut self, rd: u8, rn: u8, sh: u8) { let r = (64 - sh as u32) & 63; let s = 63 - sh as u32; self.w(0xd340_0000 | r << 16 | s << 10 | (rn as u32) << 5 | rd as u32); }

    /// AND Wd, Wn, #0x1ffc (11 ones shifted left by 2: N=0, immr=30, imms=10)
    #[inline(always)] pub fn and_near_w(&mut self, rd: u8, rn: u8) { self.w(0x121e_2800 | (rn as u32) << 5 | rd as u32); }

    /// Flag-setting comparisons (used inside stubs only, never while guest NZCV is live).
    #[inline(always)] pub fn cmp_x(&mut self, rn: u8, rm: u8) { self.w(0xeb00_001f | (rm as u32) << 16 | (rn as u32) << 5); }
    #[inline(always)] pub fn cmp_w(&mut self, rn: u8, rm: u8) { self.w(0x6b00_001f | (rm as u32) << 16 | (rn as u32) << 5); }
    #[inline(always)] pub fn tst_imm_x(&mut self, rn: u8, n_immr_imms: u32) { self.w(0xf200_001f | n_immr_imms << 10 | (rn as u32) << 5); }

    /// Branches & calls.
    #[inline(always)] pub fn br(&mut self, rn: u8) { self.w(0xd61f_0000 | (rn as u32) << 5); }
    #[inline(always)] pub fn blr(&mut self, rn: u8) { self.w(0xd63f_0000 | (rn as u32) << 5); }
    #[inline(always)] pub fn ret(&mut self) { self.w(0xd65f_03c0); }
    #[inline(always)] pub fn nop(&mut self) { self.w(0xd503_201f); }

    #[inline(always)] pub fn b_to(&mut self, target: u64) { let d = target as i64 - self.here() as i64; self.w(b_enc(d)); }
    #[inline(always)] pub fn bl_to(&mut self, target: u64) { let d = target as i64 - self.here() as i64; self.w(bl_enc(d)); }
    #[inline(always)] pub fn b_cond_to(&mut self, cond: u8, target: u64) { let d = target as i64 - self.here() as i64; self.w(b_cond_enc(cond, d)); }
    #[inline(always)] pub fn cbz_x_to(&mut self, rt: u8, target: u64) { let d = target as i64 - self.here() as i64; self.w(cbz_enc(true, false, rt, d)); }
    #[inline(always)] pub fn cbnz_x_to(&mut self, rt: u8, target: u64) { let d = target as i64 - self.here() as i64; self.w(cbz_enc(true, true, rt, d)); }
    #[inline(always)] pub fn cbz_w_to(&mut self, rt: u8, target: u64) { let d = target as i64 - self.here() as i64; self.w(cbz_enc(false, false, rt, d)); }
    #[inline(always)] pub fn cbnz_w_to(&mut self, rt: u8, target: u64) { let d = target as i64 - self.here() as i64; self.w(cbz_enc(false, true, rt, d)); }
    #[inline(always)] pub fn tbnz_to(&mut self, rt: u8, bit: u8, target: u64) { let d = target as i64 - self.here() as i64; self.w(tbz_enc(true, rt, bit, d)); }
    #[inline(always)] pub fn tbz_to(&mut self, rt: u8, bit: u8, target: u64) { let d = target as i64 - self.here() as i64; self.w(tbz_enc(false, rt, bit, d)); }

    /// System registers for flags and FP control.
    #[inline(always)] pub fn mrs_nzcv(&mut self, rt: u8) { self.w(0xd53b_4200 | rt as u32); }
    #[inline(always)] pub fn msr_nzcv(&mut self, rt: u8) { self.w(0xd51b_4200 | rt as u32); }
    #[inline(always)] pub fn mrs_fpcr(&mut self, rt: u8) { self.w(0xd53b_4400 | rt as u32); }
    #[inline(always)] pub fn msr_fpcr(&mut self, rt: u8) { self.w(0xd51b_4400 | rt as u32); }
    #[inline(always)] pub fn mrs_fpsr(&mut self, rt: u8) { self.w(0xd53b_4420 | rt as u32); }
    #[inline(always)] pub fn msr_fpsr(&mut self, rt: u8) { self.w(0xd51b_4420 | rt as u32); }
}

/// Encode `B <delta_bytes>` (±128 MiB).
#[inline(always)]
pub fn b_enc(delta_bytes: i64) -> u32 {
    assert!(delta_bytes & 3 == 0 && (-(1 << 27)..(1 << 27)).contains(&delta_bytes), "B out of range: {delta_bytes}");
    0x1400_0000 | (((delta_bytes >> 2) as u32) & 0x03ff_ffff)
}

/// Encode `BL <delta_bytes>` (±128 MiB).
#[inline(always)]
pub fn bl_enc(delta_bytes: i64) -> u32 {
    assert!(delta_bytes & 3 == 0 && (-(1 << 27)..(1 << 27)).contains(&delta_bytes), "BL out of range: {delta_bytes}");
    0x9400_0000 | (((delta_bytes >> 2) as u32) & 0x03ff_ffff)
}

/// True if `delta_bytes` fits in a direct `B`/`BL` (±128 MiB).
#[inline(always)]
pub fn fits_b(delta_bytes: i64) -> bool {
    delta_bytes & 3 == 0 && (-(1 << 27)..(1 << 27)).contains(&delta_bytes)
}

/// Encode `B.cond <delta_bytes>` (±1 MiB).
#[inline(always)]
pub fn b_cond_enc(cond: u8, delta_bytes: i64) -> u32 {
    assert!(delta_bytes & 3 == 0 && (-(1 << 20)..(1 << 20)).contains(&delta_bytes), "B.cond out of range: {delta_bytes}");
    0x5400_0000 | (((delta_bytes >> 2) as u32) & 0x7ffff) << 5 | (cond as u32 & 15)
}

/// Encode `CBZ`/`CBNZ` (±1 MiB).
#[inline(always)]
pub fn cbz_enc(sf: bool, nz: bool, rt: u8, delta_bytes: i64) -> u32 {
    assert!(delta_bytes & 3 == 0 && (-(1 << 20)..(1 << 20)).contains(&delta_bytes), "CBZ out of range: {delta_bytes}");
    0x3400_0000 | (sf as u32) << 31 | (nz as u32) << 24 | (((delta_bytes >> 2) as u32) & 0x7ffff) << 5 | rt as u32
}

/// Encode `TBZ`/`TBNZ` (±32 KiB).
#[inline(always)]
pub fn tbz_enc(nz: bool, rt: u8, bit: u8, delta_bytes: i64) -> u32 {
    assert!(delta_bytes & 3 == 0 && (-(1 << 15)..(1 << 15)).contains(&delta_bytes), "TBZ out of range: {delta_bytes}");
    0x3600_0000 | ((bit as u32 >> 5) & 1) << 31 | (nz as u32) << 24 | ((bit as u32 & 31) << 19) | (((delta_bytes >> 2) as u32) & 0x3fff) << 5 | rt as u32
}

/// How a single GPR bitfield inside an AArch64 instruction is accessed.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Use { R, W, RW }

/// A single GPR operand field at bit offset `shift` (5 bits wide).
#[derive(Clone, Copy, Debug)]
pub struct Field { pub shift: u8, pub use_: Use, pub is_sp: bool }

/// Up to four GPR operand fields to inspect/rewrite when an instruction uses a reserved register.
#[derive(Clone, Copy, Debug)]
pub struct Fields { pub items: [Field; 4], pub len: u8 }

impl Fields {
    pub const EMPTY: Fields = Fields { items: [Field { shift: 0, use_: Use::R, is_sp: false }; 4], len: 0 };
    #[inline(always)] pub fn push(&mut self, shift: u8, use_: Use, is_sp: bool) {
        self.items[self.len as usize] = Field { shift, use_, is_sp };
        self.len += 1;
    }
    #[inline(always)] pub fn slice(&self) -> &[Field] { &self.items[..self.len as usize] }
}

/// What the emitter should do with a decoded AArch64 instruction.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    /// Emit directly (rewriting any operand that touches a reserved register).
    Pass(Fields),
    /// `ADR`/`ADRP` — materialize absolute PC-relative address into `rd`.
    Adr { rd: u8, addr: u64 },
    /// Literal load (`LDR` int/signed/SIMD or `PRFM`).
    LitLoad { rd: u8, addr: u64, v: bool, size: u8 },
    /// `MRS Xt, TPIDR_EL0` or `MSR TPIDR_EL0, Xt`.
    Tpidr { rd: u8, read: bool },
    /// Route through `slow(cpu, pc)` (SVC, BRK, HLT, exclusives, rare sysregs, IC IVAU, etc.).
    Slow,
    /// `DMB`/`DSB`/`ISB` — safe to emit directly.
    Barrier,
    /// Branch/call/ret handled by the unit control-flow emitter.
    Control,
}

/// Classify instruction `i` at guest address `pc`.
pub fn classify(i: u32, pc: u64) -> Kind {
    let f = |entries: &[(u8, Use, bool)]| {
        let mut out = Fields::EMPTY;
        for &(shift, use_, is_sp) in entries { out.push(shift, use_, is_sp); }
        Kind::Pass(out)
    };
    let imm_sext = |v: u64, bits: u32| ((v << (64 - bits)) as i64 >> (64 - bits)) as u64;
    match i >> 25 & 15 {
        // Data processing — immediate
        8 | 9 => match i >> 23 & 7 {
            0 | 1 => {
                // ADR / ADRP
                let immlo = (i >> 29 & 3) as u64;
                let immhi = (i >> 5 & 0x7ffff) as u64;
                let imm = imm_sext(immhi << 2 | immlo, 21);
                let addr = if i >> 31 != 0 { (pc & !0xfff).wrapping_add(imm << 12) } else { pc.wrapping_add(imm) };
                Kind::Adr { rd: (i & 31) as u8, addr }
            }
            2 => {
                // ADD/ADDS/SUB/SUBS (imm): S=1 writes XZR when rd==31; S=0 treats rd==31 as SP
                let s = i >> 29 & 1 != 0;
                f(&[(5, Use::R, true), (0, Use::W, !s)])
            }
            4 => {
                // AND/ORR/EOR/ANDS (imm): ANDS (opc=3) treats rd==31 as XZR; others treat rd==31 as SP
                let is_ands = i >> 29 & 3 == 3;
                f(&[(5, Use::R, false), (0, Use::W, !is_ands)])
            }
            5 => {
                // MOVN / MOVZ / MOVK
                if i >> 29 & 3 == 3 { f(&[(0, Use::RW, false)]) } else { f(&[(0, Use::W, false)]) }
            }
            6 => {
                // Bitfield (SBFM/BFM/UBFM): BFM reads rd too
                if i >> 29 & 3 == 1 { f(&[(5, Use::R, false), (0, Use::RW, false)]) } else { f(&[(5, Use::R, false), (0, Use::W, false)]) }
            }
            7 => f(&[(5, Use::R, false), (16, Use::R, false), (0, Use::W, false)]),
            _ => Kind::Slow,
        },
        // Branches, exception generation, system
        10 | 11 => match i >> 29 {
            0 | 1 | 4 | 5 => Kind::Control,
            2 if i >> 24 & 3 == 0 && i >> 4 & 1 == 0 => Kind::Control,
            6 if i >> 25 & 1 != 0 => Kind::Control, // BR/BLR/RET
            6 if i >> 24 & 1 == 0 => Kind::Slow,    // SVC/BRK/HLT/etc.
            6 => {
                let (l, op0, op1, crn, crm, op2) = (i >> 21 & 1, i >> 19 & 3, i >> 16 & 7, i >> 12 & 15, i >> 8 & 15, i >> 5 & 7);
                if i >> 22 & 3 != 0 { return Kind::Slow; }
                match op0 {
                    0 => match crn {
                        // NOP/YIELD/WFE/WFI/SEV/SEVL hints
                        2 => Kind::Barrier,
                        // DSB/DMB/ISB (op2 = 4..=6) are safe barriers; CLREX (op2 = 2) must go to `slow` to clear software Cpu.excl.
                        3 => match op2 { 4..=6 => Kind::Barrier, _ => Kind::Slow },
                        _ => Kind::Slow,
                    },
                    3 if (op1, crn, crm, op2) == (3, 13, 0, 2) => Kind::Tpidr { rd: (i & 31) as u8, read: l == 1 },
                    // MRS/MSR NZCV is hardware-native
                    3 if (op1, crn, crm, op2) == (3, 4, 2, 0) => f(&[(0, if l == 1 { Use::W } else { Use::R }, false)]),
                    _ => Kind::Slow,
                }
            }
            _ => Kind::Slow,
        },
        // Loads and stores
        4 | 6 | 12 | 14 => classify_mem(i, pc),
        // Data processing — register
        5 | 13 => {
            if i >> 28 & 1 == 0 {
                if i >> 24 & 1 == 0 {
                    // Logical (shifted register)
                    return f(&[(5, Use::R, false), (16, Use::R, false), (0, Use::W, false)]);
                }
                if i >> 21 & 1 == 0 {
                    // ADD/ADDS/SUB/SUBS (shifted register)
                    return f(&[(5, Use::R, false), (16, Use::R, false), (0, Use::W, false)]);
                }
                // ADD/ADDS/SUB/SUBS (extended register): rn is always SP; rd is SP when S=0
                let s = i >> 29 & 1 != 0;
                return f(&[(5, Use::R, true), (16, Use::R, false), (0, Use::W, !s)]);
            }
            if i >> 24 & 1 != 0 {
                // 3-source data processing (MADD/MSUB/SMADDL/UMADDL/SMULH/UMULH)
                return match i >> 21 & 7 {
                    0 | 1 | 5 => f(&[(5, Use::R, false), (16, Use::R, false), (10, Use::R, false), (0, Use::W, false)]),
                    2 | 6 => f(&[(5, Use::R, false), (16, Use::R, false), (0, Use::W, false)]),
                    _ => Kind::Slow,
                };
            }
            match i >> 21 & 7 {
                // ADC/ADCS/SBC/SBCS
                0 if i >> 10 & 63 == 0 => f(&[(5, Use::R, false), (16, Use::R, false), (0, Use::W, false)]),
                // CCMN/CCMP
                2 => if i >> 11 & 1 == 0 { f(&[(5, Use::R, false), (16, Use::R, false)]) } else { f(&[(5, Use::R, false)]) },
                // CSEL/CSINC/CSINV/CSNEG
                4 => f(&[(5, Use::R, false), (16, Use::R, false), (0, Use::W, false)]),
                // 2-source (UDIV/SDIV/LSLV/LSRV/ASRV/RORV/CRC32*)
                6 if i >> 30 & 1 == 0 => f(&[(5, Use::R, false), (16, Use::R, false), (0, Use::W, false)]),
                // 1-source (RBIT/REV*/CLZ/CLS); PAC*/AUT* (i >> 16 & 31 == 1) go to `slow` so they stay no-ops like the interpreter
                6 if i >> 16 & 31 == 1 => Kind::Slow,
                6 => f(&[(5, Use::R, false), (0, Use::W, false)]),
                _ => Kind::Slow,
            }
        }
        // Data processing — FP and SIMD
        7 | 15 => classify_simd(i),
        _ => Kind::Slow,
    }
}

fn classify_mem(i: u32, pc: u64) -> Kind {
    let f = |entries: &[(u8, Use, bool)]| {
        let mut out = Fields::EMPTY;
        for &(shift, use_, is_sp) in entries { out.push(shift, use_, is_sp); }
        Kind::Pass(out)
    };
    let v = i >> 26 & 1 != 0;
    let imm_sext = |x: u64, bits: u32| ((x << (64 - bits)) as i64 >> (64 - bits)) as u64;
    match i >> 28 & 3 {
        0 if v => {
            // LD/ST structures (no GPR data regs; only base rn and optional post-index rm)
            let post = i >> 23 & 1 != 0;
            let rm = (i >> 16 & 31) as u8;
            if post && rm != 31 {
                f(&[(5, Use::RW, true), (16, Use::R, false)])
            } else if post {
                f(&[(5, Use::RW, true)])
            } else {
                f(&[(5, Use::R, true)])
            }
        }
        0 => {
            // Exclusives (o2=0) go to `slow` to match software Cpu.excl/Cpu.seen bit-for-bit.
            // Ordered LDAR/STLR (o2=1, o1=0) and CAS (o2=1, o1=1) pass through natively.
            let (o2, l, o1) = (i >> 23 & 1 != 0, i >> 22 & 1 != 0, i >> 21 & 1 != 0);
            if !o2 { return Kind::Slow; }
            if o1 { f(&[(5, Use::R, true), (16, Use::RW, false), (0, Use::R, false)]) }
            else if l { f(&[(5, Use::R, true), (0, Use::W, false)]) }
            else { f(&[(5, Use::R, true), (0, Use::R, false)]) }
        }
        1 => {
            if i >> 24 & 1 != 0 {
                // LDAPUR / STLUR
                if v { return Kind::Slow; }
                let opc = i >> 22 & 3;
                let rt_use = if opc == 0 { Use::R } else { Use::W };
                f(&[(5, Use::R, true), (0, rt_use, false)])
            } else {
                // Literal load (LDR / LDRSW / PRFM)
                let off = imm_sext((i >> 5 & 0x7ffff) as u64, 19) << 2;
                let addr = pc.wrapping_add(off);
                let sz = (i >> 30) as u8;
                if !v && sz == 3 { return Kind::Barrier; } // PRFM literal — treat as no-op
                Kind::LitLoad { rd: (i & 31) as u8, addr, v, size: sz }
            }
        }
        2 => {
            // LDP / STP / LDNP / STNP
            let l = i >> 22 & 1 != 0;
            let wb = i >> 23 & 1 != 0;
            let rn_use = if wb { Use::RW } else { Use::R };
            if v {
                f(&[(5, rn_use, true)])
            } else {
                let tu = if l { Use::W } else { Use::R };
                f(&[(5, rn_use, true), (0, tu, false), (10, tu, false)])
            }
        }
        _ => {
            let (sz, opc) = (i >> 30, i >> 22 & 3);
            let is_store = opc == 0;
            let is_prfm = !v && sz == 3 && opc == 2;
            if i >> 24 & 1 != 0 {
                // Unsigned immediate offset
                if v || is_prfm { f(&[(5, Use::R, true)]) }
                else { f(&[(5, Use::R, true), (0, if is_store { Use::R } else { Use::W }, false)]) }
            } else if i >> 21 & 1 == 0 {
                // Unscaled / pre-index / post-index / unprivileged
                let md = i >> 10 & 3;
                let rn_use = if md & 1 != 0 { Use::RW } else { Use::R };
                if v || is_prfm { f(&[(5, rn_use, true)]) }
                else { f(&[(5, rn_use, true), (0, if is_store { Use::R } else { Use::W }, false)]) }
            } else {
                match i >> 10 & 3 {
                    // Register offset
                    2 => {
                        if v || is_prfm { f(&[(5, Use::R, true), (16, Use::R, false)]) }
                        else { f(&[(5, Use::R, true), (16, Use::R, false), (0, if is_store { Use::R } else { Use::W }, false)]) }
                    }
                    // LSE atomics (o3=0 -> atomic, not PAC)
                    0 if !v && i >> 15 & 1 == 0 && i >> 14 & 1 == 0 => {
                        f(&[(5, Use::R, true), (16, Use::R, false), (0, Use::W, false)])
                    }
                    _ => Kind::Slow,
                }
            }
        }
    }
}

fn classify_simd(i: u32) -> Kind {
    let f = |entries: &[(u8, Use, bool)]| {
        let mut out = Fields::EMPTY;
        for &(shift, use_, is_sp) in entries { out.push(shift, use_, is_sp); }
        Kind::Pass(out)
    };
    match i >> 24 {
        0x1e | 0x9e => {
            if i >> 21 & 1 == 0 {
                // Scalar FP <-> int convert / FMOV GPR <-> FP
                if i >> 16 & 31 < 4 { f(&[(5, Use::R, false)]) } else { f(&[(0, Use::W, false)]) }
            } else {
                match i >> 10 & 3 {
                    0 if i >> 10 & 63 == 0 => match i >> 16 & 7 {
                        2 | 3 | 7 => f(&[(5, Use::R, false)]),
                        6 if i >> 19 & 3 == 3 => f(&[(0, Use::W, false)]),
                        _ => f(&[(0, Use::W, false)]),
                    },
                    _ => Kind::Pass(Fields::EMPTY),
                }
            }
        }
        0x1f => Kind::Pass(Fields::EMPTY),
        0x0e | 0x2e | 0x4e | 0x6e if i >> 21 & 1 == 0 && i >> 15 & 1 == 0 && i >> 10 & 1 == 1 => {
            match (i >> 29 & 1, i >> 11 & 15) {
                (1, _) | (_, 0) => Kind::Pass(Fields::EMPTY),
                (_, 1 | 3) => f(&[(5, Use::R, false)]),
                (_, 5 | 7) => f(&[(0, Use::W, false)]),
                _ => Kind::Slow,
            }
        }
        0x0e | 0x4e if i >> 17 & 15 == 8 && matches!(i >> 12 & 31, 0x0c | 0x0f) => Kind::Slow, // FP16 fmaxv/fminv (interpreter treats U=0 as f32)
        0x2f | 0x6f if i >> 10 & 1 == 0 && matches!(i >> 12 & 15, 1 | 3 | 5 | 7) => Kind::Slow, // FCMLA by element (interpreter treats U=1 as FMLA)
        0x0e | 0x2e | 0x4e | 0x6e | 0x0f | 0x2f | 0x4f | 0x6f | 0x5e | 0x7e | 0x5f | 0x7f => Kind::Pass(Fields::EMPTY),
        _ => Kind::Slow,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodings_and_reserved_regs() {
        assert!(is_reserved(18));
        assert!(is_reserved(31));
        assert!(is_reserved(CPU_REG));
        assert!(is_reserved(LEFT_REG));
        assert!(!is_reserved(0));
        assert!(!is_reserved(15));
        assert!(!is_reserved(19));
        assert!(!is_reserved(30));

        // AND W16, W16, #0x1ffc
        let mut a = Asm::new(0x1000);
        a.and_near_w(16, 16);
        assert_eq!(u32::from_le_bytes(a.b[0..4].try_into().unwrap()), 0x121e_2a10);

        // movi encodings
        let mut b = Asm::new(0);
        b.movi(0, 0);
        assert_eq!(b.b.len(), 4);
        assert_eq!(u32::from_le_bytes(b.b[0..4].try_into().unwrap()), 0xd280_0000);

        let mut c = Asm::new(0);
        c.movi(0, u64::MAX);
        assert_eq!(c.b.len(), 4);
        assert_eq!(u32::from_le_bytes(c.b[0..4].try_into().unwrap()), 0x9280_0000); // MOVN X0, #0

        let mut d = Asm::new(0);
        d.movi(16, 0x1234_5678_9abc_def0);
        assert_eq!(d.b.len(), 16);

        // B / BL offsets
        assert_eq!(b_enc(0), 0x1400_0000);
        assert_eq!(b_enc(16), 0x1400_0004);
        assert_eq!(bl_enc(-4), 0x97ff_ffff);
        assert!(fits_b(16));
        assert!(!fits_b(1 << 27));

        // SP vs XZR classification
        // ADD sp, sp, #16 (0x9100_43ff): both fields are SP
        match classify(0x9100_43ff, 0x1000) {
            Kind::Pass(f) => {
                assert_eq!(f.len, 2);
                assert!(f.items[0].is_sp && f.items[1].is_sp);
            }
            other => panic!("unexpected {other:?}"),
        }
        // SUBS xzr, x0, #1 (0xf100_041f): rd is XZR (not SP)
        match classify(0xf100_041f, 0x1000) {
            Kind::Pass(f) => {
                assert!(f.items[0].is_sp);
                assert!(!f.items[1].is_sp);
            }
            other => panic!("unexpected {other:?}"),
        }
        // LDXR goes to Slow
        assert!(matches!(classify(0xc85f_7c00, 0x1000), Kind::Slow));
        // SVC goes to Slow
        assert!(matches!(classify(0xd400_0001, 0x1000), Kind::Slow));
    }
}
