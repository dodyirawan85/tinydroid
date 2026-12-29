//! Translates a group of basic blocks of AArch64 guest code into native AArch64 code.
//!
//! Ordinary ALU, memory, atomic, FP, and NEON instructions run 1:1 on hardware registers.
//! Only reserved host registers (`x16`, `x17`, `x18`, `x26`, `x27`, `x28`, `sp`), PC-relative
//! ops, `TPIDR_EL0`, branches/indirect jumps, exclusives, and `SVC`/`BRK`/`HLT` are rewritten
//! or routed to `slow`.
use super::super::cpu::*;
use super::arm64::*;
use super::info::{info, Info, K};
use std::mem::offset_of;

/// Bits of an address selecting its slot in the per-thread direct-mapped target cache (`Cpu::near`).
pub const NEAR: i32 = 0x1ffc;

/// Shared stub entry points inside the fixed prefix of the code buffer.
#[derive(Clone, Copy, Default, Debug)]
pub struct Stubs {
    pub enter: u64,
    pub leave: u64,
    pub miss: u64,
    pub intp: u64,
    pub brk: u64,
    pub disp: u64,
    pub far: u64,
    pub slow: u64,
    // Unused on AArch64, kept empty so field names stay aligned across backends if referenced.
    pub fsave: u64,
    pub fsaver: u64,
    pub pool: u64,
}

pub const MISS: u64 = 1;
pub const INTP: u64 = 2;
pub const BRK: u64 = 3;
pub const LOOKUP: u64 = 4;
pub const STOPPED: u64 = 5;

/// Dummy register tables for compatibility with `mod.rs` metadata layout.
pub const HOSTS: [u8; 0] = [];
pub const VHOSTS: [u8; 0] = [];
pub const BIAS: i32 = 0;

/// What translating a unit produces; offsets are relative to the start of `code`.
pub struct Unit {
    pub code: Vec<u8>,
    pub lo: u64,
    pub hi: u64,
    pub entries: Vec<(u64, u32)>,
    /// Offset of the metadata word immediately following each patchable `BL miss` (4 bytes before = `BL`).
    pub outs: Vec<u32>,
    pub traps: Vec<Trap>,
    pub map: [u8; 32],
    pub vmap: [u8; 32],
    pub ins: u32,
    pub blocks: Vec<(u64, u32)>,
    pub slow: Vec<u32>,
    pub lone: bool,
    /// Guest direct GPRs and vector registers touched/written by this unit.
    pub used_g: u32,
    pub dirty_g: u32,
    pub used_v: u32,
    pub dirty_v: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Trap {
    pub at: u32,
    pub pc: u64,
}

/// What the translator may read from the guest program.
pub trait Look {
    fn count(&self, pc: u64) -> u32;
    fn odd(&self, _pc: u64) -> bool { false }
    fn word(&mut self, pc: u64) -> Option<u32>;
}

const MAX_INS: usize = 384;
const MAX_BLOCKS: usize = 64;

#[derive(Clone, Copy)]
struct Ins {
    pc: u64,
    i: u32,
    f: Info,
}

struct Block {
    pc: u64,
    at: usize,
    n: usize,
    to: [Option<usize>; 2],
    head: u32,
    entry: bool,
    off: usize,
}

struct Patch {
    at: usize,
    kind: PKind,
}

enum PKind {
    B(usize),
    BCond(u8, usize),
    Cbz(bool, bool, u8, usize),
    Tbz(bool, u8, u8, usize),
}

/// Emit `disp`: jump to `Cpu::near[(x16 & NEAR) >> 2]` if its tag matches `x16`, else fall through to `far`.
/// Uses `EOR`+`CBNZ` so guest `NZCV` is preserved across indirect branches (`BR`/`BLR`/`RET`).
pub fn emit_goal(a: &mut Asm, far: u64) {
    a.and_near_w(SCR1, SCR0);
    a.ldr_x(SCR2, CPU_REG, offset_of!(Cpu, near) as i32);
    // Entry size is 16 bytes: (NEAR & pc) << 2 gives byte offset (pc & 0x1ffc) * 4.
    a.lsl_imm_x(SCR1, SCR1, 2);
    a.add_x(SCR2, SCR2, SCR1);
    a.ldr_x(SCR1, SCR2, 0);
    a.eor_x(SCR1, SCR0, SCR1);
    a.cbnz_x_to(SCR1, far);
    a.ldr_x(SCR1, SCR2, 8);
    a.br(SCR1);
}

fn load_direct(a: &mut Asm, mask: u32) {
    let mut m = mask & DIRECT_MASK;
    while m != 0 {
        let r = m.trailing_zeros() as u8;
        m &= m - 1;
        a.ldr_x(r, CPU_REG, x_off(r));
    }
}

fn store_direct(a: &mut Asm, mask: u32) {
    let mut m = mask & DIRECT_MASK;
    while m != 0 {
        let r = m.trailing_zeros() as u8;
        m &= m - 1;
        a.str_x(r, CPU_REG, x_off(r));
    }
}

fn load_vec(a: &mut Asm, mask: u32) {
    let mut m = mask;
    while m != 0 {
        let v = m.trailing_zeros() as u8;
        m &= m - 1;
        a.ldr_q(v, CPU_REG, v_off(v));
    }
}

fn store_vec(a: &mut Asm, mask: u32) {
    let mut m = mask;
    while m != 0 {
        let v = m.trailing_zeros() as u8;
        m &= m - 1;
        a.str_q(v, CPU_REG, v_off(v));
    }
}

/// Decrement `LEFT_REG` by `n` without touching `NZCV`.
fn dec_left(a: &mut Asm, n: u32) {
    if n == 0 { return; }
    let mut left = n;
    while left > 0 {
        let step = left.min(4095);
        a.sub_imm_x(LEFT_REG, LEFT_REG, step);
        left -= step;
    }
}

/// Trace and compile a unit starting at `pc`.
pub fn unit(
    pc: u64,
    look: &mut dyn Look,
    st: &Stubs,
    rx: u64,
    _has: (bool, bool, bool),
    _careful: bool,
    all: bool,
    _greedy: bool,
    _many: bool,
) -> Option<Unit> {
    let mut ins: Vec<Ins> = Vec::new();
    let mut bl: Vec<Block> = Vec::new();
    let mut work: Vec<u64> = vec![pc];

    // Track estimated emitted size so units stay safely below `LONGEST` (96 KiB) and branch offsets stay in range.
    const EST_LIMIT: usize = 56 << 10;
    fn est_of(i: u32, pc: u64, f: &Info) -> usize {
        if f.slow || matches!(classify(i, pc), Kind::Slow) { 512 } else { 40 }
    }
    fn add_block(
        bl: &mut Vec<Block>,
        ins: &mut Vec<Ins>,
        est: &mut usize,
        work: &[u64],
        look: &mut dyn Look,
        all: bool,
        bpc: u64,
        entry: bool,
    ) -> Option<usize> {
        if let Some(k) = bl.iter().position(|b| b.pc == bpc) {
            if entry { bl[k].entry = true; }
            return Some(k);
        }
        if bl.len() >= MAX_BLOCKS || ins.len() >= MAX_INS || *est >= EST_LIMIT { return None; }
        let at = ins.len();
        let mut cur = bpc;
        while ins.len() < MAX_INS && (*est < EST_LIMIT || ins.len() == at) {
            let Some(w) = look.word(cur) else { break };
            let f = info(w, cur);
            *est += est_of(w, cur, &f);
            ins.push(Ins { pc: cur, i: w, f });
            cur = cur.wrapping_add(4);
            match f.k {
                K::Op => {}
                K::Jump(_) | K::Cond(_) | K::Call(_) | K::Ind | K::Stop => break,
            }
            if !all && work.iter().any(|&p| p == cur) { break; }
            if bl.iter().any(|b| b.pc == cur) { break; }
        }
        if ins.len() == at { return None; }
        let k = bl.len();
        bl.push(Block { pc: bpc, at, n: ins.len() - at, to: [None, None], head: 0, entry, off: 0 });
        Some(k)
    }

    let mut est = 0usize;
    if add_block(&mut bl, &mut ins, &mut est, &work, look, all, pc, true).is_none() { return None; }
    let mut idx = 0;
    while idx < bl.len() {
        let last = ins[bl[idx].at + bl[idx].n - 1];
        let next = last.pc.wrapping_add(4);
        let targets: [Option<u64>; 2] = match last.f.k {
            K::Jump(t) => [Some(t), None],
            K::Cond(t) => [Some(t), Some(next)],
            K::Call(Some(_)) => [None, Some(next)],
            K::Op => [None, Some(next)],
            K::Call(None) | K::Ind | K::Stop => [None, None],
        };
        for s in 0..2 {
            if let Some(t) = targets[s] {
                let follow = all || t == pc || look.count(t) > 0;
                if follow && (t.wrapping_sub(pc) as i64).abs() < (1 << 20) {
                    if let Some(k) = add_block(&mut bl, &mut ins, &mut est, &work, look, all, t, t == pc) {
                        bl[idx].to[s] = Some(k);
                        if !work.contains(&t) { work.push(t); }
                    }
                }
            }
        }
        idx += 1;
    }

    // Track register usage across all instructions in the unit.
    let (mut used_g, mut dirty_g, mut used_v, mut dirty_v) = (0u32, 0u32, 0u32, 0u32);
    for x in &ins {
        used_g |= x.f.r | x.f.w;
        dirty_g |= x.f.w;
        used_v |= x.f.vr | x.f.vw;
        dirty_v |= x.f.vw;
        match if x.f.slow { Kind::Slow } else { classify(x.i, x.pc) } {
            Kind::Adr { rd, .. } | Kind::LitLoad { rd, v: false, .. } => { used_g |= 1 << rd; dirty_g |= 1 << rd; }
            Kind::LitLoad { rd, v: true, .. } => { used_v |= 1 << rd; dirty_v |= 1 << rd; }
            Kind::Tpidr { rd, read: true } => { used_g |= 1 << rd; dirty_g |= 1 << rd; }
            Kind::Tpidr { rd, read: false } => { used_g |= 1 << rd; }
            Kind::Slow => {
                // Slow calls read/write arbitrary guest state through Cpu.
                used_g |= DIRECT_MASK;
                dirty_g |= DIRECT_MASK;
                used_v = u32::MAX;
                dirty_v = u32::MAX;
            }
            Kind::Pass(fields) => {
                for fl in fields.slice() {
                    let r = (x.i >> fl.shift) & 31;
                    if r != 31 {
                        if matches!(fl.use_, Use::R | Use::RW) { used_g |= 1 << r; }
                        if matches!(fl.use_, Use::W | Use::RW) { dirty_g |= 1 << r; used_g |= 1 << r; }
                    }
                }
            }
            Kind::Barrier | Kind::Control => {}
        }
    }
    // Never touch reserved registers in direct load/store masks.
    let load_g = used_g & DIRECT_MASK;
    let save_g = dirty_g & DIRECT_MASK;

    let lo = ins.iter().map(|x| x.pc).min().unwrap();
    let hi = ins.iter().map(|x| x.pc.wrapping_add(4)).max().unwrap();

    let mut a = Asm::new(rx);
    let mut entries: Vec<(u64, u32)> = Vec::new();
    let mut outs: Vec<u32> = Vec::new();
    let mut traps: Vec<Trap> = Vec::new();
    let mut slow_list: Vec<u32> = Vec::new();
    let mut patches: Vec<Patch> = Vec::new();
    let mut blocks_out: Vec<(u64, u32)> = Vec::new();

    // Deferred inter-unit exit stubs appended after all blocks: (stub_off, guest_target, is_brk, is_intp, link_x30_pc)
    struct ExitStub { at: usize, target: u64, is_brk: bool, is_intp: bool, link_pc: Option<u64> }
    let mut exits: Vec<ExitStub> = Vec::new();
    let mut exit_jumps: Vec<(usize, usize, Option<(u8, u8)>)> = Vec::new(); // (patch_off, exit_idx, cond_kind)
    // Back-edge budget check trampolines: (at, target_block_idx, exit_idx)
    struct LoopCheck { at: usize, block: usize, exit: usize }
    let mut loop_checks: Vec<LoopCheck> = Vec::new();
    let mut check_jumps: Vec<(usize, usize, u8, u8, u8)> = Vec::new(); // (patch_off, check_idx, kind, a, b)

    // Helper: queue a jump to an inter-unit exit stub (B, B.cond, CBZ/CBNZ, TBZ/TBNZ).
    let emit_exit_stub = |a: &mut Asm, ex: &ExitStub, outs: &mut Vec<u32>| {
        // Flush direct registers back to Cpu FIRST so link_pc for BL isn't overwritten by old host x30.
        store_direct(a, save_g);
        store_vec(a, dirty_v);
        if let Some(lpc) = ex.link_pc {
            a.movi(SCR0, lpc);
            a.str_x(SCR0, CPU_REG, x_off(30));
        }
        if ex.is_brk {
            let bl_at = a.off();
            let _ = bl_at;
            a.bl_to(st.brk);
            let site = a.off() as u32;
            a.i32(ex.target.wrapping_sub(lo) as i32);
            a.i32(site as i32);
        } else if ex.is_intp {
            a.bl_to(st.intp);
            let site = a.off() as u32;
            a.i32(ex.target.wrapping_sub(lo) as i32);
            a.i32(site as i32);
        } else {
            // Patchable exit: `BL miss` followed by (target - lo, site_off).
            a.bl_to(st.miss);
            let site = a.off() as u32;
            outs.push(site);
            a.i32(ex.target.wrapping_sub(lo) as i32);
            a.i32(site as i32);
        }
    };

    // Single shared entry prologue at offset 0.
    // Check LEFT_REG before loading guest state so inter-unit B/BL/BR/BLR/RET loops always yield on budget expiration.
    let entry_off = a.off() as u32;
    let entry_check_at = a.off();
    a.w(tbz_enc(false, LEFT_REG, 63, 8)); // if LEFT >= 0, skip entry exit branch
    let entry_brk_jump = a.off();
    a.nop();
    load_direct(&mut a, load_g);
    load_vec(&mut a, used_v);
    let _ = entry_check_at;
    entries.push((pc, entry_off));
    if bl[0].pc == pc { bl[0].head = entry_off; }

    // Emit each block.
    for bk in 0..bl.len() {
        if bk > 0 {
            bl[bk].off = a.off();
            bl[bk].head = a.off() as u32;
            if bl[bk].entry {
                // Alternate entry from outside the unit needs the prologue too; keep a separate entry stub at the end.
            }
        } else {
            bl[bk].off = a.off();
        }
        blocks_out.push((bl[bk].pc, bl[bk].n as u32));
        let (at, n) = (bl[bk].at, bl[bk].n);

        for k in 0..n {
            let x = ins[at + k];
            let is_last = k + 1 == n;
            let next_pc = x.pc.wrapping_add(4);

            // Emit control-flow instruction at end of block.
            if is_last {
                match x.f.k {
                    K::Jump(t) => {
                        dec_left(&mut a, n as u32);
                        if let Some(tk) = bl[bk].to[0] {
                            if tk <= bk {
                                // Back-edge: exit via BRK stub if slice budget is exhausted (TBNZ preserves NZCV).
                                let ei = exits.len();
                                exits.push(ExitStub { at: 0, target: t, is_brk: true, is_intp: false, link_pc: None });
                                a.w(tbz_enc(false, LEFT_REG, 63, 8)); // if LEFT >= 0, skip exit B
                                exit_jumps.push((a.off(), ei, None)); // tbnz LEFT_REG, #63
                                a.nop();
                            }
                            patches.push(Patch { at: a.off(), kind: PKind::B(tk) });
                            a.nop();
                        } else {
                            let ei = exits.len();
                            exits.push(ExitStub { at: 0, target: t, is_brk: false, is_intp: false, link_pc: None });
                            exit_jumps.push((a.off(), ei, None));
                            a.nop();
                        }
                        continue;
                    }
                    K::Cond(t) => {
                        dec_left(&mut a, n as u32);
                        let w = x.i;
                        let is_bcond = w >> 25 & 15 == 10 && w >> 29 == 2;
                        let is_cbz = (w >> 25 & 15 == 10 || w >> 25 & 15 == 11) && (w >> 29 == 1 || w >> 29 == 5) && w >> 25 & 1 == 0;
                        let is_tbz = (w >> 25 & 15 == 10 || w >> 25 & 15 == 11) && (w >> 29 == 1 || w >> 29 == 5) && w >> 25 & 1 == 1;

                        // Helper to materialize a possibly-reserved test register into SCR0.
                        let rt_orig = (w & 31) as u8;
                        let rt_use = if !is_bcond && rt_orig != 31 && is_reserved(rt_orig) {
                            a.ldr_x(SCR0, CPU_REG, x_off(rt_orig));
                            SCR0
                        } else {
                            rt_orig
                        };

                        // Taken branch.
                        if let Some(tk) = bl[bk].to[0] {
                            let p = a.off();
                            if tk <= bk {
                                let ei = exits.len();
                                exits.push(ExitStub { at: 0, target: t, is_brk: true, is_intp: false, link_pc: None });
                                let ci = loop_checks.len();
                                loop_checks.push(LoopCheck { at: 0, block: tk, exit: ei });
                                if is_bcond {
                                    check_jumps.push((p, ci, 0, (w & 15) as u8, 0));
                                } else if is_cbz {
                                    check_jumps.push((p, ci, 1, ((w >> 31) as u8) | ((w >> 24 & 1) as u8) << 1, rt_use));
                                } else if is_tbz {
                                    let bit = ((w >> 31 & 1) << 5 | (w >> 19 & 31)) as u8;
                                    check_jumps.push((p, ci, 2, (w >> 24 & 1) as u8, bit | (rt_use << 6 & 0)));
                                    // Encode rt_use directly so check_jumps stays simple: emit trampoline inline.
                                    check_jumps.pop();
                                    a.w(tbz_enc(w >> 24 & 1 != 0, rt_use, bit, 8));
                                    a.w(b_enc(8));
                                    check_jumps.push((a.off(), ci, 3, 0, 0));
                                }
                            } else if is_bcond {
                                patches.push(Patch { at: p, kind: PKind::BCond((w & 15) as u8, tk) });
                            } else if is_cbz {
                                patches.push(Patch { at: p, kind: PKind::Cbz(w >> 31 != 0, w >> 24 & 1 != 0, rt_use, tk) });
                            } else if is_tbz {
                                let bit = ((w >> 31 & 1) << 5 | (w >> 19 & 31)) as u8;
                                patches.push(Patch { at: p, kind: PKind::Tbz(w >> 24 & 1 != 0, rt_use, bit, tk) });
                            }
                            a.nop();
                        } else {
                            let ei = exits.len();
                            exits.push(ExitStub { at: 0, target: t, is_brk: false, is_intp: false, link_pc: None });
                            if is_bcond {
                                // B.cond can't always reach far stubs if huge, but within 1 MiB is always true for a single unit.
                                exit_jumps.push((a.off(), ei, Some((2, (w & 15) as u8))));
                            } else if is_cbz {
                                let sf = (w >> 31) as u8;
                                let nz = (w >> 24 & 1) as u8;
                                exit_jumps.push((a.off(), ei, Some((3 | (sf << 4) | (nz << 5), rt_use))));
                            } else if is_tbz {
                                let nz = (w >> 24 & 1) as u8;
                                let bit = ((w >> 31 & 1) << 5 | (w >> 19 & 31)) as u8;
                                // Store bit in upper byte via exit stub if needed — encode directly using 2-word trampoline if > 32 KiB.
                                a.w(tbz_enc(nz != 0, rt_use, bit, 8)); // if taken, jump over next B
                                a.w(b_enc(8)); // if not taken, skip exit B
                                exit_jumps.push((a.off(), ei, None));
                                a.nop();
                            }
                            if !is_tbz { a.nop(); }
                        }

                        // Fallthrough branch.
                        if let Some(fk) = bl[bk].to[1] {
                            if fk <= bk {
                                let ei = exits.len();
                                exits.push(ExitStub { at: 0, target: next_pc, is_brk: true, is_intp: false, link_pc: None });
                                a.w(tbz_enc(false, LEFT_REG, 63, 8)); // if LEFT >= 0, skip exit B
                                exit_jumps.push((a.off(), ei, None));
                                a.nop();
                            }
                            patches.push(Patch { at: a.off(), kind: PKind::B(fk) });
                            a.nop();
                        } else {
                            let ei = exits.len();
                            exits.push(ExitStub { at: 0, target: next_pc, is_brk: false, is_intp: false, link_pc: None });
                            exit_jumps.push((a.off(), ei, None));
                            a.nop();
                        }
                        continue;
                    }
                    K::Call(Some(t)) => {
                        dec_left(&mut a, n as u32);
                        let ei = exits.len();
                        exits.push(ExitStub { at: 0, target: t, is_brk: false, is_intp: false, link_pc: Some(next_pc) });
                        exit_jumps.push((a.off(), ei, None));
                        a.nop();
                        continue;
                    }
                    K::Call(None) => {
                        dec_left(&mut a, n as u32);
                        let rn = ((x.i >> 5) & 31) as u8;
                        if rn == 31 {
                            a.movi(SCR0, 0);
                        } else if is_reserved(rn) {
                            a.ldr_x(SCR0, CPU_REG, x_off(rn));
                        } else {
                            a.mov_x(SCR0, rn);
                        }
                        store_direct(&mut a, save_g);
                        store_vec(&mut a, dirty_v);
                        // Write guest x30 AFTER store_direct so old host x30 does not overwrite it.
                        a.movi(SCR1, next_pc);
                        a.str_x(SCR1, CPU_REG, x_off(30));
                        a.b_to(st.disp);
                        continue;
                    }
                    K::Ind => {
                        dec_left(&mut a, n as u32);
                        let is_ret = x.i >> 21 & 15 == 2;
                        // RETAA/RETAB encode rn=31 but return through x30 when bits 15..10 != 0.
                        let rn = if is_ret && x.i >> 10 & 63 != 0 { 30 } else { ((x.i >> 5) & 31) as u8 };
                        if rn == 31 {
                            a.movi(SCR0, 0);
                        } else if is_reserved(rn) {
                            a.ldr_x(SCR0, CPU_REG, x_off(rn));
                        } else {
                            a.mov_x(SCR0, rn);
                        }
                        store_direct(&mut a, save_g);
                        store_vec(&mut a, dirty_v);
                        a.b_to(st.disp);
                        continue;
                    }
                    K::Stop => {
                        dec_left(&mut a, n as u32);
                        let ei = exits.len();
                        exits.push(ExitStub { at: 0, target: x.pc, is_brk: false, is_intp: true, link_pc: None });
                        exit_jumps.push((a.off(), ei, None));
                        a.nop();
                        continue;
                    }
                    K::Op => {}
                }
            }

            // Record trap offset for memory and pass-through instructions so faults/SIGILL recover cleanly to `x.pc`.
            traps.push(Trap { at: a.off() as u32, pc: x.pc });

            match if x.f.slow { Kind::Slow } else { classify(x.i, x.pc) } {
                Kind::Barrier => { a.w(x.i); }
                Kind::Adr { rd, addr } => {
                    if rd == 31 {
                        // Writing to XZR is a no-op.
                    } else if is_reserved(rd) {
                        a.movi(SCR0, addr);
                        a.str_x(SCR0, CPU_REG, x_off(rd));
                    } else {
                        a.movi(rd, addr);
                    }
                }
                Kind::LitLoad { rd, addr, v, size } => {
                    a.movi(SCR0, addr);
                    if v {
                        match size {
                            0 => a.w(0xbd40_0000 | (SCR0 as u32) << 5 | rd as u32), // LDR S, [x16]
                            1 => a.w(0xfd40_0000 | (SCR0 as u32) << 5 | rd as u32), // LDR D, [x16]
                            _ => a.ldr_q(rd, SCR0, 0),                              // LDR Q, [x16]
                        }
                    } else if rd != 31 {
                        let dst = if is_reserved(rd) { SCR1 } else { rd };
                        match size {
                            0 => a.ldr_w(dst, SCR0, 0),
                            1 => a.ldr_x(dst, SCR0, 0),
                            _ => a.w(0xb980_0000 | (SCR0 as u32) << 5 | dst as u32), // LDRSW
                        }
                        if is_reserved(rd) { a.str_x(dst, CPU_REG, x_off(rd)); }
                    }
                }
                Kind::Tpidr { rd, read } => {
                    let tp_off = offset_of!(Cpu, tpidr) as i32;
                    if read {
                        if rd != 31 {
                            let dst = if is_reserved(rd) { SCR0 } else { rd };
                            a.ldr_x(dst, CPU_REG, tp_off);
                            if is_reserved(rd) { a.str_x(dst, CPU_REG, x_off(rd)); }
                        }
                    } else if rd == 31 {
                        a.str_x(31, CPU_REG, tp_off);
                    } else if is_reserved(rd) {
                        a.ldr_x(SCR0, CPU_REG, x_off(rd));
                        a.str_x(SCR0, CPU_REG, tp_off);
                    } else {
                        a.str_x(rd, CPU_REG, tp_off);
                    }
                }
                Kind::Slow | Kind::Control => {
                    slow_list.push(x.i);
                    store_direct(&mut a, save_g);
                    store_vec(&mut a, dirty_v);
                    a.movi(SCR0, x.pc);
                    a.bl_to(st.slow);
                    load_direct(&mut a, load_g);
                    load_vec(&mut a, used_v);
                }
                Kind::Pass(fields) => {
                    emit_pass(&mut a, x.i, &fields, &mut slow_list, save_g, dirty_v, load_g, used_v, x.pc, st.slow);
                }
            }

            // If block ended on `K::Op` (split by another block or instruction limit), continue.
            if is_last && matches!(x.f.k, K::Op) {
                dec_left(&mut a, n as u32);
                if let Some(fk) = bl[bk].to[1] {
                    if fk <= bk {
                        let ei = exits.len();
                        exits.push(ExitStub { at: 0, target: next_pc, is_brk: true, is_intp: false, link_pc: None });
                        exit_jumps.push((a.off(), ei, Some((1, LEFT_REG))));
                        a.nop();
                    }
                    patches.push(Patch { at: a.off(), kind: PKind::B(fk) });
                    a.nop();
                } else {
                    let ei = exits.len();
                    exits.push(ExitStub { at: 0, target: next_pc, is_brk: false, is_intp: false, link_pc: None });
                    exit_jumps.push((a.off(), ei, None));
                    a.nop();
                }
            }
        }
    }

    // Entry budget-exhausted stub: guest registers are still untouched in `Cpu`, so jump straight to `st.brk`.
    let entry_brk_at = a.off();
    a.bl_to(st.brk);
    let entry_site = a.off() as u32;
    a.i32(pc.wrapping_sub(lo) as i32);
    a.i32(entry_site as i32);
    a.put_at(entry_brk_jump, b_enc((rx + entry_brk_at as u64) as i64 - (rx + entry_brk_jump as u64) as i64));

    // Emit loop budget check trampolines before exit stubs using 3-word B trampolines (never hits TBZ ±32 KiB limit).
    for lc in &mut loop_checks {
        lc.at = a.off();
        a.w(tbz_enc(true, LEFT_REG, 63, 8)); // if LEFT < 0, skip next B to reach exit B
        a.b_to(rx + bl[lc.block].off as u64);
        a.nop(); // patched below to B exit
    }

    // Emit deferred inter-unit exit stubs.
    for ex in &mut exits {
        ex.at = a.off();
        emit_exit_stub(&mut a, ex, &mut outs);
    }

    // Patch loop check trampolines' exit branches.
    for lc in &loop_checks {
        let target = rx + exits[lc.exit].at as u64;
        let b_exit_at = lc.at + 8;
        a.put_at(b_exit_at, b_enc(target as i64 - (rx + b_exit_at as u64) as i64));
    }

    // Patch jumps to loop check trampolines.
    for (at, ci, kind, p0, p1) in check_jumps {
        let target = rx + loop_checks[ci].at as u64;
        let d = target as i64 - (rx + at as u64) as i64;
        let ins = match kind {
            0 => b_cond_enc(p0, d),
            1 => cbz_enc(p0 & 1 != 0, p0 & 2 != 0, p1, d),
            _ => b_enc(d),
        };
        a.put_at(at, ins);
    }

    // Patch intra-unit branches.
    for p in patches {
        match p.kind {
            PKind::B(tk) => {
                let target = rx + bl[tk].off as u64;
                a.put_at(p.at, b_enc(target as i64 - (rx + p.at as u64) as i64));
            }
            PKind::BCond(cond, tk) => {
                let target = rx + bl[tk].off as u64;
                a.put_at(p.at, b_cond_enc(cond, target as i64 - (rx + p.at as u64) as i64));
            }
            PKind::Cbz(sf, nz, rt, tk) => {
                let target = rx + bl[tk].off as u64;
                a.put_at(p.at, cbz_enc(sf, nz, rt, target as i64 - (rx + p.at as u64) as i64));
            }
            PKind::Tbz(nz, rt, bit, tk) => {
                let target = rx + bl[tk].off as u64;
                let d = target as i64 - (rx + p.at as u64) as i64;
                a.put_at(p.at, tbz_enc(nz, rt, bit, d));
            }
        }
    }

    // Patch jumps to exit stubs.
    for (at, ei, cond) in exit_jumps {
        let target = rx + exits[ei].at as u64;
        let d = target as i64 - (rx + at as u64) as i64;
        let ins = match cond {
            None => b_enc(d),
            Some((2, cc)) => b_cond_enc(cc, d),
            Some((flags, rt)) => {
                let sf = flags >> 4 & 1 != 0;
                let nz = flags >> 5 & 1 != 0;
                cbz_enc(sf, nz, rt, d)
            }
        };
        a.put_at(at, ins);
    }

    Some(Unit {
        code: a.b,
        lo,
        hi,
        entries,
        outs,
        traps,
        map: [255; 32],
        vmap: [255; 32],
        ins: ins.len() as u32,
        blocks: blocks_out,
        slow: slow_list,
        lone: false,
        used_g: load_g,
        dirty_g: save_g,
        used_v,
        dirty_v,
    })
}

/// Emit a pass-through instruction, spilling any reserved register operand through `SCR0..SCR2`.
#[allow(clippy::too_many_arguments)]
fn emit_pass(
    a: &mut Asm,
    mut ins: u32,
    fields: &Fields,
    slow_list: &mut Vec<u32>,
    save_g: u32,
    dirty_v: u32,
    load_g: u32,
    used_v: u32,
    pc: u64,
    slow_stub: u64,
) {
    // Map each distinct reserved guest register used in this instruction to a scratch register.
    let mut map: [(u8, u8, bool, bool); 4] = [(0, 0, false, false); 4]; // (guest_r, scratch, read, write)
    let mut n = 0usize;
    let mut touched = false;
    for fl in fields.slice() {
        let r = ((ins >> fl.shift) & 31) as u8;
        let real_reserved = if r == 31 { fl.is_sp } else { is_reserved(r) };
        if !real_reserved { continue; }
        touched = true;
        let rd_flag = matches!(fl.use_, Use::R | Use::RW);
        let wr_flag = matches!(fl.use_, Use::W | Use::RW);
        if let Some(slot) = map[..n].iter_mut().find(|m| m.0 == r) {
            slot.2 |= rd_flag;
            slot.3 |= wr_flag;
        } else {
            if n >= SCRATCHES.len() {
                // >3 distinct reserved regs in a single instruction: fall back to the interpreter.
                slow_list.push(ins);
                store_direct(a, save_g);
                store_vec(a, dirty_v);
                a.movi(SCR0, pc);
                a.bl_to(slow_stub);
                load_direct(a, load_g);
                load_vec(a, used_v);
                return;
            }
            map[n] = (r, SCRATCHES[n], rd_flag, wr_flag);
            n += 1;
        }
    }
    if !touched {
        a.w(ins);
        return;
    }
    for &(gr, sc, rd, _) in &map[..n] {
        if rd { a.ldr_x(sc, CPU_REG, x_off(gr)); }
    }
    for fl in fields.slice() {
        let r = ((ins >> fl.shift) & 31) as u8;
        let real_reserved = if r == 31 { fl.is_sp } else { is_reserved(r) };
        if !real_reserved { continue; }
        if let Some(&(_, sc, _, _)) = map[..n].iter().find(|m| m.0 == r) {
            ins = (ins & !(31u32 << fl.shift)) | ((sc as u32) << fl.shift);
        }
    }
    a.w(ins);
    for &(gr, sc, _, wr) in &map[..n] {
        if wr { a.str_x(sc, CPU_REG, x_off(gr)); }
    }
}
